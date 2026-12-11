"""
engine.py - the brain of DrowseGuard.

FatigueEngine turns per-frame measurements (EAR, MAR, head angles, "was a face
found?") into a risk assessment. It knows nothing about OpenCV or MediaPipe,
only numbers and timestamps, so it can be unit-tested with a fake timeline.

What it does:
  * calibrates to the driver (own open-eye EAR + neutral head pose)
  * tracks eye closure in SECONDS with a debounce (no more 1-frame resets)
  * counts blinks, computes PERCLOS (share of time eyes are mostly closed)
  * detects yawns (sustained high MAR) and head-down / looking-away
  * escalates when the face is lost for too long
  * fuses all signals into one risk score -> NORMAL / WARNING / CRITICAL
"""
import threading
import time
from collections import deque
from statistics import median

from .config import Config

RISK_LABELS = {0: "NORMAL", 1: "WARNING", 2: "CRITICAL"}


def _scale(value, warn, crit):
    """Map a raw signal to 0..1 so that `warn` -> 0.5 and `crit` -> 1.0."""
    if value <= 0:
        return 0.0
    if value < warn:
        return 0.5 * value / warn
    if value < crit:
        return 0.5 + 0.5 * (value - warn) / (crit - warn)
    return 1.0


def _mean(values):
    return sum(values) / len(values)


class FatigueEngine:
    def __init__(self, cfg=None, auto_calibrate=True):
        self.cfg = cfg or Config()
        self._auto_calibrate = auto_calibrate
        self._lock = threading.RLock()
        self._events = deque(maxlen=200)
        self._event_id = 0
        self._init_calibration(auto_calibrate)
        self._init_session()

    # ------------------------------------------------------------ lifecycle
    def _init_calibration(self, enabled):
        cfg = self.cfg
        self.calibrating = enabled
        self.calibrated = False
        self.ear_threshold = cfg.default_ear_threshold
        # typical open-eye EAR implied by the default threshold
        self.ear_open = cfg.default_ear_threshold / cfg.ear_threshold_ratio
        self.pitch0 = 0.0
        self.yaw0 = 0.0
        self._calib_time = 0.0
        self._calib_ear, self._calib_pitch, self._calib_yaw = [], [], []

    def _init_session(self):
        cfg = self.cfg
        self._session_start = None
        self._last_t = None
        self.blinks = 0
        self.long_closures = 0
        self.yawns = 0
        self.alerts = 0
        self.max_risk = 0.0
        self._blink_times = deque()
        self._yawn_times = deque()
        self._perclos_win = deque()
        self._perclos_total = 0.0
        self._perclos_closed = 0.0
        self._level = 0
        self._was_critical = False
        self._last_alert_t = -1e9
        self._last_warn_event_t = -1e9
        self._clear_signal_state()
        self._no_face_since = None
        self._ear_hist = deque(maxlen=cfg.ear_smooth_frames)
        self._mar_hist = deque(maxlen=cfg.ear_smooth_frames)
        self._pitch_hist = deque(maxlen=cfg.pose_smooth_frames)
        self._yaw_hist = deque(maxlen=cfg.pose_smooth_frames)

    def _clear_signal_state(self):
        """Forget in-progress timers (used when the face disappears)."""
        self._closed_since = None
        self._last_closed_t = None
        self._head_since = None
        self._yawn_since = None
        self._yawn_counted = False
        for name in ("_ear_hist", "_mar_hist", "_pitch_hist", "_yaw_hist"):
            if hasattr(self, name):
                getattr(self, name).clear()

    def reset(self, keep_calibration=True):
        """Start a fresh session (counters, timers); optionally keep calibration."""
        with self._lock:
            if not keep_calibration:
                self._init_calibration(self._auto_calibrate)
            self._init_session()
            self._push("info", "Session reset")

    def start_calibration(self):
        """Re-run calibration (driver should look straight ahead, eyes open)."""
        with self._lock:
            self._init_calibration(True)
            self._clear_signal_state()
            self._push("info", "Calibrating - look straight ahead with eyes open")

    def session_elapsed(self, now):
        with self._lock:
            return 0.0 if self._session_start is None else max(0.0, now - self._session_start)

    # --------------------------------------------------------------- events
    def _push(self, level, msg):
        self._event_id += 1
        self._events.append({"id": self._event_id, "t": time.time(),
                             "level": level, "msg": msg})

    def events_since(self, last_id):
        with self._lock:
            return [e for e in self._events if e["id"] > last_id]

    @property
    def last_event_id(self):
        with self._lock:
            return self._event_id

    # --------------------------------------------------------------- update
    def update(self, now, face, ear=None, mar=None, pitch=None, yaw=None,
               eyes_closed=None):
        """
        Feed one frame. `now` is a timestamp in seconds (monotonic clock for a
        webcam, video time for a file). `eyes_closed` overrides the EAR rule
        (used by the Haar-cascade fallback, which has no EAR).
        Returns a dict of plain Python values (JSON-safe).
        """
        with self._lock:
            if self._session_start is None:
                self._session_start = now
            dt = 0.0 if self._last_t is None else \
                min(max(now - self._last_t, 0.0), self.cfg.max_dt_s)
            self._last_t = now
            if not face:
                return self._update_no_face(now)
            return self._update_face(now, dt, ear, mar, pitch, yaw, eyes_closed)

    def _update_no_face(self, now):
        cfg = self.cfg
        self._clear_signal_state()
        if self._no_face_since is None:
            self._no_face_since = now
        no_face_s = now - self._no_face_since
        # applies during calibration too: a blocked camera must never go unnoticed
        comps = {"no_face": _scale(no_face_s, cfg.no_face_warn_s, cfg.no_face_critical_s)}
        texts = {"no_face": f"No face detected for {no_face_s:.0f}s"}
        return self._build_result(now, False, comps, texts, no_face_s=no_face_s)

    def _update_face(self, now, dt, ear, mar, pitch, yaw, eyes_closed):
        cfg = self.cfg
        self._no_face_since = None

        # -- smooth the raw measurements (moving average) --
        ear_s = mar_s = None
        if ear is not None:
            self._ear_hist.append(ear)
            ear_s = _mean(self._ear_hist)
        if mar is not None:
            self._mar_hist.append(mar)
            mar_s = _mean(self._mar_hist)
        has_pose = pitch is not None and yaw is not None
        p_s = y_s = 0.0
        if has_pose:
            self._pitch_hist.append(pitch)
            self._yaw_hist.append(yaw)
            p_s, y_s = _mean(self._pitch_hist), _mean(self._yaw_hist)

        # -- calibration phase: collect the driver's baseline --
        if self.calibrating:
            if ear_s is not None:
                self._calib_ear.append(ear_s)
            if has_pose:
                self._calib_pitch.append(p_s)
                self._calib_yaw.append(y_s)
            self._calib_time += dt
            if (self._calib_time >= cfg.calibration_s
                    and len(self._calib_ear) >= cfg.calibration_min_samples):
                self._finish_calibration()
            else:
                return self._build_result(now, True, {}, {}, ear=ear_s, mar=mar_s,
                                          pitch=p_s - self.pitch0, yaw=y_s - self.yaw0)

        # -- head pose relative to the driver's neutral pose --
        rel_pitch, rel_yaw = p_s - self.pitch0, y_s - self.yaw0
        head_kind = None
        if has_pose:
            if rel_pitch > cfg.pitch_down_limit_deg:
                head_kind = "Head down"
            elif rel_pitch < -cfg.pitch_up_limit_deg:
                head_kind = "Head up"
            elif abs(rel_yaw) > cfg.yaw_limit_deg:
                head_kind = "Looking away"
        head_s = 0.0
        if head_kind:
            if self._head_since is None:
                self._head_since = now
            head_s = now - self._head_since
        else:
            self._head_since = None

        # -- eyes: only trusted while the head faces the camera --
        closure_s = 0.0
        perclos = 0.0
        if head_kind is None:
            if eyes_closed is None and ear is not None:
                # Closure/blink decisions use the RAW EAR: averaging over a few
                # frames would hide quick, shallow blinks. The debounce grace
                # period and blink_min_s already protect against noise.
                closed = ear < self.ear_threshold
                mostly = ear_s < cfg.perclos_closed_ratio * self.ear_open
            else:
                closed = mostly = bool(eyes_closed)
            closure_s = self._track_closure(now, dt, closed)
            perclos = self._track_perclos(now, dt, mostly)
        else:
            self._closed_since = None
            self._last_closed_t = None
            perclos = self._perclos_value()
        perclos_ready = self._perclos_total >= cfg.perclos_min_window_s

        # -- yawn: mouth stays wide open for a while --
        yawning = False
        if mar_s is not None and mar_s >= cfg.mar_yawn_threshold:
            if self._yawn_since is None:
                self._yawn_since = now
            if now - self._yawn_since >= cfg.yawn_min_s:
                yawning = True
                if not self._yawn_counted:
                    self._yawn_counted = True
                    self.yawns += 1
                    self._yawn_times.append(now)
                    self._push("warn", "Yawn detected")
        else:
            self._yawn_since = None
            self._yawn_counted = False
        while self._yawn_times and now - self._yawn_times[0] > cfg.yawn_window_s:
            self._yawn_times.popleft()
        recent_yawns = len(self._yawn_times)

        # -- turn signals into 0..1 risk components --
        yawn_comp = 0.5 if (yawning or recent_yawns >= cfg.yawn_warn_count) \
            else (0.25 if recent_yawns == 1 else 0.0)
        comps = {
            "eyes": _scale(closure_s, cfg.eye_warn_s, cfg.eye_critical_s),
            "perclos": _scale(perclos, cfg.perclos_warn, cfg.perclos_critical)
            if perclos_ready else 0.0,
            "head": _scale(head_s, cfg.head_warn_s, cfg.head_critical_s),
            "yawn": yawn_comp,
        }
        texts = {
            "eyes": f"Eyes closed {closure_s:.1f}s",
            "perclos": f"Eyes mostly closed {perclos * 100:.0f}% of last minute",
            "head": f"{head_kind or 'Head position'} {head_s:.1f}s",
            "yawn": "Yawning" if yawning else f"Frequent yawning ({recent_yawns})",
        }
        return self._build_result(
            now, True, comps, texts, ear=ear_s, mar=mar_s, pitch=rel_pitch,
            yaw=rel_yaw, closure_s=closure_s, perclos=perclos,
            perclos_ready=perclos_ready, yawning=yawning, head_s=head_s,
            head_kind=head_kind)

    # --------------------------------------------------------- calibration
    def _finish_calibration(self):
        cfg = self.cfg
        ear_open = median(self._calib_ear)
        if self._calib_pitch:
            self.pitch0 = median(self._calib_pitch)
            self.yaw0 = median(self._calib_yaw)
        if ear_open < cfg.calibration_min_open_ear:
            self.calibrated = False
            self._push("warn", "Calibration failed (eyes looked closed) - "
                               f"using default EAR threshold {cfg.default_ear_threshold:.2f}")
        else:
            self.ear_open = ear_open
            self.ear_threshold = min(cfg.ear_threshold_max,
                                     max(cfg.ear_threshold_min,
                                         cfg.ear_threshold_ratio * ear_open))
            self.calibrated = True
            self._push("info", f"Calibration complete - open-eye EAR {ear_open:.3f}, "
                               f"threshold {self.ear_threshold:.3f}")
        self.calibrating = False
        self._calib_ear, self._calib_pitch, self._calib_yaw = [], [], []

    # ----------------------------------------------------- eye bookkeeping
    def _track_closure(self, now, dt, closed):
        """Debounced closure timer. Returns current continuous closure (s)."""
        cfg = self.cfg
        if closed:
            if self._closed_since is None:
                self._closed_since = now
            self._last_closed_t = now
            return now - self._closed_since
        if self._closed_since is None:
            return 0.0
        if now - self._last_closed_t > cfg.reopen_grace_s:
            # the closure really ended: classify it
            duration = (self._last_closed_t - self._closed_since) + dt
            if cfg.blink_min_s <= duration < cfg.blink_max_s:
                self.blinks += 1
                self._blink_times.append(now)
            elif duration >= cfg.blink_max_s:
                self.long_closures += 1
                if duration < cfg.eye_critical_s:
                    self._push("warn", f"Long eye closure ({duration:.1f}s)")
            self._closed_since = None
            self._last_closed_t = None
            return 0.0
        return self._last_closed_t - self._closed_since  # inside the grace gap

    def _track_perclos(self, now, dt, mostly_closed):
        self._perclos_win.append((now, dt, mostly_closed))
        self._perclos_total += dt
        if mostly_closed:
            self._perclos_closed += dt
        while self._perclos_win and now - self._perclos_win[0][0] > self.cfg.perclos_window_s:
            _, old_dt, old_closed = self._perclos_win.popleft()
            self._perclos_total -= old_dt
            if old_closed:
                self._perclos_closed -= old_dt
        return self._perclos_value()

    def _perclos_value(self):
        if self._perclos_total <= 1e-9:
            return 0.0
        return min(1.0, max(0.0, self._perclos_closed / self._perclos_total))

    def _blink_rate(self, now):
        while self._blink_times and now - self._blink_times[0] > 60.0:
            self._blink_times.popleft()
        window = min(60.0, max(10.0, now - (self._session_start or now)))
        return len(self._blink_times) * 60.0 / window

    # ---------------------------------------------------- risk fusion/result
    def _build_result(self, now, face, comps, texts, ear=None, mar=None,
                      pitch=0.0, yaw=0.0, closure_s=0.0, perclos=0.0,
                      perclos_ready=False, yawning=False, head_s=0.0,
                      head_kind=None, no_face_s=0.0):
        values = sorted(comps.values(), reverse=True)
        top = values[0] if values else 0.0
        second = values[1] if len(values) > 1 else 0.0
        # strongest signal, reinforced by half of the second strongest one
        score = min(1.0, top + 0.5 * second)
        level = 2 if score >= 1.0 else (1 if score >= 0.5 else 0)
        dominant = max(comps, key=comps.get) if comps and top > 0 else None
        reasons = [texts[k] for k, v in sorted(comps.items(), key=lambda kv: -kv[1])
                   if v >= 0.5 and k in texts]

        if not face:
            status = "No Face"
        elif self.calibrating:
            status = "Calibrating"
        elif level == 2:
            status = "Distracted" if dominant == "head" else "DROWSY"
        elif level == 1:
            status = "Warning"
        else:
            status = "Awake"

        self._log_transitions(now, level, reasons)
        self._level = level
        self.max_risk = max(self.max_risk, score)
        cfg = self.cfg
        return {
            "face": face,
            "status": status,
            "calibrating": self.calibrating,
            "calibration_progress": round(min(1.0, self._calib_time / cfg.calibration_s), 3),
            "calibrated": self.calibrated,
            "ear": round(float(ear), 3) if ear is not None else 0.0,
            "ear_threshold": round(self.ear_threshold, 3),
            "mar": round(float(mar), 3) if mar is not None else 0.0,
            "pitch": round(float(pitch), 1),
            "yaw": round(float(yaw), 1),
            "closure_s": round(closure_s, 2),
            "perclos": round(perclos, 3),
            "perclos_ready": bool(perclos_ready),
            "blinks": self.blinks,
            "blink_rate": round(self._blink_rate(now), 1),
            "yawns": self.yawns,
            "yawning": bool(yawning),
            "alerts": self.alerts,
            "head_s": round(head_s, 2),
            "head_kind": head_kind,
            "no_face_s": round(no_face_s, 1),
            "risk_score": int(round(score * 100)),
            "risk_level": level,
            "risk_label": RISK_LABELS[level],
            "reasons": reasons,
        }

    def _log_transitions(self, now, level, reasons):
        cfg = self.cfg
        prev = self._level
        why = "; ".join(reasons) if reasons else "multiple signals"
        if level == 2 and prev < 2:
            if now - self._last_alert_t > cfg.alert_cooldown_s:
                self.alerts += 1
                self._last_alert_t = now
                self._was_critical = True
                self._push("danger", f"ALERT - {why}")
        elif level == 1 and prev == 0:
            if now - self._last_warn_event_t > cfg.alert_cooldown_s:
                self._last_warn_event_t = now
                self._push("warn", f"Warning - {why}")
        elif level == 0 and self._was_critical:
            self._was_critical = False
            self._push("info", "Driver alert again")
