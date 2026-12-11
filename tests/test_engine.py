"""Unit tests for FatigueEngine - driven by a fake 30 FPS timeline, no camera needed."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import Config          # noqa: E402
from utils.engine import FatigueEngine   # noqa: E402

FPS = 30.0
OPEN, CLOSED = 0.32, 0.08                # typical EAR values


class Sim:
    """Feeds an engine frame by frame and keeps the simulated clock."""

    def __init__(self, engine):
        self.e = engine
        self.t = 100.0
        self.last = None

    def run(self, seconds, ear=OPEN, mar=0.1, pitch=0.0, yaw=0.0, face=True):
        for _ in range(int(round(seconds * FPS))):
            self.t += 1.0 / FPS
            if face:
                self.last = self.e.update(self.t, True, ear=ear, mar=mar,
                                          pitch=pitch, yaw=yaw)
            else:
                self.last = self.e.update(self.t, False)
        return self.last


def calibrated_sim(**kw):
    sim = Sim(FatigueEngine(**kw))
    sim.run(6.0)                          # 6 s of relaxed, eyes-open driving
    return sim


class CalibrationTests(unittest.TestCase):
    def test_threshold_is_personalised(self):
        sim = Sim(FatigueEngine())
        out = sim.run(6.0, ear=0.40)
        self.assertFalse(out["calibrating"])
        self.assertAlmostEqual(out["ear_threshold"], 0.30, places=2)  # 0.75*0.40, clamped to max

    def test_narrow_eyes_get_lower_threshold(self):
        sim = Sim(FatigueEngine())
        out = sim.run(6.0, ear=0.26)
        self.assertAlmostEqual(out["ear_threshold"], 0.75 * 0.26, places=2)

    def test_failed_calibration_falls_back_to_default(self):
        sim = Sim(FatigueEngine())
        out = sim.run(6.0, ear=0.10)      # eyes closed while calibrating
        self.assertEqual(out["ear_threshold"], Config().default_ear_threshold)
        self.assertFalse(out["calibrated"])

    def test_status_is_calibrating_first(self):
        sim = Sim(FatigueEngine())
        out = sim.run(1.0)
        self.assertEqual(out["status"], "Calibrating")
        self.assertEqual(out["risk_level"], 0)


class EyeTests(unittest.TestCase):
    def test_normal_blink_is_counted_not_alerted(self):
        sim = calibrated_sim()
        sim.run(0.2, ear=CLOSED)
        out = sim.run(1.0)
        self.assertEqual(out["blinks"], 1)
        self.assertEqual(out["alerts"], 0)
        self.assertEqual(out["risk_level"], 0)

    def test_quick_shallow_blinks_are_all_counted(self):
        """Regression: smoothing the EAR used to hide quick, shallow blinks."""
        sim = calibrated_sim()
        for _ in range(10):
            for ear in (0.22, 0.19, 0.24):    # ~3 frames, dips only just below threshold
                sim.t += 1.0 / FPS
                sim.last = sim.e.update(sim.t, True, ear=ear, mar=0.1, pitch=0.0, yaw=0.0)
            sim.run(1.0)
        self.assertEqual(sim.last["blinks"], 10)
        self.assertEqual(sim.last["alerts"], 0)

    def test_single_frame_noise_is_ignored(self):
        sim = calibrated_sim()
        sim.run(1 / FPS, ear=CLOSED)
        out = sim.run(1.0)
        self.assertEqual(out["blinks"], 0)

    def test_long_closure_triggers_drowsy_alert(self):
        sim = calibrated_sim()
        out = sim.run(1.2, ear=CLOSED)
        self.assertEqual(out["status"], "DROWSY")
        self.assertEqual(out["risk_level"], 2)
        self.assertEqual(out["alerts"], 1)

    def test_alert_is_time_based_not_frame_based(self):
        """Same 1-second closure at 12 FPS must alert exactly like at 30 FPS."""
        e = FatigueEngine()
        t = 0.0
        for _ in range(int(6 * 12)):
            t += 1 / 12
            e.update(t, True, ear=OPEN, mar=0.1, pitch=0, yaw=0)
        out = None
        for _ in range(12):               # 1 s of closure
            t += 1 / 12
            out = e.update(t, True, ear=CLOSED, mar=0.1, pitch=0, yaw=0)
        self.assertEqual(out["risk_level"], 2)

    def test_flicker_does_not_reset_closure(self):
        """One 'open' reading inside a long closure must not restart the timer."""
        sim = calibrated_sim()
        sim.run(0.5, ear=CLOSED)
        sim.run(1 / FPS, ear=OPEN)        # sensor glitch
        out = sim.run(0.5, ear=CLOSED)
        self.assertEqual(out["risk_level"], 2)

    def test_recovers_after_eyes_open(self):
        sim = calibrated_sim()
        sim.run(1.2, ear=CLOSED)
        out = sim.run(1.0)
        self.assertEqual(out["risk_level"], 0)
        self.assertEqual(out["status"], "Awake")

    def test_perclos_rises_with_frequent_closures(self):
        sim = calibrated_sim()
        out = None
        for _ in range(8):                # 0.45 s closed every ~2.5 s, for 20 s
            sim.run(2.0)
            out = sim.run(0.45, ear=CLOSED)
        self.assertTrue(out["perclos_ready"])
        self.assertGreater(out["perclos"], 0.10)


class HeadPoseTests(unittest.TestCase):
    def test_head_down_is_distraction_and_pauses_eye_logic(self):
        sim = calibrated_sim()
        out = sim.run(2.0, pitch=35.0, ear=CLOSED)   # head down => EAR unreliable
        self.assertEqual(out["status"], "Distracted")
        self.assertEqual(out["risk_level"], 2)
        self.assertEqual(out["closure_s"], 0.0)       # eyes NOT judged

    def test_short_glance_is_tolerated(self):
        sim = calibrated_sim()
        out = sim.run(0.5, yaw=50.0)
        self.assertEqual(out["risk_level"], 0)

    def test_pose_is_relative_to_neutral(self):
        """A camera mounted so the driver sits at pitch +15 must not false-alarm."""
        sim = Sim(FatigueEngine())
        sim.run(6.0, pitch=15.0)          # calibrate with neutral pitch = 15
        out = sim.run(3.0, pitch=15.0)
        self.assertEqual(out["risk_level"], 0)
        out = sim.run(2.0, pitch=15.0 + 35.0)
        self.assertEqual(out["status"], "Distracted")


class FaceLostTests(unittest.TestCase):
    def test_no_face_escalates(self):
        sim = calibrated_sim()
        out = sim.run(1.0, face=False)
        self.assertEqual((out["status"], out["risk_level"]), ("No Face", 0))
        out = sim.run(2.0, face=False)
        self.assertEqual(out["risk_level"], 1)
        out = sim.run(4.0, face=False)
        self.assertEqual(out["risk_level"], 2)
        self.assertEqual(out["alerts"], 1)

    def test_blocked_camera_at_startup_still_alerts(self):
        sim = Sim(FatigueEngine())             # never sees a face, still calibrating
        out = sim.run(6.0, face=False)
        self.assertEqual(out["status"], "No Face")
        self.assertEqual(out["risk_level"], 2)

    def test_face_returning_clears_alert(self):
        sim = calibrated_sim()
        sim.run(6.0, face=False)
        out = sim.run(1.0)
        self.assertEqual(out["risk_level"], 0)


class YawnTests(unittest.TestCase):
    def test_sustained_open_mouth_is_a_yawn(self):
        sim = calibrated_sim()
        out = sim.run(2.0, mar=0.85)
        self.assertEqual(out["yawns"], 1)
        out = sim.run(1.0)
        self.assertFalse(out["yawning"])

    def test_talking_is_not_a_yawn(self):
        sim = calibrated_sim()
        for _ in range(10):
            sim.run(0.2, mar=0.35)
            out = sim.run(0.2, mar=0.05)
        self.assertEqual(out["yawns"], 0)

    def test_repeated_yawns_raise_warning(self):
        sim = calibrated_sim()
        sim.run(1.6, mar=0.9)
        sim.run(2.0)
        out = sim.run(1.6, mar=0.9)
        sim.run(2.0)
        out = sim.run(1.0)
        self.assertEqual(out["yawns"], 2)
        self.assertGreaterEqual(out["risk_level"], 1)


class MiscTests(unittest.TestCase):
    def test_fusion_two_moderate_signals_can_become_critical(self):
        # 0.75 s of eye closure alone is only a WARNING ...
        alone = calibrated_sim().run(0.75, ear=CLOSED)
        self.assertEqual(alone["risk_level"], 1)
        # ... but the same closure right after a yawn is CRITICAL.
        sim = calibrated_sim()
        sim.run(1.6, mar=0.9)
        out = sim.run(0.75, ear=CLOSED, mar=0.9)
        self.assertEqual(out["risk_level"], 2)

    def test_reset_keeps_calibration(self):
        sim = calibrated_sim()
        thr = sim.last["ear_threshold"]
        sim.run(1.2, ear=CLOSED)
        sim.e.reset()
        out = sim.run(0.5)
        self.assertEqual(out["alerts"], 0)
        self.assertEqual(out["ear_threshold"], thr)
        self.assertFalse(out["calibrating"])

    def test_events_are_recorded_and_incremental(self):
        sim = calibrated_sim()
        sim.run(1.2, ear=CLOSED)
        events = sim.e.events_since(0)
        self.assertTrue(any(ev["level"] == "danger" for ev in events))
        last = sim.e.last_event_id
        self.assertEqual(sim.e.events_since(last), [])

    def test_fallback_mode_uses_eyes_closed_flag(self):
        e = FatigueEngine(auto_calibrate=False)
        t, out = 0.0, None
        for _ in range(45):               # 1.5 s "eyes not found"
            t += 1 / 30
            out = e.update(t, True, eyes_closed=True)
        self.assertEqual(out["status"], "DROWSY")


if __name__ == "__main__":
    unittest.main()
