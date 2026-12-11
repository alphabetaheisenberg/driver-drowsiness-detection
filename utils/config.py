"""
config.py - every tunable number in DrowseGuard lives here.

Nothing else in the project hard-codes a threshold, so tuning the system
(or explaining a value in an interview) means looking at exactly one file.
All durations are in SECONDS (not frames), so behaviour is the same on a
15 FPS laptop and a 30 FPS camera.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # ------------------------------------------------------------------ eyes
    # Used until calibration finishes (or if it fails): classic EAR cut-off.
    default_ear_threshold: float = 0.25
    # After calibration: threshold = ratio * this driver's own open-eye EAR.
    ear_threshold_ratio: float = 0.75
    ear_threshold_min: float = 0.15
    ear_threshold_max: float = 0.30
    # Calibration is rejected if the "open eye" EAR is lower than this
    # (it means the driver's eyes were closed / squinting while calibrating).
    calibration_min_open_ear: float = 0.18
    # An eye counts as "mostly closed" (for PERCLOS) below ratio * open EAR.
    perclos_closed_ratio: float = 0.5
    # If the two eyes disagree by more than this, one is probably occluded
    # (glare, hand, hair) -> use the more-open eye instead of the average.
    ear_asymmetry_limit: float = 0.12
    # Frames of smoothing (moving average) applied to EAR / MAR / pose.
    ear_smooth_frames: int = 3
    pose_smooth_frames: int = 5

    # ------------------------------------------------- blinks & eye closure
    # An eye closure only "ends" once the eye has stayed open this long
    # (debounce: one noisy frame can no longer reset the timer).
    reopen_grace_s: float = 0.12
    blink_min_s: float = 0.05      # shorter than this = landmark noise
    blink_max_s: float = 0.50      # longer than this is not a normal blink
    eye_warn_s: float = 0.50       # continuous closure -> WARNING
    eye_critical_s: float = 0.80   # continuous closure -> CRITICAL (microsleep)

    # ---------------------------------------------------------------- PERCLOS
    perclos_window_s: float = 60.0
    perclos_min_window_s: float = 15.0   # don't judge before this much data
    perclos_warn: float = 0.15
    perclos_critical: float = 0.25

    # ------------------------------------------------------------------ yawn
    mar_yawn_threshold: float = 0.60
    yawn_min_s: float = 1.2
    yawn_window_s: float = 600.0
    yawn_warn_count: int = 2             # yawns inside the window -> WARNING

    # ------------------------------------------- head pose (vs. neutral pose)
    yaw_limit_deg: float = 35.0
    pitch_down_limit_deg: float = 20.0
    pitch_up_limit_deg: float = 25.0
    head_warn_s: float = 0.8
    head_critical_s: float = 1.5

    # ------------------------------------------------------------- face lost
    no_face_warn_s: float = 2.0
    no_face_critical_s: float = 5.0

    # ----------------------------------------------------------- calibration
    calibration_s: float = 5.0
    calibration_min_samples: int = 30

    # ------------------------------------------------------------- lighting
    low_light_brightness: float = 80.0   # mean pixel value 0-255

    # ----------------------------------------------------------------- misc
    max_dt_s: float = 0.25               # ignore longer gaps between frames
    alert_cooldown_s: float = 3.0        # min gap between two counted alerts
