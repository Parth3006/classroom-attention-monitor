"""CPU-friendly classroom attention monitoring engine using MediaPipe Face Mesh.

All video frames are processed strictly in memory. No images, video clips,
facial embeddings, or personally identifiable information are ever stored.
Temporary anonymous IDs (S1, S2, ...) are assigned solely by 2D position
proximity within the active session to support per-face temporal smoothing
and drowsiness duration tracking.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

# Frame and performance configuration (CPU-only, ~10-15 FPS target)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 12
JPEG_QUALITY = 80
MAX_NUM_FACES = 5

# Attention cue thresholds
YAW_AWAY_THRESHOLD = 25.0      # degrees
PITCH_AWAY_THRESHOLD = 20.0    # degrees
EAR_DROWSY_THRESHOLD = 0.22    # Eye Aspect Ratio threshold
DROWSY_DURATION_SEC = 1.5      # continuous seconds below EAR threshold
GAZE_LEFT_THRESHOLD = 0.35     # horizontal iris ratio (< = looking left)
GAZE_RIGHT_THRESHOLD = 0.65    # horizontal iris ratio (> = looking right)

# Score weights (must sum to 1.0)
WEIGHT_POSE = 0.45
WEIGHT_GAZE = 0.30
WEIGHT_EAR = 0.25

# Smoothing and classification
SMOOTHING_WINDOW = 30          # frames
ATTENTIVE_SCORE_THRESHOLD = 60.0

# Class-level alert configuration
ALERT_ATTENTION_THRESHOLD = 50.0
ALERT_DURATION_SEC = 10.0

# Anonymous centroid tracking expiry
TRACK_MAX_DISTANCE_PX = 95.0
TRACK_EXPIRY_SEC = 1.5

# Logging configuration
LOG_INTERVAL_SEC = 1.0
MAX_LOG_ROWS = 86400           # up to 24 hours at 1 row/sec

# BGR colors for OpenCV overlays
COLOR_ATTENTIVE = (82, 214, 129)   # Green
COLOR_DISTRACTED = (82, 82, 245)   # Red
COLOR_DROWSY = (45, 200, 250)      # Yellow / Amber
COLOR_TEXT = (245, 247, 250)
COLOR_BG_DARK = (18, 22, 30)

# MediaPipe Face Mesh landmark indices
# 6 standard landmarks for solvePnP head pose (unflipped classroom camera view:
# viewer's left eye is MediaPipe right eye [33], viewer's right eye is [263])
POSE_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

# 3D generic face model points in image-aligned coordinates (X right, Y down, Z back)
FACE_MODEL_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip (1)
        (0.0, 330.0, 65.0),       # Chin (152)
        (-225.0, -170.0, 135.0),  # Left-in-image outer eye corner (33)
        (225.0, -170.0, 135.0),   # Right-in-image outer eye corner (263)
        (-150.0, 150.0, 125.0),   # Left-in-image mouth corner (61)
        (150.0, 150.0, 125.0),    # Right-in-image mouth corner (291)
    ],
    dtype=np.float64,
)

# Eye landmarks for EAR: [outer/left, top1, top2, inner/right, bottom2, bottom1]
LEFT_IMG_EYE_EAR_IDS = [33, 160, 158, 133, 153, 144]
RIGHT_IMG_EYE_EAR_IDS = [362, 385, 387, 263, 373, 380]

# Iris and corner landmarks (requires refine_landmarks=True)
LEFT_IMG_IRIS_CENTER = 468
LEFT_IMG_EYE_CORNERS = (33, 133)
RIGHT_IMG_IRIS_CENTER = 473
RIGHT_IMG_EYE_CORNERS = (362, 263)


@dataclass
class FaceTrack:
    """Ephemeral anonymous tracking state for a single detected face."""

    track_id: int
    centroid: Tuple[float, float]
    last_seen: float
    scores: deque = field(default_factory=lambda: deque(maxlen=SMOOTHING_WINDOW))
    low_ear_since: Optional[float] = None
    is_drowsy: bool = False


@dataclass
class FaceMetrics:
    """Per-face computed attention cues for a single frame."""

    label_id: str
    bbox: Tuple[int, int, int, int]
    yaw: float
    pitch: float
    ear: float
    gaze_ratio: float
    gaze_dir: str
    looking_away: bool
    is_drowsy: bool
    raw_score: float
    smoothed_score: float
    status: str  # "Attentive", "Distracted", or "Drowsy"


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def _landmark_xy(landmarks, index: int, width: int, height: int) -> np.ndarray:
    lm = landmarks[index]
    return np.array([lm.x * width, lm.y * height], dtype=np.float64)


def compute_ear(landmarks, eye_ids: List[int], width: int, height: int) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 eye contour landmarks."""
    pts = [_landmark_xy(landmarks, idx, width, height) for idx in eye_ids]
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h = np.linalg.norm(pts[0] - pts[3])
    if h < 1e-6:
        return 0.0
    return float((v1 + v2) / (2.0 * h))


def compute_gaze(landmarks, width: int, height: int) -> Tuple[float, str]:
    """Compute horizontal iris position ratio relative to inner/outer eye corners.

    Returns (ratio, direction_label) where ~0.50 is centered.
    """
    ratios = []
    for iris_id, (corner_a, corner_b) in (
        (LEFT_IMG_IRIS_CENTER, LEFT_IMG_EYE_CORNERS),
        (RIGHT_IMG_IRIS_CENTER, RIGHT_IMG_EYE_CORNERS),
    ):
        iris_pt = _landmark_xy(landmarks, iris_id, width, height)
        pa = _landmark_xy(landmarks, corner_a, width, height)
        pb = _landmark_xy(landmarks, corner_b, width, height)

        eye_vec = pb - pa
        eye_len_sq = float(np.dot(eye_vec, eye_vec))
        if eye_len_sq < 1e-6:
            continue

        # Project iris onto the eye corner line for roll invariance
        proj = float(np.dot(iris_pt - pa, eye_vec) / eye_len_sq)
        ratios.append(proj)

    if not ratios:
        return 0.5, "Center"

    # Flip projection if viewer's left corner had larger x (rare inverted face)
    ratio = float(np.mean(ratios))
    ratio = _clamp(ratio, 0.0, 1.0)

    if ratio < GAZE_LEFT_THRESHOLD:
        direction = "Left"
    elif ratio > GAZE_RIGHT_THRESHOLD:
        direction = "Right"
    else:
        direction = "Center"
    return ratio, direction


def compute_head_pose(landmarks, width: int, height: int) -> Tuple[float, float]:
    """Estimate head yaw and pitch angles (degrees) via cv2.solvePnP."""
    image_points = np.array(
        [_landmark_xy(landmarks, idx, width, height) for idx in POSE_LANDMARK_IDS],
        dtype=np.float64,
    )

    focal_length = float(width)
    center = (width / 2.0, height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, _ = cv2.solvePnP(
        FACE_MODEL_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rvec)
    # Extract yaw (around Y) and pitch (around X) directly from rotation matrix
    # Using Y-X-Z style decomposition avoids ±180 wrap spikes near neutral pose
    sy = math.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])
    if sy > 1e-6:
        pitch_rad = math.atan2(rmat[2, 1], rmat[2, 2])
        yaw_rad = math.atan2(-rmat[2, 0], sy)
    else:
        pitch_rad = math.atan2(-rmat[1, 2], rmat[1, 1])
        yaw_rad = math.atan2(-rmat[2, 0], sy)

    yaw_deg = math.degrees(yaw_rad)
    pitch_deg = math.degrees(pitch_rad)
    return float(yaw_deg), float(pitch_deg)


def calculate_attention_score(
    yaw: float,
    pitch: float,
    ear: float,
    gaze_ratio: float,
    looking_away: bool,
    is_drowsy: bool,
    gaze_away: Optional[bool] = None,
) -> float:
    """Compute weighted raw attention score in [0, 100] from the three cues.

    Caps the raw score below the Attentive threshold (60) when the student is
    looking away with their head, looking clearly off-center with their eyes,
    or flagged as drowsy. Brief eye movements are smoothed out by the 30-frame
    rolling average in AttentionMonitor.
    """
    if gaze_away is None:
        gaze_away = (gaze_ratio < GAZE_LEFT_THRESHOLD) or (gaze_ratio > GAZE_RIGHT_THRESHOLD)

    # Head pose sub-score
    yaw_penalty = (abs(yaw) / YAW_AWAY_THRESHOLD) * 45.0
    pitch_penalty = (abs(pitch) / PITCH_AWAY_THRESHOLD) * 45.0
    pose_score = _clamp(100.0 - max(yaw_penalty, pitch_penalty) - 0.25 * min(yaw_penalty, pitch_penalty))
    if looking_away:
        pose_score = min(pose_score, 20.0)

    # Gaze sub-score (centered around 0.50; tolerant inside [0.38, 0.62])
    gaze_dev = abs(gaze_ratio - 0.50)
    if gaze_dev <= 0.12:
        gaze_score = 100.0
    else:
        gaze_score = _clamp(100.0 - ((gaze_dev - 0.12) / 0.23) * 100.0)
    if gaze_away:
        gaze_score = min(gaze_score, 20.0)

    # Eye alertness / EAR sub-score
    if ear >= 0.26:
        ear_score = 100.0
    elif ear <= 0.16:
        ear_score = 0.0
    else:
        ear_score = _clamp(((ear - 0.16) / (0.26 - 0.16)) * 100.0)

    if is_drowsy:
        ear_score = 0.0

    raw = WEIGHT_POSE * pose_score + WEIGHT_GAZE * gaze_score + WEIGHT_EAR * ear_score
    if gaze_away:
        raw = min(raw, 50.0)
    if looking_away:
        raw = min(raw, 48.0)
    if is_drowsy:
        raw = min(raw, 35.0)
    return _clamp(raw)


def _create_status_frame(message: str, submessage: str = "") -> np.ndarray:
    """Render a clean 640x480 placeholder frame when webcam is unavailable."""
    frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), COLOR_BG_DARK, dtype=np.uint8)
    cv2.rectangle(frame, (16, 16), (FRAME_WIDTH - 16, FRAME_HEIGHT - 16), (48, 56, 72), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size, _ = cv2.getTextSize(message, font, 0.72, 2)
    tx = (FRAME_WIDTH - text_size[0]) // 2
    ty = FRAME_HEIGHT // 2 - 8
    cv2.putText(frame, message, (tx, ty), font, 0.72, (235, 240, 248), 2, cv2.LINE_AA)

    if submessage:
        sub_size, _ = cv2.getTextSize(submessage, font, 0.48, 1)
        sx = (FRAME_WIDTH - sub_size[0]) // 2
        cv2.putText(frame, submessage, (sx, ty + 32), font, 0.48, (150, 163, 184), 1, cv2.LINE_AA)

    return frame


class AttentionMonitor:
    """Thread-safe webcam capture, MediaPipe analysis, MJPEG buffering, and logging."""

    def __init__(self, camera_index: int = 0) -> None:
        self.camera_index = camera_index
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._cap: Optional[cv2.VideoCapture] = None
        self._face_mesh: Optional[mp.solutions.face_mesh.FaceMesh] = None

        # Anonymous session-only tracking
        self._tracks: Dict[int, FaceTrack] = {}
        self._next_track_id = 1

        # Alert timing
        self._low_attention_since: Optional[float] = None

        # Performance and logging timers
        self._last_log_time = 0.0
        self._fps_ema = 0.0
        self._prev_frame_time = time.monotonic()

        # Latest encoded frame and stats snapshot
        placeholder = _create_status_frame("Initializing camera...", "Processing strictly in memory")
        _, buf = cv2.imencode(".jpg", placeholder, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        self._latest_jpeg: bytes = buf.tobytes()
        self._latest_stats: Dict[str, object] = {
            "attention_pct": 0.0,
            "total_students": 0,
            "attentive_count": 0,
            "distracted_count": 0,
            "drowsy_count": 0,
            "alert": False,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._session_logs: List[Dict[str, object]] = []

    def start(self) -> None:
        """Start the background capture and inference thread."""
        with self._lock:
            if self._running:
                return
            self._running = True

        self._thread = threading.Thread(target=self._run_loop, name="attention-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the background thread and release webcam/MediaPipe resources."""
        with self._lock:
            self._running = False

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        self._release_resources()

    def get_latest_jpeg(self) -> bytes:
        """Return the most recent annotated JPEG frame bytes."""
        with self._lock:
            return self._latest_jpeg

    def get_stats(self) -> Dict[str, object]:
        """Return the latest JSON-serializable classroom statistics."""
        with self._lock:
            return dict(self._latest_stats)

    def get_logs_dataframe(self) -> pd.DataFrame:
        """Return anonymous aggregate session engagement logs as a Pandas DataFrame."""
        columns = [
            "timestamp",
            "attention_pct",
            "total_students",
            "attentive_count",
            "distracted_count",
            "drowsy_count",
            "alert",
            "avg_yaw",
            "avg_pitch",
            "avg_ear",
        ]
        with self._lock:
            if not self._session_logs:
                return pd.DataFrame(columns=columns)
            return pd.DataFrame(self._session_logs, columns=columns)

    def _init_camera(self) -> Optional[cv2.VideoCapture]:
        """Open webcam index 0 with Windows DirectShow preference and safe fallback."""
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            return None

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _init_face_mesh(self):
        return mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=MAX_NUM_FACES,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def _release_resources(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        if self._face_mesh is not None:
            try:
                self._face_mesh.close()
            except Exception:
                pass
            self._face_mesh = None

    def _match_track(self, centroid: Tuple[float, float], now: float, used_ids: set) -> FaceTrack:
        """Match a face centroid to an existing anonymous track or create a new one."""
        best_id: Optional[int] = None
        best_dist = TRACK_MAX_DISTANCE_PX

        for tid, track in self._tracks.items():
            if tid in used_ids:
                continue
            dist = math.hypot(centroid[0] - track.centroid[0], centroid[1] - track.centroid[1])
            if dist < best_dist:
                best_dist = dist
                best_id = tid

        if best_id is not None:
            track = self._tracks[best_id]
            track.centroid = centroid
            track.last_seen = now
            used_ids.add(best_id)
            return track

        new_id = self._next_track_id
        self._next_track_id += 1
        track = FaceTrack(track_id=new_id, centroid=centroid, last_seen=now)
        self._tracks[new_id] = track
        used_ids.add(new_id)
        return track

    def _prune_stale_tracks(self, now: float) -> None:
        stale_ids = [
            tid for tid, track in self._tracks.items() if (now - track.last_seen) > TRACK_EXPIRY_SEC
        ]
        for tid in stale_ids:
            del self._tracks[tid]

    def _draw_face_overlay(self, frame: np.ndarray, metrics: FaceMetrics) -> None:
        x1, y1, x2, y2 = metrics.bbox
        if metrics.status == "Drowsy":
            color = COLOR_DROWSY
        elif metrics.status == "Attentive":
            color = COLOR_ATTENTIVE
        else:
            color = COLOR_DISTRACTED

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Primary label banner above box
        header = f"{metrics.label_id} | {metrics.status} | {metrics.smoothed_score:.0f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(header, font, 0.5, 1)
        banner_y1 = max(0, y1 - th - 10)
        banner_y2 = banner_y1 + th + 10
        banner_x2 = min(frame.shape[1] - 1, x1 + tw + 10)
        cv2.rectangle(frame, (x1, banner_y1), (banner_x2, banner_y2), color, -1)
        text_color = (16, 20, 26)
        cv2.putText(frame, header, (x1 + 5, banner_y2 - baseline - 3), font, 0.5, text_color, 1, cv2.LINE_AA)

        # Compact cue readout below box
        sub = f"Y:{metrics.yaw:+.0f} P:{metrics.pitch:+.0f} EAR:{metrics.ear:.2f} G:{metrics.gaze_dir}"
        (sw, sh), _ = cv2.getTextSize(sub, font, 0.4, 1)
        sub_y1 = min(frame.shape[0] - sh - 6, y2 + 2)
        sub_x2 = min(frame.shape[1] - 1, x1 + sw + 8)
        cv2.rectangle(frame, (x1, sub_y1), (sub_x2, sub_y1 + sh + 6), (20, 24, 34), -1)
        cv2.putText(frame, sub, (x1 + 4, sub_y1 + sh + 2), font, 0.4, COLOR_TEXT, 1, cv2.LINE_AA)

    def _draw_hud(self, frame: np.ndarray, attention_pct: float, total: int, alert: bool) -> None:
        """Draw compact top-left telemetry strip directly on the processed frame."""
        hud_w, hud_h = 265, 30
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (10 + hud_w, 10 + hud_h), (14, 18, 26), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        dot_color = COLOR_DISTRACTED if alert else (COLOR_ATTENTIVE if total > 0 else (148, 163, 184))
        cv2.circle(frame, (24, 25), 5, dot_color, -1)

        text = f"FPS: {self._fps_ema:4.1f}  |  Faces: {total}  |  Attn: {attention_pct:.0f}%"
        cv2.putText(frame, text, (36, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1, cv2.LINE_AA)

    def _process_frame(self, frame: np.ndarray, now: float) -> Tuple[np.ndarray, Dict[str, object], Dict[str, float]]:
        resized = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._face_mesh.process(rgb)
        rgb.flags.writeable = True

        face_metrics_list: List[FaceMetrics] = []
        used_ids = set()

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                lms = face_landmarks.landmark
                xs = [lm.x * FRAME_WIDTH for lm in lms]
                ys = [lm.y * FRAME_HEIGHT for lm in lms]

                x1 = max(0, int(min(xs)) - 8)
                y1 = max(0, int(min(ys)) - 8)
                x2 = min(FRAME_WIDTH - 1, int(max(xs)) + 8)
                y2 = min(FRAME_HEIGHT - 1, int(max(ys)) + 8)
                centroid = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

                track = self._match_track(centroid, now, used_ids)

                yaw, pitch = compute_head_pose(lms, FRAME_WIDTH, FRAME_HEIGHT)
                looking_away = (abs(yaw) > YAW_AWAY_THRESHOLD) or (abs(pitch) > PITCH_AWAY_THRESHOLD)

                ear_left = compute_ear(lms, LEFT_IMG_EYE_EAR_IDS, FRAME_WIDTH, FRAME_HEIGHT)
                ear_right = compute_ear(lms, RIGHT_IMG_EYE_EAR_IDS, FRAME_WIDTH, FRAME_HEIGHT)
                ear = (ear_left + ear_right) / 2.0

                if ear < EAR_DROWSY_THRESHOLD:
                    if track.low_ear_since is None:
                        track.low_ear_since = now
                    track.is_drowsy = (now - track.low_ear_since) >= DROWSY_DURATION_SEC
                else:
                    track.low_ear_since = None
                    track.is_drowsy = False

                gaze_ratio, gaze_dir = compute_gaze(lms, FRAME_WIDTH, FRAME_HEIGHT)

                raw_score = calculate_attention_score(
                    yaw=yaw,
                    pitch=pitch,
                    ear=ear,
                    gaze_ratio=gaze_ratio,
                    looking_away=looking_away,
                    is_drowsy=track.is_drowsy,
                )
                track.scores.append(raw_score)
                smoothed_score = float(np.mean(track.scores))

                if track.is_drowsy:
                    status = "Drowsy"
                elif smoothed_score >= ATTENTIVE_SCORE_THRESHOLD:
                    status = "Attentive"
                else:
                    status = "Distracted"

                face_metrics_list.append(
                    FaceMetrics(
                        label_id=f"S{track.track_id}",
                        bbox=(x1, y1, x2, y2),
                        yaw=yaw,
                        pitch=pitch,
                        ear=ear,
                        gaze_ratio=gaze_ratio,
                        gaze_dir=gaze_dir,
                        looking_away=looking_away,
                        is_drowsy=track.is_drowsy,
                        raw_score=raw_score,
                        smoothed_score=smoothed_score,
                        status=status,
                    )
                )

        self._prune_stale_tracks(now)

        total_students = len(face_metrics_list)
        if total_students > 0:
            attention_pct = round(float(np.mean([m.smoothed_score for m in face_metrics_list])), 1)
            attentive_count = sum(1 for m in face_metrics_list if (not m.is_drowsy and m.smoothed_score >= ATTENTIVE_SCORE_THRESHOLD))
            drowsy_count = sum(1 for m in face_metrics_list if m.is_drowsy)
            distracted_count = total_students - attentive_count
            avg_yaw = round(float(np.mean([m.yaw for m in face_metrics_list])), 1)
            avg_pitch = round(float(np.mean([m.pitch for m in face_metrics_list])), 1)
            avg_ear = round(float(np.mean([m.ear for m in face_metrics_list])), 3)
        else:
            attention_pct = 0.0
            attentive_count = 0
            distracted_count = 0
            drowsy_count = 0
            avg_yaw = 0.0
            avg_pitch = 0.0
            avg_ear = 0.0

        # Class-level alert: attention strictly below 50% for 10+ continuous seconds
        if total_students > 0 and attention_pct < ALERT_ATTENTION_THRESHOLD:
            if self._low_attention_since is None:
                self._low_attention_since = now
            alert = (now - self._low_attention_since) >= ALERT_DURATION_SEC
        else:
            self._low_attention_since = None
            alert = False

        for metrics in face_metrics_list:
            self._draw_face_overlay(resized, metrics)

        dt = max(1e-3, now - self._prev_frame_time)
        self._prev_frame_time = now
        inst_fps = 1.0 / dt
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * inst_fps)

        self._draw_hud(resized, attention_pct, total_students, alert)

        stats = {
            "attention_pct": attention_pct,
            "total_students": total_students,
            "attentive_count": attentive_count,
            "distracted_count": distracted_count,
            "drowsy_count": drowsy_count,
            "alert": alert,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        averages = {"avg_yaw": avg_yaw, "avg_pitch": avg_pitch, "avg_ear": avg_ear}
        return resized, stats, averages

    def _run_loop(self) -> None:
        self._face_mesh = self._init_face_mesh()
        frame_interval = 1.0 / TARGET_FPS
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]

        while True:
            with self._lock:
                if not self._running:
                    break

            loop_start = time.monotonic()

            if self._cap is None or not self._cap.isOpened():
                self._cap = self._init_camera()
                if self._cap is None:
                    err_frame = _create_status_frame(
                        "Webcam Not Available",
                        f"Retrying camera index {self.camera_index}...",
                    )
                    _, buf = cv2.imencode(".jpg", err_frame, encode_params)
                    with self._lock:
                        self._latest_jpeg = buf.tobytes()
                        self._latest_stats = {
                            "attention_pct": 0.0,
                            "total_students": 0,
                            "attentive_count": 0,
                            "distracted_count": 0,
                            "drowsy_count": 0,
                            "alert": False,
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        }
                    time.sleep(1.5)
                    continue

            ret, frame = self._cap.read()
            if not ret or frame is None:
                self._cap.release()
                self._cap = None
                time.sleep(0.5)
                continue

            now = time.monotonic()
            annotated, stats, averages = self._process_frame(frame, now)
            ok, buf = cv2.imencode(".jpg", annotated, encode_params)

            if ok:
                with self._lock:
                    self._latest_jpeg = buf.tobytes()
                    self._latest_stats = stats

                    if (now - self._last_log_time) >= LOG_INTERVAL_SEC:
                        self._last_log_time = now
                        log_row = dict(stats)
                        log_row.update(averages)
                        self._session_logs.append(log_row)
                        if len(self._session_logs) > MAX_LOG_ROWS:
                            del self._session_logs[: len(self._session_logs) - MAX_LOG_ROWS]

            elapsed = time.monotonic() - loop_start
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        self._release_resources()
