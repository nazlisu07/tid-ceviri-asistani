"""MediaPipe Holistic ile eklem noktası (pose, eller, yüz) çıkarımı ve özellik vektörü üretimi."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from .config import FACE_IDX, FEATURE_DIM, N_EXPR, POSE_IDX

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


@dataclass
class Frame:
    """Tek kareye ait ham (görüntü koordinatlı) noktalar. Eksik parçalar sıfırdır."""

    pose: np.ndarray   # (33, 3)
    face: np.ndarray   # (len(FACE_IDX), 3)
    lh: np.ndarray     # (21, 3)
    rh: np.ndarray     # (21, 3)

    @property
    def has_hands(self) -> bool:
        return bool(self.lh.any() or self.rh.any())


def _to_array(lms, n: int, idx: list[int] | None = None) -> np.ndarray:
    if lms is None:
        return np.zeros((n if idx is None else len(idx), 3), dtype=np.float32)
    pts = lms.landmark if idx is None else [lms.landmark[i] for i in idx]
    return np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)


def create_holistic(**kwargs):
    opts = dict(model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5, refine_face_landmarks=False)
    opts.update(kwargs)
    return mp_holistic.Holistic(**opts)


def process(holistic, bgr: np.ndarray):
    """BGR kareyi işler; (MediaPipe sonucu, Frame) döner."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    res = holistic.process(rgb)
    frame = Frame(
        pose=_to_array(res.pose_landmarks, 33),
        face=_to_array(res.face_landmarks, 468, FACE_IDX),
        lh=_to_array(res.left_hand_landmarks, 21),
        rh=_to_array(res.right_hand_landmarks, 21),
    )
    return res, frame


def draw(bgr: np.ndarray, res) -> None:
    """Algılanan noktaları kare üzerine çizer."""
    if res.face_landmarks:
        mp_drawing.draw_landmarks(
            bgr, res.face_landmarks, mp_holistic.FACEMESH_CONTOURS, None,
            mp_styles.get_default_face_mesh_contours_style(),
        )
    if res.pose_landmarks:
        mp_drawing.draw_landmarks(bgr, res.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                                  mp_styles.get_default_pose_landmarks_style())
    for hand in (res.left_hand_landmarks, res.right_hand_landmarks):
        if hand:
            mp_drawing.draw_landmarks(bgr, hand, mp_holistic.HAND_CONNECTIONS,
                                      mp_styles.get_default_hand_landmarks_style(),
                                      mp_styles.get_default_hand_connections_style())


# --- Özellik çıkarımı -------------------------------------------------------

# FACE_IDX içindeki konumlar (yüz ifadesi özellikleri için)
_F = {v: i for i, v in enumerate(FACE_IDX)}


def _expression_features(face: np.ndarray, scale: float) -> np.ndarray:
    """Yüz ifadesi: ağız açıklığı, kaş kalkıklığı (sol/sağ), göz açıklığı. Ölçeğe göre normalize."""
    if not face.any():
        return np.zeros(N_EXPR, dtype=np.float32)
    d = lambda a, b: float(np.linalg.norm(face[_F[a], :2] - face[_F[b], :2]))
    mouth_open = d(13, 14)
    brow_left = d(105, 158)
    brow_right = d(334, 385)
    eye_open = (d(160, 144) + d(385, 380)) / 2
    return np.array([mouth_open, brow_left, brow_right, eye_open], dtype=np.float32) / max(scale, 1e-6)


def to_features(frame: Frame) -> np.ndarray:
    """Kareyi kişiden/kameradan bağımsız bir vektöre çevirir.

    Tüm noktalar omuz orta noktasına göre ötelenip omuz genişliğine bölünür; böylece
    kişinin kameraya uzaklığı ve kadrajdaki konumu sonucu etkilemez. Eller ayrıca
    kendi bileklerine göre de normalize edilir ki el şekli bilgisi korunsun.
    """
    pose = frame.pose
    if pose.any():
        center = (pose[11] + pose[12]) / 2
        scale = float(np.linalg.norm(pose[11, :2] - pose[12, :2])) or 1.0
    else:
        center, scale = np.zeros(3, dtype=np.float32), 1.0

    def norm(pts: np.ndarray) -> np.ndarray:
        if not pts.any():
            return np.zeros_like(pts).ravel()
        return ((pts - center) / scale).ravel()

    def hand(pts: np.ndarray) -> np.ndarray:
        if not pts.any():
            return np.zeros(21 * 3, dtype=np.float32)
        local = pts - pts[0]  # bileğe göre
        size = float(np.linalg.norm(local[9, :2])) or 1.0  # bilek → orta parmak kökü
        local = local / size
        local[0] = (pts[0] - center) / scale  # bilek noktası: gövdeye göre global konum
        return local.ravel()

    feats = np.concatenate([
        norm(pose[POSE_IDX]),
        norm(frame.face),
        hand(frame.lh),
        hand(frame.rh),
        _expression_features(frame.face, scale),
    ]).astype(np.float32)
    assert feats.shape[0] == FEATURE_DIM, feats.shape
    return feats
