"""Proje genelindeki sabitler."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SEQ_DIR = DATA_DIR / "sequences"   # eğitim için özellik dizileri: <işaret>/<n>.npy
SIGN_DIR = DATA_DIR / "signs"      # metin→işaret için oynatılacak referans kayıtlar: <işaret>.npz
MODEL_PATH = ROOT / "models" / "tid_gru.pt"

SEQ_LEN = 30            # bir işaret örneği = 30 kare (~1 sn @30fps)
SAMPLES_PER_SIGN = 30   # her işaret için varsayılan kayıt sayısı

# Yüz ifadesi (non-manual) için kullanılan yüz noktaları: kaşlar, gözler, dudaklar
FACE_IDX = [
    # kaşlar
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    # gözler
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
    # dudaklar
    61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, 13, 14,
    # burun ucu, çene
    1, 152,
]
POSE_IDX = list(range(17))  # üst gövde: yüz, omuzlar, dirsekler, bilekler

N_POSE = len(POSE_IDX) * 3
N_FACE = len(FACE_IDX) * 3
N_HAND = 21 * 3
N_EXPR = 4  # ağız açıklığı, sol/sağ kaş kalkıklığı, göz açıklığı
FEATURE_DIM = N_POSE + N_FACE + 2 * N_HAND + N_EXPR
