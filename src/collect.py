"""Web kamerasıyla işaret kaydı.

Her işaret için SEQ_LEN karelik örnekler toplar:
  - data/sequences/<işaret>/<n>.npy  → model eğitimi için özellik dizisi (SEQ_LEN, FEATURE_DIM)
  - data/signs/<işaret>.npz          → metin→işaret yönü için oynatılacak referans kayıt (ilk örnek)

Kullanım:
    python -m src.collect merhaba teşekkürler ben sen evet hayır --samples 30
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from .config import SAMPLES_PER_SIGN, SEQ_DIR, SEQ_LEN, SIGN_DIR
from .landmarks import create_holistic, draw, process, to_features


def put(img, text, y, color=(255, 255, 255), scale=0.8):
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def save_reference(sign: str, frames) -> None:
    SIGN_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        SIGN_DIR / f"{sign}.npz",
        pose=np.stack([f.pose for f in frames]),
        face=np.stack([f.face for f in frames]),
        lh=np.stack([f.lh for f in frames]),
        rh=np.stack([f.rh for f in frames]),
    )


def record(signs: list[str], samples: int, camera: int) -> None:
    cap = cv2.VideoCapture(camera)
    with create_holistic() as holistic:
        for sign in signs:
            out_dir = SEQ_DIR / sign
            out_dir.mkdir(parents=True, exist_ok=True)
            start = len(list(out_dir.glob("*.npy")))
            for n in range(start, start + samples):
                # Hazırlık: kullanıcıya 2 sn ara
                t_end = time.time() + 2
                while time.time() < t_end:
                    ok, img = cap.read()
                    if not ok:
                        raise RuntimeError("Kamera okunamadı")
                    img = cv2.flip(img, 1)
                    put(img, f"'{sign}'  ornek {n + 1}/{start + samples}", 35, (0, 255, 255))
                    put(img, "HAZIRLAN...", 75, (0, 165, 255))
                    cv2.imshow("TID kayit", img)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        return

                frames, feats = [], []
                while len(frames) < SEQ_LEN:
                    ok, img = cap.read()
                    if not ok:
                        break
                    img = cv2.flip(img, 1)
                    res, frame = process(holistic, img)
                    frames.append(frame)
                    feats.append(to_features(frame))
                    draw(img, res)
                    put(img, f"'{sign}'  KAYIT {len(frames)}/{SEQ_LEN}", 35, (0, 0, 255))
                    cv2.imshow("TID kayit", img)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        return

                np.save(out_dir / f"{n}.npy", np.stack(feats))
                if n == 0 or not (SIGN_DIR / f"{sign}.npz").exists():
                    save_reference(sign, frames)
            print(f"✓ {sign}: {samples} örnek kaydedildi")
    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("signs", nargs="+", help="Kaydedilecek işaretler (kelime/gloss)")
    p.add_argument("--samples", type=int, default=SAMPLES_PER_SIGN)
    p.add_argument("--camera", type=int, default=0)
    args = p.parse_args()
    record([s.lower() for s in args.signs], args.samples, args.camera)


if __name__ == "__main__":
    main()
