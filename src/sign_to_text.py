"""İşaret → Türkçe: web kamerasından gerçek zamanlı işaret tanıma.

Kayan pencere (son SEQ_LEN kare) üzerinde model çalışır; tahminler birkaç kare
boyunca tutarlı ve güven eşiğinin üstündeyse cümleye eklenir.

Kısayollar:  q çıkış · c cümleyi temizle · backspace son kelimeyi sil
"""

from __future__ import annotations

from collections import Counter, deque

import cv2
import numpy as np
import torch

from .config import MODEL_PATH, SEQ_LEN
from .landmarks import create_holistic, draw, process, to_features
from .model import load
from .text_to_sign import glosses_to_sentence


class Recognizer:
    def __init__(self, threshold: float = 0.8, stable_frames: int = 8, cooldown: int = 15):
        self.model, self.labels = load(MODEL_PATH)
        self.window: deque[np.ndarray] = deque(maxlen=SEQ_LEN)
        self.recent: deque[str] = deque(maxlen=stable_frames)
        self.threshold = threshold
        self.cooldown = cooldown
        self._wait = 0
        self.sentence: list[str] = []

    @torch.no_grad()
    def step(self, feats: np.ndarray, hands_visible: bool) -> tuple[str | None, float]:
        self.window.append(feats)
        if self._wait:
            self._wait -= 1
        if len(self.window) < SEQ_LEN or not hands_visible:
            self.recent.clear()
            return None, 0.0
        x = torch.from_numpy(np.stack(self.window)).unsqueeze(0)
        probs = torch.softmax(self.model(x), dim=-1)[0]
        conf, idx = probs.max(0)
        label = self.labels[int(idx)]
        if conf >= self.threshold:
            self.recent.append(label)
        top, count = Counter(self.recent).most_common(1)[0] if self.recent else (None, 0)
        if top and count == self.recent.maxlen and not self._wait:
            if not self.sentence or self.sentence[-1] != top:
                self.sentence.append(top)
            self.recent.clear()
            self._wait = self.cooldown
        return label, float(conf)


def run(camera: int = 0, threshold: float = 0.8) -> None:
    if not MODEL_PATH.exists():
        raise SystemExit("Model bulunamadı. Önce: python -m src.collect ... && python -m src.train")
    rec = Recognizer(threshold=threshold)
    cap = cv2.VideoCapture(camera)
    with create_holistic() as holistic:
        while cap.isOpened():
            ok, img = cap.read()
            if not ok:
                break
            img = cv2.flip(img, 1)
            res, frame = process(holistic, img)
            label, conf = rec.step(to_features(frame), frame.has_hands)
            draw(img, res)

            h, w = img.shape[:2]
            cv2.rectangle(img, (0, 0), (w, 45), (40, 40, 40), -1)
            if label:
                cv2.putText(img, f"{label} ({conf:.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (0, 255, 0) if conf >= threshold else (0, 200, 255), 2, cv2.LINE_AA)
            cv2.rectangle(img, (0, h - 50), (w, h), (40, 40, 40), -1)
            cv2.putText(img, glosses_to_sentence(rec.sentence), (10, h - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("TID -> Turkce", img)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                rec.sentence.clear()
            if key == 8 and rec.sentence:
                rec.sentence.pop()
    cap.release()
    cv2.destroyAllWindows()
    if rec.sentence:
        print("Çeviri:", glosses_to_sentence(rec.sentence))
