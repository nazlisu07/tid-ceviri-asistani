"""Türkçe → İşaret: metni işaret kayıtlarına eşleyip iskelet animasyonu olarak oynatır.

TİD'de Türkçedeki çekim ekleri çoğunlukla işaretlenmez; bu yüzden her kelime
sözlükteki en uzun kök eşleşmesine indirgenir ("okula" → "okul"). Sözlükte
karşılığı olmayan kelimeler harf harf (parmak alfabesi) gösterilir.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from .config import SIGN_DIR

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
POSE_CONNECTIONS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]

TR_LOWER = str.maketrans("IİÇĞÖŞÜ", "ıiçğöşü")


def tr_lower(text: str) -> str:
    return text.translate(TR_LOWER).lower()


@dataclass
class SignClip:
    gloss: str
    pose: np.ndarray
    face: np.ndarray
    lh: np.ndarray
    rh: np.ndarray
    fingerspelled: bool = False

    def __len__(self) -> int:
        return len(self.pose)


def available_signs() -> dict[str, "SignClip"]:
    signs = {}
    for f in sorted(SIGN_DIR.glob("*.npz")):
        d = np.load(f)
        signs[f.stem] = SignClip(f.stem, d["pose"], d["face"], d["lh"], d["rh"])
    return signs


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zçğıöşü]+", tr_lower(text))


def match_root(word: str, vocab: set[str], min_root: int = 2) -> str | None:
    """Kelimeyi sözlükteki en uzun kök ile eşler (Türkçe eklemeli yapı için basit sezgisel)."""
    for end in range(len(word), min_root - 1, -1):
        if word[:end] in vocab:
            return word[:end]
    return None


def text_to_glosses(text: str, vocab: set[str]) -> list[tuple[str, bool]]:
    """Metni (gloss, harfle_mi) listesine çevirir."""
    out: list[tuple[str, bool]] = []
    for word in tokenize(text):
        root = match_root(word, vocab)
        if root:
            out.append((root, False))
        else:
            out.extend((f"harf_{ch}", True) for ch in word)
    return out


def glosses_to_sentence(glosses: list[str]) -> str:
    """İşaret dizisini okunabilir Türkçe metne çevirir (gloss'ları birleştirir)."""
    words = [g.removeprefix("harf_") for g in glosses]
    text = " ".join(words)
    return text[:1].upper() + text[1:] if text else ""


# --- Görselleştirme ---------------------------------------------------------

def _pt(p, w, h):
    return int(p[0] * w), int(p[1] * h)


def render_frame(clip: SignClip, i: int, size=(640, 480), caption: str = "") -> np.ndarray:
    w, h = size
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    pose, face, lh, rh = clip.pose[i], clip.face[i], clip.lh[i], clip.rh[i]
    if pose.any():
        for a, b in POSE_CONNECTIONS:
            cv2.line(img, _pt(pose[a], w, h), _pt(pose[b], w, h), (120, 120, 120), 4, cv2.LINE_AA)
    if face.any():
        for p in face:
            cv2.circle(img, _pt(p, w, h), 2, (80, 80, 200), -1, cv2.LINE_AA)
    for hand, color in ((lh, (60, 160, 60)), (rh, (200, 120, 40))):
        if hand.any():
            for a, b in HAND_CONNECTIONS:
                cv2.line(img, _pt(hand[a], w, h), _pt(hand[b], w, h), color, 3, cv2.LINE_AA)
            for p in hand:
                cv2.circle(img, _pt(p, w, h), 4, color, -1, cv2.LINE_AA)
    cv2.putText(img, caption, (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
    return img


def letter_card(letter: str, size=(640, 480)) -> np.ndarray:
    w, h = size
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    cv2.putText(img, letter.upper(), (w // 2 - 40, h // 2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 4, (60, 60, 60), 6)
    cv2.putText(img, "(parmak alfabesi kaydi yok)", (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1)
    return img


def play(text: str, fps: int = 30) -> None:
    signs = available_signs()
    if not signs:
        raise SystemExit("İşaret kaydı yok. Önce: python -m src.collect <kelime> ...")
    glosses = text_to_glosses(text, set(signs))
    print("İşaret dizisi:", " · ".join(g for g, _ in glosses))
    delay = int(1000 / fps)
    for gloss, spelled in glosses:
        clip = signs.get(gloss)
        caption = gloss.removeprefix("harf_").upper() if spelled else gloss
        if clip is None:
            cv2.imshow("Turkce -> TID", letter_card(caption))
            if cv2.waitKey(600) & 0xFF == ord("q"):
                break
            continue
        for i in range(len(clip)):
            cv2.imshow("Turkce -> TID", render_frame(clip, i, caption=caption))
            if cv2.waitKey(delay) & 0xFF == ord("q"):
                cv2.destroyAllWindows()
                return
        cv2.waitKey(250)  # işaretler arası kısa duraklama
    cv2.waitKey(800)
    cv2.destroyAllWindows()
