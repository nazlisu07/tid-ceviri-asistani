"""Kaydedilen dizilerle işaret tanıma modelini eğitir.

    python -m src.train --epochs 80
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import FEATURE_DIM, MODEL_PATH, SEQ_DIR, SEQ_LEN
from .model import SignClassifier, load, save


def load_data():
    labels = sorted(d.name for d in SEQ_DIR.iterdir() if d.is_dir() and any(d.glob("*.npy")))
    if len(labels) < 2:
        raise SystemExit("En az 2 işaret kaydı gerekli. Önce: python -m src.collect <işaret1> <işaret2> ...")
    X, y = [], []
    for i, lab in enumerate(labels):
        for f in sorted((SEQ_DIR / lab).glob("*.npy")):
            seq = np.load(f)
            if seq.shape == (SEQ_LEN, FEATURE_DIM):
                X.append(seq)
                y.append(i)
    return np.stack(X).astype(np.float32), np.array(y), labels


def augment(x: torch.Tensor) -> torch.Tensor:
    """Basit veri artırma: gürültü, ölçek ve zaman kaydırma."""
    x = x + torch.randn_like(x) * 0.01
    x = x * (1 + (torch.rand(x.size(0), 1, 1) - 0.5) * 0.2)
    shift = int(torch.randint(-3, 4, (1,)))
    return torch.roll(x, shifts=shift, dims=1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()

    torch.manual_seed(42)
    X, y, labels = load_data()
    print(f"{len(labels)} işaret, {len(X)} örnek: {labels}")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = SignClassifier(FEATURE_DIM, len(labels)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=args.batch_size, shuffle=True)
    X_te_t = torch.from_numpy(X_te).to(device)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = augment(xb).to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb)
        sched.step()

        model.eval()
        with torch.no_grad():
            pred = model(X_te_t).argmax(1).cpu().numpy()
        acc = float((pred == y_te).mean())
        if acc >= best:
            best = acc
            save(model.cpu(), labels, MODEL_PATH)
            model.to(device)
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  loss {total / len(X_tr):.4f}  test acc {acc:.3f}")

    print(f"\nEn iyi test doğruluğu: {best:.3f}  →  {MODEL_PATH}")
    model, _ = load(MODEL_PATH, device)
    with torch.no_grad():
        pred = model(X_te_t).argmax(1).cpu().numpy()
    print(classification_report(y_te, pred, labels=range(len(labels)), target_names=labels, zero_division=0))


if __name__ == "__main__":
    main()
