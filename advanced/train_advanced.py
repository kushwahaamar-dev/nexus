#!/usr/bin/env python3
"""
Advanced challenge training (limb + execution type).

Trains a multi-task EEGNet with two heads:
- limb type (4 classes)
- execution type (real vs imagined)
"""

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "primary"))

from utils.data_loader import EEGDataLoader
from utils.preprocessing import EEGPreprocessor
from train_challenge import MultiTaskEEGNet
from common import get_data_root, ensure_exists


def main() -> None:
    data_root = get_data_root()
    ensure_exists(data_root, "Dataset root")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")

    print("Loading challenge dataset...")
    loader = EEGDataLoader(data_root, task="challenge", load_baseline=False)
    X, y, _ = loader.get_combined_training_data(encode_labels=True)

    print(f"X: {X.shape}, y: {y.shape}")

    # Preprocess
    pre = EEGPreprocessor(lowcut=4.0, highcut=40.0, normalize_method="zscore")
    X = pre.process(X, apply_notch=False, apply_baseline_correction=False)

    # Split (stratify by combined class)
    strat = (y[:, 0] * 10 + y[:, 1]).astype(int)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=strat
    )

    # Torch tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)
    y_limb_train = torch.tensor(y_train[:, 0], dtype=torch.long)
    y_exec_train = torch.tensor(y_train[:, 1], dtype=torch.long)
    y_limb_val = torch.tensor(y_val[:, 0], dtype=torch.long)
    y_exec_val = torch.tensor(y_val[:, 1], dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_limb_train, y_exec_train),
        batch_size=64,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(X_val_t, y_limb_val, y_exec_val),
        batch_size=64,
    )

    model = MultiTaskEEGNet().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_score = 0.0
    ckpt_dir = Path(__file__).resolve().parent / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / "adv_multitask_best.pt"

    print("Training...")
    for epoch in range(1, 51):
        model.train()
        for xb, y_limb, y_exec in train_loader:
            xb = xb.to(device)
            y_limb = y_limb.to(device)
            y_exec = y_exec.to(device)

            optimizer.zero_grad()
            limb_logits, exec_logits = model(xb)
            loss = criterion(limb_logits, y_limb) + 0.5 * criterion(exec_logits, y_exec)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Validation
        model.eval()
        limb_preds, limb_true = [], []
        exec_preds, exec_true = [], []
        with torch.no_grad():
            for xb, y_limb, y_exec in val_loader:
                xb = xb.to(device)
                limb_logits, exec_logits = model(xb)
                limb_preds.extend(limb_logits.argmax(1).cpu().numpy())
                exec_preds.extend(exec_logits.argmax(1).cpu().numpy())
                limb_true.extend(y_limb.numpy())
                exec_true.extend(y_exec.numpy())

        limb_acc = accuracy_score(limb_true, limb_preds)
        exec_acc = accuracy_score(exec_true, exec_preds)
        score = 0.7 * limb_acc + 0.3 * exec_acc

        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), ckpt_path)

        if epoch % 5 == 0:
            print(
                f"Epoch {epoch:02d} | limb_acc={limb_acc:.3f} "
                f"| exec_acc={exec_acc:.3f} | score={score:.3f}"
            )

    print(f"Best score: {best_score:.3f}")
    print(f"Saved: {ckpt_path}")


if __name__ == "__main__":
    main()

