#!/usr/bin/env python3
"""
Generate predictions for the advanced challenge (limb + execution type).
"""

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "primary"))

from utils.data_loader import EEGDataLoader, LabelEncoder
from utils.preprocessing import EEGPreprocessor
from train_challenge import MultiTaskEEGNet
from common import get_data_root, ensure_exists


def main() -> None:
    data_root = get_data_root()
    ensure_exists(data_root, "Dataset root")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")

    ckpt_path = Path(__file__).resolve().parent / "checkpoints" / "adv_multitask_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {ckpt_path}. Run train_advanced.py first."
        )

    loader = EEGDataLoader(data_root, task="challenge", load_baseline=False)
    label_encoder = LabelEncoder(task="challenge")

    # Preprocessor
    pre = EEGPreprocessor(lowcut=4.0, highcut=40.0, normalize_method="zscore")

    # Load model
    model = MultiTaskEEGNet().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    # Evaluation files
    eval_dir = data_root / "Challenge_Dataset" / "Evaluation_Challenge"
    ensure_exists(eval_dir, "Evaluation_Challenge directory")

    pred_dir = Path(__file__).resolve().parent / "predictions_challenge"
    pred_dir.mkdir(exist_ok=True)

    print("Generating predictions...")
    total = 0
    for x_file in sorted(eval_dir.glob("X_eval_challenge_*.npy")):
        pid = x_file.stem.split("_")[-1]
        X_eval = np.load(x_file).astype(np.float32)
        X_eval = pre.process(X_eval, apply_notch=False, apply_baseline_correction=False)

        X_t = torch.tensor(X_eval, dtype=torch.float32).unsqueeze(1).to(device)
        with torch.no_grad():
            limb_logits, exec_logits = model(X_t)
            limb_pred = limb_logits.argmax(1).cpu().numpy()
            exec_pred = exec_logits.argmax(1).cpu().numpy()

        labels = label_encoder.decode(np.stack([limb_pred, exec_pred], axis=1))
        np.save(pred_dir / f"y_pred_challenge_{pid}.npy", labels)
        total += len(labels)
        print(f"  Subject {pid}: {len(labels)}")

    zip_path = pred_dir / "submission_challenge.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in sorted(pred_dir.glob("y_pred_challenge_*.npy")):
            zf.write(f, f.name)

    print(f"Saved {total} predictions")
    print(f"Submission zip: {zip_path}")


if __name__ == "__main__":
    main()

