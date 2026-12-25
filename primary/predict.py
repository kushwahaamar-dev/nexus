#!/usr/bin/env python3
"""
OpusBCI Inference Pipeline

Generates predictions for the Rice Datathon 2026 Neurotech Challenge.

Outputs:
- Primary challenge: y_pred_A.npy files (N x 1)
- Advanced challenge: y_pred_challenge_A.npy files (N x 2)

Usage:
    python predict.py --task primary --checkpoint_dir ./checkpoints/TIMESTAMP
    python predict.py --task challenge --checkpoint_dir ./checkpoints/TIMESTAMP
"""

import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from utils.data_loader import EEGDataLoader, LabelEncoder
from utils.preprocessing import EEGPreprocessor

from models.eegnet import EEGNet, EEGNetAttention
from models.ctnet import CTNet, TCFormer
from models.deepconv import ShallowConvNet, DeepConvNet, EEGResNet


def load_models(
    checkpoint_dir: Path,
    n_channels: int = 64,
    n_timepoints: int = 656,
    n_classes: int = 4,
    device: str = 'cuda'
) -> List[Tuple[str, torch.nn.Module]]:
    """
    Load trained models from checkpoint directory.
    """
    models = []
    
    model_configs = [
        ('CTNet', CTNet),
        ('TCFormer', TCFormer),
        ('EEGNet-Attention', EEGNetAttention),
        ('EEGNet', EEGNet),
        ('ShallowConvNet', ShallowConvNet),
        ('DeepConvNet', DeepConvNet),
        ('EEGResNet', EEGResNet),
    ]
    
    for name, model_class in model_configs:
        # Try different naming patterns
        patterns = [
            f'{name}_final.pt',
            f'{name}-Final/best_model.pt',
            f'{name}/best_model.pt',
        ]
        
        for pattern in patterns:
            checkpoint_path = checkpoint_dir / pattern
            if checkpoint_path.exists():
                try:
                    model = model_class(
                        n_channels=n_channels,
                        n_timepoints=n_timepoints,
                        n_classes=n_classes
                    )
                    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
                    model.to(device)
                    model.eval()
                    models.append((name, model))
                    print(f"Loaded {name} from {checkpoint_path}")
                    break
                except Exception as e:
                    print(f"Failed to load {name}: {e}")
    
    return models


def ensemble_predict(
    models: List[Tuple[str, torch.nn.Module]],
    X: np.ndarray,
    device: str = 'cuda',
    batch_size: int = 32
) -> np.ndarray:
    """
    Generate ensemble predictions from multiple models.
    
    Uses soft voting (probability averaging).
    """
    all_probs = []
    
    for name, model in models:
        model.eval()
        probs_list = []
        
        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                batch = X[i:i + batch_size]
                batch_tensor = torch.FloatTensor(batch).to(device)
                
                logits = model(batch_tensor)
                probs = F.softmax(logits, dim=1)
                probs_list.append(probs.cpu().numpy())
        
        probs = np.concatenate(probs_list, axis=0)
        all_probs.append(probs)
    
    avg_probs = np.mean(all_probs, axis=0)
    predictions = np.argmax(avg_probs, axis=1)
    
    return predictions, avg_probs


def main():
    parser = argparse.ArgumentParser(description='OpusBCI Inference Pipeline')
    parser.add_argument('--task', type=str, default='primary', choices=['primary', 'challenge'],
                        help='Task type: primary or challenge')
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                        help='Directory containing trained model checkpoints')
    parser.add_argument('--output_dir', type=str, default='./predictions',
                        help='Directory to save predictions')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: cuda, mps, or cpu')
    parser.add_argument('--train_epochs', type=int, default=50,
                        help='Epochs for quick training if no checkpoints')
    args = parser.parse_args()
    
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    project_root = Path(__file__).parent
    data_root = project_root.parent / '[Public] Dataset + Challenge Statement' / 'Dataset'
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nLoading data for {args.task} task...")
    loader = EEGDataLoader(data_root, task=args.task)
    label_encoder = LabelEncoder(args.task)
    
    train_participants = loader.load_training_data()
    
    X_train_list = []
    y_train_list = []
    for pid, data in sorted(train_participants.items()):
        X_train_list.append(data.X)
        y_train_list.append(data.y)
    
    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    
    y_train_encoded = label_encoder.encode(y_train)
    if y_train_encoded.ndim > 1:
        y_train_encoded = y_train_encoded[:, 0]  # Use limb type only for training
    
    eval_participants = loader.load_evaluation_data()
    print(f"Loaded {len(eval_participants)} evaluation participants")
    
    sample_data = next(iter(eval_participants.values()))
    n_channels = sample_data.X.shape[1]
    n_timepoints = sample_data.X.shape[2]
    n_classes = 4  # limb types
    
    models = []
    if args.checkpoint_dir:
        checkpoint_dir = Path(args.checkpoint_dir)
        if checkpoint_dir.exists():
            models = load_models(checkpoint_dir, n_channels, n_timepoints, n_classes, device)
    
    if not models:
        print("\nNo trained models found. Training new models...")
        
        preprocessor = EEGPreprocessor()
        X_train_proc = preprocessor.process(X_train)
        
        from utils.augmentation import EEGAugmentor
        from utils.data_loader import EEGDataset
        
        augmentor = EEGAugmentor()
        train_dataset = EEGDataset(X_train_proc, y_train_encoded, augmentor=augmentor)
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=32, shuffle=True, num_workers=0
        )
        
        criterion = torch.nn.CrossEntropyLoss()
        for name, model_class in [
            ('CTNet', CTNet),
            ('EEGNet-Attention', EEGNetAttention),
            ('TCFormer', TCFormer),
        ]:
            print(f"\nTraining {name}...")
            model = model_class(n_channels, n_timepoints, n_classes).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            
            for epoch in range(args.train_epochs):
                model.train()
                total_loss = 0
                for batch_x, batch_y in train_loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    optimizer.zero_grad()
                    out = model(batch_x)
                    loss = criterion(out, batch_y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    total_loss += loss.item()
                
                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{args.train_epochs}, Loss: {total_loss/len(train_loader):.4f}")
            
            model.eval()
            models.append((name, model))
    
    print(f"\nUsing {len(models)} models for ensemble prediction")
    
    preprocessor = EEGPreprocessor()
    
    print(f"\nGenerating predictions...")
    
    for pid, participant_data in tqdm(sorted(eval_participants.items())):
        X_eval = preprocessor.process(participant_data.X)
        
        pred_indices, probs = ensemble_predict(models, X_eval, device)
        
        pred_labels = label_encoder.decode(pred_indices)
        
        if args.task == 'primary':
            output_file = output_dir / f'y_pred_{pid}.npy'
            np.save(output_file, pred_labels)
        else:
            # For challenge, we need to predict both limb and execution type
            # For now, predict limb type only (real vs imagined would need separate model)
            output_file = output_dir / f'y_pred_challenge_{pid}.npy'
            
            # Create dummy predictions for execution type (all 'real')
            # In practice, you'd train a separate model for this
            exec_labels = np.array(['real'] * len(pred_labels))
            combined_labels = np.column_stack([pred_labels, exec_labels])
            np.save(output_file, combined_labels)
        
        print(f"Saved predictions for participant {pid}: {len(pred_labels)} epochs")
    
    print(f"\nPredictions saved to {output_dir}")
    print(f"Files generated: {len(list(output_dir.glob('*.npy')))}")
    
    print("\nGenerated files:")
    for f in sorted(output_dir.glob('*.npy')):
        arr = np.load(f, allow_pickle=True)
        print(f"  {f.name}: shape {arr.shape}")


if __name__ == '__main__':
    main()
