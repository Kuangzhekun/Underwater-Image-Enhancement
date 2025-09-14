#!/usr/bin/env python3
"""
Main training script for the underwater image enhancement model.

This script handles argument parsing, data loading, model initialization,
and invoking the trainer to run the training process.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
import argparse
import os
import sys
from pathlib import Path
import random
import numpy as np
import math

# Add the project root to the Python path to enable imports from `src`
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.datasets import UnderwaterDataset, create_dataloader
from src.models import ImprovedUnitModule
from src.trainer import OptimizedTrainer

def set_seed(seed: int):
    """Sets the random seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main(args):
    """Initializes and runs the training pipeline."""
    set_seed(args.seed)

    if args.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True

    # --- Datasets and DataLoaders ---
    full_dataset = UnderwaterDataset(data_dir=args.data_dir)
    train_size = int(0.85 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )
    
    train_loader = create_dataloader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = create_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    print(f"Dataset loaded: {len(train_dataset)} training images, {len(val_dataset)} validation images.")

    # --- Model ---
    model = ImprovedUnitModule()

    # --- Trainer ---
    trainer = OptimizedTrainer(model, args)
    
    if args.resume_path:
        trainer.load_checkpoint(args.resume_path)

    # --- Start Training ---
    trainer.train(train_loader, val_loader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an underwater image enhancement model.")
    
    # Path Arguments
    parser.add_argument('--data_dir', type=str, required=True, help='Path to the root dataset directory.')
    parser.add_argument('--save_dir', type=str, default='checkpoints/run', help='Directory to save checkpoints.')
    parser.add_argument('--log_dir', type=str, default=None, help='Directory for TensorBoard logs (defaults to save_dir/logs).')
    parser.add_argument('--resume_path', type=str, default=None, help='Path to a checkpoint to resume training from.')

    # Training Hyperparameters
    parser.add_argument('--epochs', type=int, default=100, help='Total number of training epochs.')
    parser.add_argument('--batch_size', type=int, default=16, help='Training batch size.')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Initial learning rate for the AdamW optimizer.')
    parser.add_argument('--warmup_epochs', type=int, default=2, help='Number of warmup epochs for the LR scheduler.')
    parser.add_argument('--ema_decay', type=float, default=0.9999, help='Decay rate for Model EMA.')

    # Loss Function Weights
    parser.add_argument('--w_mse', type=float, default=1.0, help='Weight for Mean Squared Error (MSE) loss.')
    parser.add_argument('--w_l1', type=float, default=0.1, help='Weight for L1 (Mean Absolute Error) loss.')
    parser.add_argument('--w_ssim', type=float, default=0.0, help='Weight for Structural Similarity (SSIM) loss.')
    parser.add_argument('--w_tv', type=float, default=0.0, help='Weight for Total Variation (TV) regularization loss.')
    parser.add_argument('--w_perc', type=float, default=0.05, help='Weight for perceptual (gradient) loss.')

    # Performance and Hardware
    parser.add_argument('--device', type=str, default='cuda', help='Computation device ("cuda" or "cpu").')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers for the DataLoader.')
    parser.add_argument('--mixed_precision', action='store_true', default=True, help='Enable automatic mixed-precision (AMP) training.')

    # Reproducibility and Strategy
    parser.add_argument('--gradient_clip', type=float, default=1.0, help='Gradient clipping value (0 to disable).')
    parser.add_argument('--patience', type=int, default=15, help='Patience (epochs) for early stopping.')
    parser.add_argument('--min_delta', type=float, default=1e-4, help='Minimum improvement for early stopping.')
    parser.add_argument('--resume_optim', action='store_true', help='Resume optimizer state from checkpoint.')
    parser.add_argument('--deterministic', action='store_true', help='Enable deterministic mode for reproducibility.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')

    # Logging and Saving
    parser.add_argument('--save_every_epoch', action='store_true', help='Save a checkpoint after every epoch.')
    parser.add_argument('--disable_tensorboard', action='store_true', help='Disable TensorBoard logging.')
    
    args = parser.parse_args()
    main(args)
