#!/usr/bin/env python3
"""
Defines the core Trainer and model EMA classes for the enhancement model.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
import os
import time
import logging
from pathlib import Path
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import copy

from .losses import CombinedLoss

class ModelEMA:
    """
    Exponential Moving Average of model weights for improved stability and generalization.
    """
    def __init__(self, model, decay=0.9999, device=None):
        self.model = model
        self.decay = decay
        self.device = device or next(model.parameters()).device
        
        self.ema_model = copy.deepcopy(self.model).eval().to(self.device)
        for param in self.ema_model.parameters():
            param.requires_grad = False
        
    def update(self, model):
        with torch.no_grad():
            for ema_param, param in zip(self.ema_model.parameters(), model.parameters()):
                ema_param.data.mul_(self.decay).add_(param.data, alpha=1 - self.decay)

class OptimizedTrainer:
    """
    A feature-rich trainer for the image enhancement model, incorporating best
    practices such as mixed-precision training, EMA, learning rate scheduling,
    and robust checkpointing.
    """
    
    def __init__(self, model, args):
        self.args = args
        self.device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
        
        self.model = model.to(self.device)
        self.ema = ModelEMA(self.model, decay=args.ema_decay, device=self.device)
        
        self.optimizer = optim.AdamW(self.model.parameters(), lr=args.learning_rate, weight_decay=5e-4)
        self.scheduler = self._create_scheduler()
        
        self.criterion = CombinedLoss(weights=self._get_loss_weights(), device=self.device)
        
        self.use_amp = args.mixed_precision and self.device.type == 'cuda'
        self.scaler = GradScaler(enabled=self.use_amp)
        
        self.best_metrics = {'val_loss': float('inf'), 'epoch': 0}
        self.patience_counter = 0
        self.start_epoch = 1
        self.resume_batch_idx = -1
        
        self._setup_logging()

    def _get_loss_weights(self):
        return {
            "mse": self.args.w_mse, "l1": self.args.w_l1, "ssim": self.args.w_ssim,
            "tv": self.args.w_tv, "perceptual": self.args.w_perc
        }

    def _create_scheduler(self):
        if self.args.warmup_epochs > 0:
            warmup_scheduler = optim.lr_scheduler.LinearLR(
                self.optimizer, start_factor=1e-3, end_factor=1.0, total_iters=self.args.warmup_epochs
            )
            main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=max(1, self.args.epochs - self.args.warmup_epochs), eta_min=1e-6
            )
            return optim.lr_scheduler.SequentialLR(
                self.optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[self.args.warmup_epochs]
            )
        else:
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.args.epochs, eta_min=1e-6
            )

    def _setup_logging(self):
        self.save_dir = Path(self.args.save_dir)
        self.log_dir = Path(self.args.log_dir or self.save_dir / 'logs')
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.writer = SummaryWriter(log_dir=self.log_dir) if not self.args.disable_tensorboard else None
        
        log_file = self.log_dir / 'training.log'
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(message)s',
            handlers=[logging.FileHandler(log_file), logging.StreamHandler()]
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info("OptimizedTrainer initialized with args: %s", self.args)

    def _run_epoch(self, data_loader, is_training, epoch):
        self.model.train(is_training)
        total_loss = 0.0
        
        desc = f"Epoch {epoch} [Train]" if is_training else f"Epoch {epoch} [Val]"
        pbar = tqdm(data_loader, desc=desc)
        
        for batch_idx, (images, _) in enumerate(pbar):
            if is_training and self.resume_batch_idx >= 0 and batch_idx <= self.resume_batch_idx:
                continue

            images = images.to(self.device, non_blocking=True)
            
            with torch.set_grad_enabled(is_training):
                with autocast(enabled=self.use_amp):
                    enhanced_img = self.model(images)
                    loss, loss_dict = self.criterion(enhanced_img, images)

                if is_training:
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scaler.scale(loss).backward()
                    if self.args.gradient_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.gradient_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.ema.update(self.model)

            total_loss += loss.item()
            pbar.set_postfix(loss=f'{loss.item():.4f}', lr=f'{self.optimizer.param_groups[0]["lr"]:.2e}')
            
            if is_training and self.writer:
                global_step = (epoch - 1) * len(data_loader) + batch_idx
                self.writer.add_scalar('Train/BatchLoss', loss.item(), global_step)
                for key, value in loss_dict.items():
                    self.writer.add_scalar(f'Train/{key}', value, global_step)
        
        return total_loss / len(data_loader)

    def train(self, train_loader, val_loader):
        self.logger.info("Starting training for %d epochs.", self.args.epochs)
        
        for epoch in range(self.start_epoch, self.args.epochs + 1):
            train_loss = self._run_epoch(train_loader, is_training=True, epoch=epoch)
            val_loss = self._run_epoch(val_loader, is_training=False, epoch=epoch)
            
            self.scheduler.step()
            
            if self.writer:
                self.writer.add_scalar('Loss/Train', train_loss, epoch)
                self.writer.add_scalar('Loss/Validation', val_loss, epoch)
                self.writer.add_scalar('LearningRate', self.optimizer.param_groups[0]['lr'], epoch)

            self.logger.info(f"Epoch {epoch}/{self.args.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            
            if self._check_early_stopping(val_loss, epoch):
                break
                
            if self.args.save_every_epoch:
                self.save_checkpoint(epoch, f'checkpoint_epoch_{epoch}.pth')

        self.logger.info("Training finished. Best val loss: %.4f at epoch %d", self.best_metrics['val_loss'], self.best_metrics['epoch'])
        if self.writer:
            self.writer.close()

    def _check_early_stopping(self, val_loss, epoch):
        if val_loss < self.best_metrics['val_loss'] - self.args.min_delta:
            self.best_metrics['val_loss'] = val_loss
            self.best_metrics['epoch'] = epoch
            self.patience_counter = 0
            self.save_checkpoint(epoch, 'best_model.pth')
            self.logger.info(f"New best model saved with val_loss: {val_loss:.4f}")
        else:
            self.patience_counter += 1
            if self.patience_counter >= self.args.patience:
                self.logger.info("Early stopping triggered after %d epochs with no improvement.", self.patience_counter)
                return True
        return False

    def save_checkpoint(self, epoch, filename):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'ema_state_dict': self.ema.ema_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'best_metrics': self.best_metrics,
            'args': self.args
        }
        torch.save(checkpoint, self.save_dir / filename)

    def load_checkpoint(self, ckpt_path):
        try:
            checkpoint = torch.load(ckpt_path, map_location=self.device)
            self.model.load_state_dict(checkpoint.get('model_state_dict', {}), strict=False)
            self.ema.ema_model.load_state_dict(checkpoint.get('ema_state_dict', {}), strict=False)
            
            if self.args.resume_optim:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
                self.best_metrics = checkpoint.get('best_metrics', self.best_metrics)
                self.start_epoch = checkpoint.get('epoch', 0) + 1
                self.logger.info("Resuming training from epoch %d with optimizer state.", self.start_epoch)
            else:
                self.logger.info("Loaded model weights from checkpoint. Training from epoch 1.")

        except Exception as e:
            self.logger.error("Failed to load checkpoint: %s. Starting from scratch.", e)
