#!/usr/bin/env python3
"""
Defines the loss functions used for training the enhancement model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import math

class CombinedLoss(nn.Module):
    """
    A combined loss function that includes pixel-wise (L1, MSE), structural (SSIM),
    regularization (Total Variation), and perceptual (gradient) losses.
    """
    def __init__(self, weights: Optional[Dict[str, float]] = None, device: str = 'cpu'):
        super().__init__()
        self.weights = weights or {
            "mse": 1.0, "l1": 0.1, "ssim": 0.0, 
            "tv": 0.0, "perceptual": 0.05
        }
        self.device = device
        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
        
        # Pre-calculate gaussian window for SSIM, moved to device during init
        self.ssim_window = self._create_gaussian_window(11, 1.5, 3).to(self.device)

    def _create_gaussian_window(self, window_size: int, sigma: float, channels: int) -> torch.Tensor:
        """Creates a 2D Gaussian window for SSIM calculation."""
        gauss_1d = torch.tensor([math.exp(-(x - window_size//2)**2 / (2*sigma**2)) for x in range(window_size)])
        gauss_1d = gauss_1d / gauss_1d.sum()
        
        window_1d = gauss_1d.unsqueeze(1)
        window_2d = window_1d.mm(window_1d.t()).float().unsqueeze(0).unsqueeze(0)
        
        return window_2d.expand(channels, 1, window_size, window_size).contiguous()

    def _ssim(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        """Calculates the differentiable SSIM between two images."""
        _, channels, _, _ = img1.size()
        window = self.ssim_window
        
        mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channels)
        mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channels)
        
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size//2, groups=channels) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size//2, groups=channels) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=window_size//2, groups=channels) - mu1_mu2
        
        c1 = (0.01)**2
        c2 = (0.03)**2
        
        ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
        return ssim_map.mean()

    def _tv_loss(self, image: torch.Tensor) -> torch.Tensor:
        """Calculates the Total Variation loss to encourage spatial smoothness."""
        x_diff = image[:, :, 1:, :] - image[:, :, :-1, :]
        y_diff = image[:, :, :, 1:] - image[:, :, :, :-1]
        return torch.mean(torch.abs(x_diff)) + torch.mean(torch.abs(y_diff))

    def _perceptual_loss(self, enhanced_img: torch.Tensor, original_img: torch.Tensor) -> torch.Tensor:
        """A simplified perceptual loss based on image gradients."""
        enhanced_grad_h = torch.abs(enhanced_img[:, :, 1:, :] - enhanced_img[:, :, :-1, :])
        enhanced_grad_v = torch.abs(enhanced_img[:, :, :, 1:] - enhanced_img[:, :, :, :-1])
        original_grad_h = torch.abs(original_img[:, :, 1:, :] - original_img[:, :, :-1, :])
        original_grad_v = torch.abs(original_img[:, :, :, 1:] - original_img[:, :, :, :-1])
        return self.mse_loss(enhanced_grad_h, original_grad_h) + self.mse_loss(enhanced_grad_v, original_grad_v)

    def forward(self, enhanced_img: torch.Tensor, original_img: torch.Tensor) -> (torch.Tensor, Dict[str, float]):
        loss_dict = {}
        total_loss = torch.tensor(0.0, device=self.device)

        if self.weights.get("mse", 0) > 0:
            loss = self.mse_loss(enhanced_img, original_img)
            total_loss += self.weights["mse"] * loss
            loss_dict["mse_loss"] = loss.item()

        if self.weights.get("l1", 0) > 0:
            loss = self.l1_loss(enhanced_img, original_img)
            total_loss += self.weights["l1"] * loss
            loss_dict["l1_loss"] = loss.item()
            
        if self.weights.get("ssim", 0) > 0:
            # SSIM loss is 1 - SSIM
            loss = 1.0 - self._ssim(enhanced_img, original_img)
            total_loss += self.weights["ssim"] * loss
            loss_dict["ssim_loss"] = loss.item()

        if self.weights.get("tv", 0) > 0:
            loss = self._tv_loss(enhanced_img)
            total_loss += self.weights["tv"] * loss
            loss_dict["tv_loss"] = loss.item()

        if self.weights.get("perceptual", 0) > 0:
            loss = self._perceptual_loss(enhanced_img, original_img)
            total_loss += self.weights["perceptual"] * loss
            loss_dict["perceptual_loss"] = loss.item()

        return total_loss, loss_dict
