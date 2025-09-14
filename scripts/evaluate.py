#!/usr/bin/env python3
"""
Evaluation script for the underwater image enhancement model.

This script loads a pre-trained model and evaluates its performance on a given
dataset using standard image quality metrics like PSNR and SSIM (for paired data)
and no-reference metrics like UCIQE. It also generates visual comparisons.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import argparse
import os
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from skimage.color import rgb2lab
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from PIL import Image
import json
import sys
from collections import OrderedDict

# Add project root to sys.path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.datasets import UnderwaterDataset, create_dataloader
from src.models import ImprovedUnitModule

class EnhancementEvaluator:
    """Handles the evaluation process for the enhancement model."""
    
    def __init__(self, checkpoint_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Initializing evaluator on device: {self.device}")
        
        self.model = self._load_model(checkpoint_path)
        self.model.eval()
        
    def _load_model(self, checkpoint_path):
        """
        Loads a pre-trained model from a checkpoint file, handling various
        key naming conventions.
        """
        print(f"Loading model from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        state_dict = checkpoint
        if isinstance(checkpoint, dict):
            # Common keys for state_dict in checkpoints
            for key in ['ema_state_dict', 'model_state_dict', 'state_dict']:
                if key in checkpoint:
                    state_dict = checkpoint[key]
                    break
        
        # The model is simple, so we can wrap it for consistent loading
        model = nn.Sequential(ImprovedUnitModule()).to(self.device)
        
        # Try loading directly, then try remapping keys
        try:
            model.load_state_dict(state_dict, strict=True)
            print("Model loaded successfully (strict=True).")
        except RuntimeError:
            print("Strict loading failed. Attempting to remap keys...")
            remapped_state_dict = OrderedDict()
            for k, v in state_dict.items():
                # Remove common prefixes like 'module.' or 'enhancement_module.'
                new_k = k.replace('module.', '').replace('enhancement_module.', '')
                # Add '0.' prefix for nn.Sequential wrapper
                if not new_k.startswith('0.'):
                    new_k = f"0.{new_k}"
                remapped_state_dict[new_k] = v
            model.load_state_dict(remapped_state_dict, strict=False)
            print("Model loaded successfully after remapping keys (strict=False).")
            
        return model

    def _compute_uciqe(self, img_rgb: np.ndarray) -> float:
        """Calculates the UCIQE no-reference metric for a single RGB image [0,1]."""
        lab = rgb2lab(np.clip(img_rgb, 0, 1))
        chroma = np.sqrt(lab[:, :, 1]**2 + lab[:, :, 2]**2)
        l_contrast = np.max(lab[:, :, 0]) - np.min(lab[:, :, 0])
        saturation = np.mean(chroma)
        
        c1, c2, c3 = 0.4680, 0.2745, 0.2576
        return c1 * np.std(chroma) + c2 * l_contrast + c3 * saturation

    def evaluate(self, data_loader, output_dir, gt_dir=None):
        """Runs the full evaluation loop."""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        metrics = {'psnr': [], 'ssim': [], 'time_ms': [], 'uciqe_enhanced': [], 'uciqe_original': []}
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Evaluating"):
                images, _, paths = batch if len(batch) == 3 else (batch[0], batch[1], None)
                images = images.to(self.device)
                
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                
                enhanced_images = self.model(images)
                
                end_event.record()
                torch.cuda.synchronize()
                metrics['time_ms'].append(start_event.elapsed_time(end_event))
                
                # Process each image in the batch
                for i in range(images.shape[0]):
                    orig_np = images[i].cpu().permute(1, 2, 0).numpy()
                    enh_np = enhanced_images[i].cpu().permute(1, 2, 0).numpy()
                    
                    # No-reference metric
                    metrics['uciqe_original'].append(self._compute_uciqe(orig_np))
                    metrics['uciqe_enhanced'].append(self._compute_uciqe(enh_np))

                    # Paired (full-reference) metrics
                    if gt_dir and paths:
                        gt_path = next(Path(gt_dir).glob(f"{Path(paths[i]).stem}.*"), None)
                        if gt_path:
                            gt_img = Image.open(gt_path).convert('RGB').resize((orig_np.shape[1], orig_np.shape[0]))
                            gt_np = np.array(gt_img) / 255.0
                            metrics['psnr'].append(psnr(gt_np, enh_np, data_range=1.0))
                            metrics['ssim'].append(ssim(gt_np, enh_np, channel_axis=2, data_range=1.0, win_size=7))
        
        self._summarize_and_save(metrics, data_loader.batch_size, output_dir)
        
    def _summarize_and_save(self, metrics, batch_size, output_dir):
        """Calculates and prints average metrics, and saves them to a JSON file."""
        num_images = len(metrics['psnr']) or len(metrics['uciqe_enhanced'])
        avg_metrics = {
            'avg_psnr': np.mean(metrics['psnr']) if metrics['psnr'] else -1,
            'avg_ssim': np.mean(metrics['ssim']) if metrics['ssim'] else -1,
            'avg_time_ms': np.sum(metrics['time_ms']) / num_images if num_images > 0 else -1,
            'avg_uciqe_enh': np.mean(metrics['uciqe_enhanced']) if metrics['uciqe_enhanced'] else -1,
            'avg_uciqe_orig': np.mean(metrics['uciqe_original']) if metrics['uciqe_original'] else -1,
        }
        avg_metrics['avg_uciqe_delta'] = avg_metrics['avg_uciqe_enh'] - avg_metrics['avg_uciqe_orig']

        print("\n--- Evaluation Summary ---")
        if avg_metrics['avg_psnr'] > 0:
            print(f"  PSNR: {avg_metrics['avg_psnr']:.4f} dB")
            print(f"  SSIM: {avg_metrics['avg_ssim']:.4f}")
        print(f"  UCIQE (Original -> Enhanced): {avg_metrics['avg_uciqe_orig']:.4f} -> {avg_metrics['avg_uciqe_enh']:.4f} (Delta: {avg_metrics['avg_uciqe_delta']:.4f})")
        print(f"  Avg. Inference Time: {avg_metrics['avg_time_ms']:.2f} ms/image")
        print(f"--------------------------\n")
        
        json_path = output_dir / 'metrics.json'
        with open(json_path, 'w') as f:
            json.dump({k: round(v, 4) for k, v in avg_metrics.items()}, f, indent=2)
        print(f"Metrics saved to {json_path}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate an underwater image enhancement model.")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to the directory containing input images.')
    parser.add_argument('--gt_dir', type=str, default=None, help='Path to the directory with ground-truth images for paired evaluation.')
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path to the trained model checkpoint.')
    parser.add_argument('--output_dir', type=str, default='results/evaluation', help='Directory to save results.')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for evaluation.')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use ("cuda" or "cpu").')
    parser.add_argument('--max_samples', type=int, default=None, help='Limit the number of images to evaluate.')
    
    args = parser.parse_args()
    
    dataset = UnderwaterDataset(data_dir=args.data_dir, return_paths=True)
    if args.max_samples and len(dataset) > args.max_samples:
        dataset = Subset(dataset, range(args.max_samples))
        
    data_loader = create_dataloader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    evaluator = EnhancementEvaluator(args.checkpoint_path, args.device)
    evaluator.evaluate(data_loader, args.output_dir, gt_dir=args.gt_dir)

if __name__ == "__main__":
    main()
