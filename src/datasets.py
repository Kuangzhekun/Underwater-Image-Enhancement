#!/usr/bin/env python3
"""
Defines the Dataset and DataLoader for underwater imagery.
This module is designed to handle various underwater datasets and formats.
"""

import os
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import numpy as np

class UnderwaterDataset(Dataset):
    """
    A generic dataset loader for underwater images. It automatically detects
    and loads YOLO-formatted labels if they are present.
    """
    
    def __init__(self, data_dir, transform=None, target_size=(640, 640), subset=None, return_paths=False):
        self.data_dir = Path(data_dir)
        self.target_size = target_size
        self.transform = transform
        self.subset = subset
        self.return_paths = return_paths
        
        self.image_dir = self._find_image_dir()
        self.image_files = sorted(list(self.image_dir.glob("*.jpg")) + list(self.image_dir.glob("*.png")))
        
        if not self.image_files:
            raise FileNotFoundError(f"No image files found in the specified directory: {self.data_dir}")

        self.label_dir = self.image_dir.parent / "labels"
        self.has_labels = self.label_dir.exists()

        if self.transform is None:
            self.transform = self._get_default_transform()

    def _get_default_transform(self):
        """Returns a default transformation pipeline."""
        if self.target_size is None:
            return transforms.Compose([transforms.ToTensor()])
        else:
            return transforms.Compose([
                transforms.Resize(self.target_size),
                transforms.ToTensor(),
            ])

    def _find_image_dir(self):
        """
        Automatically finds the directory containing images, prioritizing the specified subset.
        """
        search_paths = []
        if self.subset:
            s = self.subset.lower()
            if s == 'train': search_paths = ['train/images']
            elif s in ('valid', 'val'): search_paths = ['valid/images', 'val/images']
            elif s == 'test': search_paths = ['test/images']
            elif s == 'images': search_paths = ['images']
            elif s == 'raw': search_paths = ['raw-890']  # Specific to UIEB

        # Fallback search order if subset is not specified or not found
        search_paths.extend(['images', 'valid/images', 'val/images', 'train/images', 'test/images', 'raw-890'])
        
        for subdir in search_paths:
            path = self.data_dir / subdir
            if path.exists() and any(path.iterdir()):
                return path
        
        # If no standard subdirectory is found, assume the data_dir itself contains the images
        return self.data_dir

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        labels = torch.empty(0, 5) # Default to empty tensor
        if self.has_labels:
            label_path = self.label_dir / (img_path.stem + ".txt")
            if label_path.exists():
                labels = self._load_yolo_labels(label_path)

        if self.return_paths:
            return image, labels, str(img_path)
        else:
            return image, labels

    def _load_yolo_labels(self, label_path):
        """Loads a YOLO-formatted label file."""
        try:
            with open(label_path, 'r') as f:
                lines = [x.split() for x in f.read().strip().splitlines()]
            
            if not lines:
                return torch.empty(0, 5)

            # YOLO format: [class_id, x_center, y_center, width, height]
            labels = np.array(lines, dtype=np.float32)
            return torch.from_numpy(labels)
        except Exception as e:
            print(f"Warning: Could not load label file {label_path}: {e}")
            return torch.empty(0, 5)

def collate_fn(batch):
    """
    Custom collate function to handle batches of images and labels.
    It prepares labels for models that expect a batch index as the first column.
    """
    num_items = len(batch[0])
    if num_items == 3:
        images, labels, paths = zip(*batch)
    else:
        images, labels = zip(*batch)
        paths = None

    images = torch.stack(images, 0)
    
    labels_with_batch_idx = []
    for i, label in enumerate(labels):
        if label.shape[0] > 0:
            batch_idx = torch.full((label.shape[0], 1), i, dtype=torch.float32)
            # Prepend batch index: [class, x, y, w, h] -> [batch_idx, class, x, y, w, h]
            label_with_idx = torch.cat((batch_idx, label), 1)
            labels_with_batch_idx.append(label_with_idx)
    
    if labels_with_batch_idx:
        labels_out = torch.cat(labels_with_batch_idx, 0)
    else:
        labels_out = torch.empty(0, 6)
        
    if paths is not None:
        return images, labels_out, list(paths)
    return images, labels_out

def create_dataloader(dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True):
    """
    Creates a DataLoader with sensible defaults for image processing tasks.
    """
    if os.name == 'nt' and num_workers > 0:
        print("Note: Multi-process DataLoader is enabled on Windows. Set num_workers=0 if issues arise.")

    persistent_workers = num_workers > 0
    prefetch_factor = 2 if num_workers > 0 else None

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
        drop_last=True if shuffle else False
    )

