#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Defines the core neural network models for underwater image enhancement.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ImprovedUnitModule(nn.Module):
    """
    An improved enhancement module designed to be lightweight while preserving
    critical features for downstream tasks like object detection.
    """
    
    def __init__(self, input_channels=3, hidden_channels=64):
        super().__init__()
        
        # A lightweight convolutional network for image enhancement
        self.enhancement_net = nn.Sequential(
            # Layer 1
            nn.Conv2d(input_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            # Layer 2
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            # Layer 3
            nn.Conv2d(hidden_channels, input_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(input_channels),
        )
        
        # Pre-register Sobel kernels to avoid re-creation and device transfer
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, x):
        """
        Forward pass of the model.
        The behavior differs between training and inference. During training, it
        returns both the enhanced image and extracted features for loss calculation.
        During inference, it returns only the final enhanced image for efficiency.
        """
        # The enhancement is learned as a residual
        residual = self.enhancement_net(x)
        enhanced = x + residual
        enhanced = torch.clamp(enhanced, 0, 1)

        # During training, we also return features for the perceptual loss
        if self.training:
            original_features = self.extract_features(x)
            enhanced_features = self.extract_features(enhanced)
            return enhanced, {
                'original_features': original_features,
                'enhanced_features': enhanced_features
            }
        
        # During inference, return only the enhanced image
        return enhanced
    
    def extract_features(self, x):
        """
        Extracts multi-scale features for the feature preservation loss.
        Currently, this is simplified to Sobel edge features.
        """
        edge_features = self.sobel_edge(x)
        return [edge_features]
    
    def sobel_edge(self, x):
        """
        Applies the Sobel operator to detect edges in the image.
        """
        # The registered buffers (sobel_x, sobel_y) are automatically moved
        # to the correct device with the model.
        edge_x = F.conv2d(x, self.sobel_x.repeat(3, 1, 1, 1), groups=3, padding=1)
        edge_y = F.conv2d(x, self.sobel_y.repeat(3, 1, 1, 1), groups=3, padding=1)
        
        edge_magnitude = torch.sqrt(edge_x**2 + edge_y**2)
        return edge_magnitude

class JointModel(nn.Module):
    """
    A composite model that combines the enhancement module with a detector.
    This can be used for end-to-end training or evaluation.
    """
    
    def __init__(self, enhancement_module, detector_module):
        super().__init__()
        self.enhancement = enhancement_module
        self.detector = detector_module
    
    def forward(self, x):
        # Enhance the image first
        enhanced_output = self.enhancement(x)
        
        # Handle different outputs from the enhancement module during train/eval
        if isinstance(enhanced_output, tuple):
            enhanced_image, feature_info = enhanced_output
        else:
            enhanced_image, feature_info = enhanced_output, None
        
        # Pass the enhanced image to the detector
        detection_output = self.detector(enhanced_image)
        
        if feature_info:
            return enhanced_image, detection_output, feature_info
        return enhanced_image, detection_output
