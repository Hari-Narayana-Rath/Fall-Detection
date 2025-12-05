"""
Fall Detection CNN Model

This module defines a deep learning model for detecting falls in video frames.
It uses MobileNetV2 as the base architecture, which is lightweight and efficient
for real-time applications.
"""

import torch.nn as nn
from torchvision import models


class FallCNNModel(nn.Module):
    """
    A convolutional neural network for binary classification of fall vs no-fall.
    
    The model uses a pretrained MobileNetV2 backbone to extract features from
    individual video frames, then applies a custom classifier head to make
    the final prediction.
    """

    def __init__(self, pretrained: bool = True):
        """
        Initialize the fall detection model.
        
        Args:
            pretrained: If True, use ImageNet pretrained weights for MobileNetV2.
                       This significantly improves performance.
        """
        super().__init__()
        
        # Load MobileNetV2 with pretrained weights
        backbone = models.mobilenet_v2(pretrained=pretrained)
        
        # Get the feature dimension from the original classifier
        feature_dim = backbone.classifier[1].in_features
        
        # Remove the original ImageNet classifier since we're doing a different task
        backbone.classifier = nn.Identity()
        self.backbone = backbone

        # Build our custom classifier for fall detection
        # We use dropout to prevent overfitting
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, 1),  # Output: single value (fall probability)
        )

    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape [batch_size, channels, height, width]
        
        Returns:
            logits: Raw predictions of shape [batch_size]
        """
        # Extract features using the pretrained backbone
        features = self.backbone(x)
        
        # Apply our custom classifier to get fall/no-fall prediction
        logits = self.classifier(features)
        
        # Remove the extra dimension
        return logits.squeeze(1)


