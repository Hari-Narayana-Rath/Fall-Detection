"""
Dataset loader for fall detection frames.

This module handles loading and preprocessing of image frames for training
and evaluation. It automatically applies data augmentation during training
to improve model generalization.
"""

import os
from typing import Tuple

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class FallFrameDataset(Dataset):
    """
    Dataset class for loading fall detection frames.
    
    Expects the following directory structure:
        root_dir/
            fall/          (images of falls)
            no_fall/       (images of normal activities)
    """

    def __init__(self, root_dir: str, train: bool = True):
        """
        Initialize the dataset.
        
        Args:
            root_dir: Path to the directory containing 'fall' and 'no_fall' subdirectories
            train: If True, apply data augmentation. If False, only basic preprocessing.
        """
        self.root_dir = root_dir
        self.train = train

        # Define our two classes: 0 = no fall, 1 = fall
        self.classes = ["no_fall", "fall"]
        self.class_to_idx = {class_name: idx for idx, class_name in enumerate(self.classes)}

        # Collect all image files with their labels
        self.samples = []
        for class_name in self.classes:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
                
            # Find all image files in this class directory
            for filename in os.listdir(class_dir):
                if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    image_path = os.path.join(class_dir, filename)
                    label = self.class_to_idx[class_name]
                    self.samples.append((image_path, label))

        if not self.samples:
            print(f"Warning: No images found in {root_dir}")

        # Set up image transformations
        # Training uses augmentation to improve generalization
        # Validation/test uses only normalization
        if train:
            self.transform = transforms.Compose([
                transforms.RandomRotation(degrees=10),      # Slight rotation
                transforms.RandomHorizontalFlip(p=0.5),     # Mirror images
                transforms.ColorJitter(                     # Vary brightness/contrast
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02
                ),
                transforms.ToTensor(),                     # Convert to tensor
                transforms.Normalize(                      # ImageNet normalization
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
        else:
            # For validation/test: just normalize, no augmentation
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])

    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple:
        """
        Get a single sample from the dataset.
        
        Args:
            idx: Index of the sample to retrieve
            
        Returns:
            A tuple of (image_tensor, label) where label is 0 (no fall) or 1 (fall)
        """
        image_path, label = self.samples[idx]
        
        # Load and convert image to RGB (handles grayscale images)
        with Image.open(image_path) as img:
            img = img.convert("RGB")
        
        # Apply transformations (augmentation + normalization)
        img_tensor = self.transform(img)
        
        return img_tensor, label


