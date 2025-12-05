import os
import argparse

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from models.cnn_model import FallCNNModel
from utils.dataset import FallFrameDataset
from utils.metrics import compute_metrics, thresholds_from_logits


def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    Train the model for one complete epoch.
    
    Args:
        model: The neural network model
        loader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimizer for updating weights
        device: Computing device (CPU or GPU)
    
    Returns:
        Average training loss for this epoch
    """
    model.train()  # Set model to training mode
    total_loss = 0.0

    # Process each batch of images
    for images, labels in tqdm(loader, desc="Training", leave=False):
        # Move data to the appropriate device
        images = images.to(device)
        labels = labels.to(device).float()

        # Zero out gradients from previous iteration
        optimizer.zero_grad()
        
        # Forward pass: get predictions
        predictions = model(images)
        
        # Calculate loss
        loss = criterion(predictions, labels)
        
        # Backward pass: compute gradients
        loss.backward()
        
        # Update model weights
        optimizer.step()

        # Accumulate loss (multiply by batch size for averaging later)
        total_loss += loss.item() * images.size(0)

    # Calculate average loss across all samples
    average_loss = total_loss / len(loader.dataset)
    return average_loss


def eval_one_epoch(model, loader, criterion, device, threshold=0.5):
    """
    Evaluate the model on validation/test data.
    
    Args:
        model: The neural network model
        loader: DataLoader for validation/test data
        criterion: Loss function
        device: Computing device (CPU or GPU)
        threshold: Probability threshold for binary classification
    
    Returns:
        Tuple of (average_loss, metrics_dict)
    """
    model.eval()  # Set model to evaluation mode (no dropout, etc.)
    total_loss = 0.0
    all_true_labels = []
    all_predictions = []

    # Disable gradient computation for efficiency during evaluation
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating", leave=False):
            images = images.to(device)
            labels = labels.to(device).float()

            # Get model predictions
            predictions = model(images)
            
            # Calculate loss
            loss = criterion(predictions, labels)
            total_loss += loss.item() * images.size(0)

            # Convert logits to binary predictions
            binary_predictions, _ = thresholds_from_logits(predictions, threshold=threshold)
            
            # Collect all labels and predictions for metric calculation
            all_true_labels.extend(labels.cpu().numpy().tolist())
            all_predictions.extend(binary_predictions.cpu().numpy().tolist())

    # Calculate average loss and comprehensive metrics
    average_loss = total_loss / len(loader.dataset)
    metrics = compute_metrics(all_true_labels, all_predictions, pos_label=1)
    
    return average_loss, metrics


def main():
    parser = argparse.ArgumentParser(description="Train fall detection CNN on frames.")
    parser.add_argument(
        "--data_root",
        type=str,
        default="processed_frames",
        help="Root directory for processed frames.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for training.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints",
        help="Directory to save model checkpoints.",
    )
    parser.add_argument(
        "--no_pretrained",
        action="store_true",
        help="Disable ImageNet pretraining for MobileNetV2.",
    )
    parser.add_argument(
        "--pos_weight",
        type=float,
        default=None,
        help=(
            "Optional positive class weight (for label=1 / fall) in BCEWithLogitsLoss. "
            "Useful if fall frames are rare."
        ),
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dir = os.path.join(args.data_root, "train")
    val_dir = os.path.join(args.data_root, "val")

    train_dataset = FallFrameDataset(train_dir, train=True)
    val_dataset = FallFrameDataset(val_dir, train=False)

    # Create data loaders
    # Note: Using num_workers=0 for Windows compatibility (avoids multiprocessing issues)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,  # Shuffle training data for better learning
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,  # Don't shuffle validation data
        num_workers=0,
        pin_memory=False,
    )

    # Initialize the model
    model = FallCNNModel(pretrained=not args.no_pretrained).to(device)

    # Set up loss function
    # Binary cross-entropy is appropriate for our binary classification task
    # Optionally, we can weight the fall class more heavily to prioritize recall
    if args.pos_weight is not None:
        pos_weight = torch.tensor([args.pos_weight], dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        print(f"Using weighted loss with fall class weight: {args.pos_weight}")
    else:
        criterion = nn.BCEWithLogitsLoss()
        print("Using standard binary cross-entropy loss.")

    # Set up optimizer and learning rate scheduler
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    # Prepare for training
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_recall = 0.0
    best_accuracy = 0.0
    best_model_path = os.path.join(args.checkpoint_dir, "best_model.pth")
    
    # Training stops when we reach 95% accuracy or complete 2 epochs
    target_accuracy = 0.95
    max_epochs = min(args.epochs, 2)

    # Training loop
    for epoch in range(1, max_epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{max_epochs}")
        print(f"{'='*60}")

        # Train for one epoch
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Training loss: {train_loss:.4f}")

        # Evaluate on validation set
        val_loss, val_metrics = eval_one_epoch(
            model, val_loader, criterion, device, threshold=0.5
        )
        print(f"\nValidation loss: {val_loss:.4f}")
        print("\nValidation Performance:")
        print(f"  Accuracy:  {val_metrics['accuracy']:.4f}")
        print(f"  Precision: {val_metrics['precision']:.4f}")
        print(f"  Recall:    {val_metrics['recall']:.4f} (fall class - most important!)")
        print(f"  F1-score:  {val_metrics['f1']:.4f}")
        print("\nConfusion Matrix (rows = true, columns = predicted):")
        print(val_metrics["confusion_matrix"])
        print("\nDetailed Classification Report:")
        print(val_metrics["report"])

        # Adjust learning rate based on validation loss
        scheduler.step(val_loss)

        # Track the best model
        # We prioritize recall because missing a fall is more dangerous than a false alarm
        current_recall = val_metrics["recall"]
        current_accuracy = val_metrics["accuracy"]
        
        if current_recall > best_recall:
            best_recall = current_recall
            best_accuracy = current_accuracy
            torch.save(model.state_dict(), best_model_path)
            print(f"\n✓ New best model saved!")
            print(f"  Recall: {best_recall:.4f}, Accuracy: {best_accuracy:.4f}")
        elif current_accuracy > best_accuracy:
            best_accuracy = current_accuracy

        # Early stopping if we reach target accuracy
        if current_accuracy >= target_accuracy:
            print(f"\n🎯 Target accuracy of {target_accuracy:.0%} achieved! Stopping early.")
            break

    # Training summary
    print(f"\n{'='*60}")
    print("Training Summary")
    print(f"{'='*60}")
    print(f"Best validation recall (fall): {best_recall:.4f}")
    print(f"Best validation accuracy: {best_accuracy:.4f}")
    print(f"Model saved to: {best_model_path}")


if __name__ == "__main__":
    main()


