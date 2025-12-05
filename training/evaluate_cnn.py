import os
import argparse

import torch
from torch.utils.data import DataLoader

from models.cnn_model import FallCNNModel
from utils.dataset import FallFrameDataset
from utils.metrics import compute_metrics, thresholds_from_logits


def main():
    """
    Evaluate the trained model on the test set.
    
    This script loads a trained model checkpoint and evaluates its performance
    on the test dataset, providing comprehensive metrics to assess how well
    the model generalizes to unseen data.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate the trained fall detection model on test data."
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="processed_frames",
        help="Directory containing the processed frames (should have a 'test' subdirectory).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Number of images to process at once.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the trained model file (e.g., checkpoints/best_model.pth).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for fall classification (0.0 to 1.0).",
    )
    args = parser.parse_args()

    # Set up device (use GPU if available, otherwise CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load test dataset
    test_dir = os.path.join(args.data_root, "test")
    test_dataset = FallFrameDataset(test_dir, train=False)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,  # Windows compatibility
        pin_memory=False,
    )

    # Load the trained model
    print(f"\nLoading model from: {args.checkpoint}")
    model = FallCNNModel(pretrained=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()  # Set to evaluation mode

    # Run inference on all test samples
    print("Running evaluation on test set...")
    all_true_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device).float()

            # Get model predictions
            predictions = model(images)
            binary_predictions, _ = thresholds_from_logits(predictions, threshold=args.threshold)

            # Collect results
            all_true_labels.extend(labels.cpu().numpy().tolist())
            all_predictions.extend(binary_predictions.cpu().numpy().tolist())

    # Calculate and display metrics
    metrics = compute_metrics(all_true_labels, all_predictions, pos_label=1)
    
    print(f"\n{'='*60}")
    print("Test Set Performance")
    print(f"{'='*60}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:   {metrics['recall']:.4f} (fall class - critical metric!)")
    print(f"F1-score: {metrics['f1']:.4f}")
    print(f"\nConfusion Matrix (rows = true labels, columns = predictions):")
    print(metrics["confusion_matrix"])
    print(f"\nDetailed Classification Report:")
    print(metrics["report"])


if __name__ == "__main__":
    main()


