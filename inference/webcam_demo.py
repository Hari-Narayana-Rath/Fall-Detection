"""
Real-time fall detection using webcam.

This script provides a live demonstration of the fall detection system
using a webcam feed. It processes frames in real-time and displays
predictions with visual overlays.
"""

import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import torch
from torchvision import transforms

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.cnn_model import FallCNNModel


def get_transform():
    """
    Create the image preprocessing pipeline.
    
    This converts webcam frames to the format expected by the model:
    - Resize to 224x224 (model input size)
    - Normalize using ImageNet statistics
    """
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def annotate_frame(frame, status_text, fall_probability):
    """
    Draw status information on the video frame.
    
    Args:
        frame: OpenCV image frame
        status_text: Either "SAFE" or "FALL DETECTED"
        fall_probability: Probability of fall (0.0 to 1.0)
    
    Returns:
        Annotated frame with text overlay
    """
    # Use red for fall, green for safe
    color = (0, 0, 255) if status_text == "FALL DETECTED" else (0, 255, 0)
    
    # Draw status text
    cv2.putText(
        frame,
        f"Status: {status_text}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2,
    )
    
    # Draw probability
    cv2.putText(
        frame,
        f"P(fall): {fall_probability:.2f}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    
    return frame


def main():
    """
    Main function for webcam-based fall detection demo.
    
    This function:
    1. Loads the trained model
    2. Opens the webcam
    3. Processes each frame in real-time
    4. Uses temporal smoothing to reduce false alarms
    5. Displays results with visual overlays
    """
    parser = argparse.ArgumentParser(
        description="Real-time fall detection using webcam."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the trained model file (e.g., checkpoints/best_model.pth).",
    )
    parser.add_argument(
        "--camera_index",
        type=int,
        default=0,
        help="Webcam device number (usually 0 for default camera).",
    )
    parser.add_argument(
        "--window_size",
        type=int,
        default=15,
        help="Number of recent frames to consider for temporal smoothing.",
    )
    parser.add_argument(
        "--votes_required",
        type=int,
        default=7,
        help="Minimum number of 'fall' predictions needed to trigger alert.",
    )
    parser.add_argument(
        "--prob_threshold",
        type=float,
        default=0.5,
        help="Probability threshold for classifying a frame as 'fall' (0.0 to 1.0).",
    )
    args = parser.parse_args()

    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load the trained model
    print(f"Loading model from: {args.checkpoint}")
    model = FallCNNModel(pretrained=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    # Set up image preprocessing
    transform = get_transform()
    
    # Open webcam
    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        print(f"Error: Could not open webcam (device {args.camera_index})")
        print("Make sure your webcam is connected and not being used by another application.")
        return

    # Temporal smoothing: keep track of recent predictions
    # This helps reduce false alarms from single-frame misclassifications
    prediction_window = deque(maxlen=args.window_size)

    print("\n" + "="*60)
    print("Fall Detection Webcam Demo")
    print("="*60)
    print("Press 'q' to quit")
    print("="*60 + "\n")

    # Main loop: process each frame
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame from webcam.")
            break

        # Convert BGR (OpenCV format) to RGB and preprocess
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_tensor = transform(rgb_frame).unsqueeze(0).to(device)

        # Get model prediction
        with torch.no_grad():
            logits = model(input_tensor)
            fall_probability = torch.sigmoid(logits).item()

        # Update temporal window
        # 1 = fall predicted, 0 = no fall
        is_fall = 1 if fall_probability >= args.prob_threshold else 0
        prediction_window.append(is_fall)
        
        # Count how many recent frames predicted fall
        fall_votes = sum(prediction_window)
        
        # Determine status: need enough votes to trigger alert
        if fall_votes >= args.votes_required:
            status = "FALL DETECTED"
            # Alert in console (in production, this could trigger SMS/email)
            if is_fall == 1:  # Only print once per detection
                print("⚠️  ALERT: Potential fall detected!")
        else:
            status = "SAFE"

        # Draw status on frame and display
        annotated_frame = annotate_frame(frame, status, fall_probability)
        cv2.imshow("Fall Detection - Webcam", annotated_frame)

        # Check for quit key
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("\nShutting down...")
            break

    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    print("Demo ended.")


if __name__ == "__main__":
    main()


