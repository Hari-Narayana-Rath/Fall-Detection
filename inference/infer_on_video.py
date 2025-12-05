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
    Create the image preprocessing pipeline for video frames.
    
    Converts frames to the format expected by the model.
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
    # Red for fall, green for safe
    color = (0, 0, 255) if status_text == "FALL DETECTED" else (0, 255, 0)
    
    cv2.putText(
        frame,
        f"Status: {status_text}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2,
    )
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
    Run fall detection on a video file.
    
    This function processes a video file frame by frame, applies the trained
    model to detect falls, and optionally displays the results with annotations.
    """
    parser = argparse.ArgumentParser(
        description="Detect falls in a video file using the trained model."
    )
    parser.add_argument(
        "--video_path",
        type=str,
        required=True,
        help="Path to the input video file (e.g., video.mp4).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the trained model file (e.g., checkpoints/best_model.pth).",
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
    parser.add_argument(
        "--display",
        action="store_true",
        help="Display the annotated video in a window (press 'q' to quit).",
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

    # Set up preprocessing
    transform = get_transform()
    
    # Open video file
    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file: {args.video_path}")
        print("Please check that the file exists and is a valid video format.")
        return

    # Temporal smoothing window
    prediction_window = deque(maxlen=args.window_size)

    print(f"\nProcessing video: {args.video_path}")
    print("="*60)

    frame_count = 0
    # Process each frame
    while True:
        ret, frame = cap.read()
        if not ret:
            break  # End of video

        frame_count += 1

        # Convert BGR to RGB and preprocess
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_tensor = transform(rgb_frame).unsqueeze(0).to(device)

        # Get model prediction
        with torch.no_grad():
            logits = model(input_tensor)
            fall_probability = torch.sigmoid(logits).item()

        # Update temporal window
        is_fall = 1 if fall_probability >= args.prob_threshold else 0
        prediction_window.append(is_fall)

        # Count fall votes in recent window
        fall_votes = sum(prediction_window)
        
        # Determine status
        if fall_votes >= args.votes_required:
            status = "FALL DETECTED"
        else:
            status = "SAFE"

        # Display annotated frame if requested
        if args.display:
            annotated = annotate_frame(frame.copy(), status, fall_probability)
            cv2.imshow("Fall Detection - Video", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("\nStopped by user.")
                break

        # Print status (can be redirected to log file)
        print(
            f"Frame {frame_count}: P(fall)={fall_probability:.3f}, "
            f"votes={fall_votes}/{len(prediction_window)}, status={status}"
        )

    # Clean up
    cap.release()
    if args.display:
        cv2.destroyAllWindows()
    
    print(f"\nProcessing complete. Processed {frame_count} frames.")


if __name__ == "__main__":
    main()


