# Elderly Fall Detection System

A deep learning-based computer vision system for detecting falls in elderly individuals using video analysis. This project implements a practical prototype suitable for deployment in homes or care facilities, with emphasis on safety through high recall (minimizing missed falls).

## Overview

Falls are a leading cause of injury and mortality among elderly populations. This system provides a non-intrusive monitoring solution that uses computer vision to analyze video frames and detect fall events in real-time. The system is designed to prioritize safety by minimizing false negatives (missed falls), as these pose greater risks than false alarms.

The implementation uses a Convolutional Neural Network (CNN) based on MobileNetV2 architecture, which provides a good balance between accuracy and computational efficiency for real-time applications. The model processes individual video frames and uses temporal smoothing to reduce false positives.

## Features

- **Frame-level Classification**: Uses MobileNetV2 pretrained on ImageNet for efficient feature extraction
- **Temporal Smoothing**: Implements sliding window approach to reduce noise and false alarms
- **Real-time Processing**: Supports both video file analysis and live webcam feed
- **Safety-Focused**: Model selection prioritizes high recall for fall detection
- **Data Augmentation**: Comprehensive augmentation pipeline for improved generalization
- **Comprehensive Metrics**: Detailed evaluation including accuracy, precision, recall, F1-score, and confusion matrix

## Dataset

This project was trained and evaluated on the **FUKinect Fall Detection Dataset**. The dataset contains depth video sequences of various activities including falls, bending, sitting, and lying, recorded using Microsoft Kinect sensors.

**Dataset Access**: [FUKinect Fall Detection Dataset](https://github.com/MuzafferAslan23/Fall-Detection-Dataset)

Please download the dataset and extract it to your local machine. The dataset structure should be organized as described in the data preparation section below.

## Project Structure

```
fall_detection/
├── data_preparation/
│   └── convert_fukinect_depth_to_frames.py
├── models/
│   └── cnn_model.py
├── training/
│   ├── train_cnn.py
│   └── evaluate_cnn.py
├── inference/
│   ├── infer_on_video.py
│   └── webcam_demo.py
├── utils/
│   ├── dataset.py
│   └── metrics.py
├── requirements.txt
└── README.md
```

## Installation

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Setup

1. **Clone the repository**

   Open your terminal and navigate to the directory where you want to store the project, then run:

   ```bash
   git clone https://github.com/Hari-Narayana-Rath/Fall-Detection.git
   cd Fall-Detection
   ```

2. **Install dependencies**

   Install all required Python packages:

   ```bash
   pip install -r requirements.txt
   ```

   This will install:
   - PyTorch and torchvision
   - OpenCV for video processing
   - scikit-learn for metrics
   - Other necessary dependencies

3. **Download and prepare the dataset**

   Download the FUKinect Fall Detection dataset from the link provided above. Extract the dataset and note the path to the depth folder.

## Usage

### Data Preparation

Before training, you need to convert the depth video sequences into individual frames. Run the data preparation script:

```bash
python data_preparation/convert_fukinect_depth_to_frames.py --depth_root path/to/FUKinect_Fall/depth --output_root processed_frames
```

This script will:
- Extract frames from depth sequences stored as MATLAB files
- Organize frames into train/val/test splits (70%/15%/15%)
- Categorize activities into "fall" and "no_fall" classes
- Save frames as PNG images (224x224 pixels)

The output structure will be:
```
processed_frames/
├── train/
│   ├── fall/
│   └── no_fall/
├── val/
│   ├── fall/
│   └── no_fall/
└── test/
    ├── fall/
    └── no_fall/
```

### Training

Train the fall detection model:

```bash
python training/train_cnn.py --data_root processed_frames --epochs 2 --batch_size 16
```

Key parameters:
- `--data_root`: Path to processed frames directory (default: processed_frames)
- `--epochs`: Number of training epochs (default: 15, but training stops at 2 epochs or 95% accuracy)
- `--batch_size`: Batch size for training (default: 32, adjust based on available memory)
- `--lr`: Learning rate (default: 0.0001)
- `--checkpoint_dir`: Directory to save model checkpoints (default: checkpoints)

The training process will:
- Load and preprocess training data with augmentation
- Train the model using binary cross-entropy loss
- Evaluate on validation set after each epoch
- Save the best model based on validation recall (safety priority)
- Stop early if validation accuracy reaches 95% or after 2 epochs

The best model will be saved to `checkpoints/best_model.pth`.

### Evaluation

Evaluate the trained model on the test set:

```bash
python training/evaluate_cnn.py --data_root processed_frames --checkpoint checkpoints/best_model.pth
```

This will display:
- Overall accuracy, precision, recall, and F1-score
- Confusion matrix
- Detailed classification report for both classes

### Inference

#### Video File Analysis

Process a video file to detect falls:

```bash
python inference/infer_on_video.py --video_path path/to/video.mp4 --checkpoint checkpoints/best_model.pth --display
```

Parameters:
- `--video_path`: Path to input video file
- `--checkpoint`: Path to trained model
- `--display`: Optional flag to display annotated video in a window
- `--window_size`: Number of frames in temporal window (default: 15)
- `--votes_required`: Minimum fall predictions to trigger alert (default: 7)
- `--prob_threshold`: Probability threshold for classification (default: 0.5)

The script processes each frame and uses temporal smoothing to reduce false alarms. Press 'q' in the display window to quit.

#### Real-time Webcam Demo

Run live fall detection using your webcam:

```bash
python inference/webcam_demo.py --checkpoint checkpoints/best_model.pth
```

Parameters:
- `--checkpoint`: Path to trained model
- `--camera_index`: Webcam device number (default: 0)
- `--window_size`: Temporal window size (default: 15)
- `--votes_required`: Minimum votes for alert (default: 7)
- `--prob_threshold`: Classification threshold (default: 0.5)

The demo displays:
- Real-time status: "SAFE" (green) or "FALL DETECTED" (red)
- Current fall probability
- Console alerts when falls are detected

Press 'q' to quit the demo.

## Model Architecture

The system uses a frame-level CNN architecture:

- **Backbone**: MobileNetV2 pretrained on ImageNet
- **Feature Extraction**: 1,280-dimensional feature vectors
- **Classifier Head**: 
  - Dropout (0.3)
  - Fully Connected Layer (1,280 → 128) with ReLU
  - Dropout (0.3)
  - Output Layer (128 → 1) for binary classification

The model outputs a single logit, converted to probability via sigmoid function. At inference, temporal smoothing using a sliding window reduces noise and false positives.

## Performance

On the FUKinect Fall Detection dataset validation set, the model achieves:

- **Accuracy**: 90.21%
- **Precision**: 70.46%
- **Recall (Fall)**: 62.49%
- **F1-Score**: 66.24%

Note: The recall metric is prioritized for safety, as missing a fall is more dangerous than a false alarm. The system can be further improved through extended training, class weighting, or threshold tuning.

## Technical Details

### Data Augmentation

Training data is augmented with:
- Random rotation (±10 degrees)
- Random horizontal flipping (50% probability)
- Color jitter (brightness, contrast, saturation variations)
- ImageNet normalization

### Temporal Smoothing

At inference, the system maintains a sliding window of recent frame predictions. A fall alert is triggered only when a sufficient number of frames in the window are classified as fall, reducing false positives from transient postures.

### Loss Function

Binary Cross-Entropy with Logits (BCEWithLogitsLoss) is used for training. Optional class weighting can be applied to emphasize the fall class and improve recall.

## Limitations and Future Work

- **Dataset Specificity**: Model trained on FUKinect dataset may not generalize to all environments
- **Depth vs RGB**: System processes depth images; RGB adaptation may be needed for some deployments
- **Privacy**: Continuous video monitoring raises privacy concerns; future work could explore privacy-preserving techniques
- **Recall Improvement**: Current recall of 62.49% should be improved to 80-90% for production deployment

Potential improvements:
- Extended training with more epochs
- Class weighting in loss function
- Threshold tuning for better recall
- Temporal modeling with CNN-LSTM architecture
- Evaluation on additional datasets

## Requirements

See `requirements.txt` for complete list. Main dependencies:
- torch
- torchvision
- opencv-python
- scikit-learn
- numpy
- pillow
- tqdm
- scipy

## License

This project is provided as-is for research and educational purposes.

## Citation

If you use this code in your research, please cite:

```
Fall Detection System using Deep Learning
Hari Narayana Rath
https://github.com/Hari-Narayana-Rath/Fall-Detection
```

## Contact

For questions or issues, please open an issue on the GitHub repository.
