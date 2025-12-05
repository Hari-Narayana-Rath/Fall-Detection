"""
Convert FUKinect_Fall depth .mat files into image frames suitable for training.

The original dataset stores depth sequences in MATLAB .mat files with a variable
named 'depo1' of shape (H, W, T), e.g. (480, 640, 57).

We:
- Walk through FUKinect_Fall/FUKinect_Fall/depth/{activity}/{subject}/{file}.mat
- Map activities:
    falling -> fall
    everything else (bending, sitting, lying, etc.) -> no_fall
- For each .mat file and each time index t, extract a 2D depth frame,
  normalize it to 0..255, and save as an 8-bit grayscale PNG/JPEG.
- Optionally split at the *file* level into train/val/test.
"""

import os
import argparse
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import cv2
from scipy.io import loadmat


def list_mat_files(depth_root: str) -> List[str]:
    mat_paths: List[str] = []
    for root, _, files in os.walk(depth_root):
        for f in files:
            if f.lower().endswith(".mat"):
                mat_paths.append(os.path.join(root, f))
    return sorted(mat_paths)


def activity_from_path(path: str) -> str:
    """
    Extract activity name from a path like
    .../FUKinect_Fall/depth/falling/1/falling1_derinlik_1.mat
    -> 'falling'
    """
    parts = Path(path).parts
    # Find 'depth' in parts, the next element is activity
    for i, p in enumerate(parts):
        if p.lower() == "depth" and i + 1 < len(parts):
            return parts[i + 1].lower()
    return "unknown"


def label_from_activity(activity: str) -> str:
    """
    Map FUKinect activities to our binary labels.
    """
    if activity == "falling":
        return "fall"
    # All other activities treated as non-fall
    return "no_fall"


def split_files(
    files: List[str], train_ratio: float = 0.7, val_ratio: float = 0.15, seed: int = 42
) -> Tuple[List[str], List[str], List[str]]:
    random.seed(seed)
    random.shuffle(files)
    n = len(files)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_files = files[:n_train]
    val_files = files[n_train : n_train + n_val]
    test_files = files[n_train + n_val :]
    return train_files, val_files, test_files


def normalize_depth_to_uint8(depth: np.ndarray) -> np.ndarray:
    """
    Normalize a single depth frame (H, W) to uint8 [0, 255].
    Ignores zeros if depth has many zeros (common for missing data).
    """
    frame = depth.astype(np.float32)

    # Mask zeros (possible "no data" values)
    mask = frame > 0
    if np.any(mask):
        min_val = frame[mask].min()
        max_val = frame[mask].max()
    else:
        min_val = frame.min()
        max_val = frame.max()

    if max_val <= min_val:
        return np.zeros_like(frame, dtype=np.uint8)

    frame = (frame - min_val) / (max_val - min_val)
    frame = (frame * 255.0).clip(0, 255).astype(np.uint8)
    return frame


def convert_mat_to_frames(
    mat_path: str,
    output_root: str,
    split: str,
    img_size: Tuple[int, int] = (224, 224),
) -> None:
    """
    Load a depth .mat file, extract all time frames, normalize, resize, and save.
    """
    activity = activity_from_path(mat_path)
    label = label_from_activity(activity)
    out_dir = os.path.join(output_root, split, label)
    os.makedirs(out_dir, exist_ok=True)

    try:
        data = loadmat(mat_path)
    except Exception as e:
        print(f"Failed to load {mat_path}: {e}")
        return

    # FUKinect stores depth as 'depo1' (H, W, T)
    if "depo1" not in data:
        print(f"Warning: 'depo1' not found in {mat_path}, keys: {list(data.keys())}")
        return

    depth_vol = data["depo1"]  # shape (H, W, T)
    if depth_vol.ndim != 3:
        print(f"Unexpected depth shape {depth_vol.shape} in {mat_path}")
        return

    h, w, t = depth_vol.shape
    base_name = Path(mat_path).stem

    saved = 0
    for idx in range(t):
        depth_frame = depth_vol[:, :, idx]
        depth_u8 = normalize_depth_to_uint8(depth_frame)
        depth_resized = cv2.resize(depth_u8, img_size, interpolation=cv2.INTER_NEAREST)

        out_name = f"{base_name}_frame{idx:03d}.png"
        out_path = os.path.join(out_dir, out_name)
        cv2.imwrite(out_path, depth_resized)
        saved += 1

    print(f"Converted {mat_path} -> {saved} frames in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert FUKinect_Fall depth .mat files into image frames."
    )
    parser.add_argument(
        "--depth_root",
        type=str,
        default="FUKinect_Fall/FUKinect_Fall/depth",
        help="Root directory of FUKinect_Fall depth .mat files.",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="processed_frames",
        help="Output directory for frames (same layout as other pipelines).",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        nargs=2,
        default=[224, 224],
        help="Image size (width height) for resizing frames.",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.7,
        help="Fraction of .mat files used for training.",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.15,
        help="Fraction of .mat files used for validation.",
    )
    args = parser.parse_args()

    mats = list_mat_files(args.depth_root)
    print(f"Found {len(mats)} .mat depth files under {args.depth_root}.")
    if not mats:
        print("No .mat files found; please check the path.")
        return

    train_files, val_files, test_files = split_files(
        mats, train_ratio=args.train_ratio, val_ratio=args.val_ratio
    )

    print(
        f"Split into train={len(train_files)}, "
        f"val={len(val_files)}, test={len(test_files)} .mat sequences."
    )

    for split_name, split_files_list in [
        ("train", train_files),
        ("val", val_files),
        ("test", test_files),
    ]:
        print(f"\nConverting {len(split_files_list)} .mat files for split '{split_name}'")
        for mat_path in split_files_list:
            convert_mat_to_frames(
                mat_path,
                output_root=args.output_root,
                split=split_name,
                img_size=tuple(args.img_size),
            )


if __name__ == "__main__":
    main()


