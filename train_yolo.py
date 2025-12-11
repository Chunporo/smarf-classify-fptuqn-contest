"""
YOLO Training Script for Object Detection on Custom Dataset
Dataset: object_detection-7 (4 classes: candle, frame, speaker, tissue box)
"""

import os
from pathlib import Path
from ultralytics import YOLO
import torch

# ============================================================================
# CONFIGURATION
# ============================================================================

# Dataset configuration
DATASET_PATH = (
    Path(__file__).parent / "251117-SmartClassify-resource" / "object_detection-7"
)
DATA_YAML = DATASET_PATH / "data.yaml"

# Training configuration
MODEL_NAME = "yolo11n.pt"  # Options: yolo11n, yolo11s, yolo11m, yolo11l, yolo11x
EPOCHS = 100
IMG_SIZE = 640
BATCH_SIZE = 16  # Adjust based on your GPU memory
DEVICE = 0 if torch.cuda.is_available() else "cpu"  # 0 for GPU, "cpu" for CPU

# Training hyperparameters
LEARNING_RATE = 0.01
OPTIMIZER = "auto"  # Options: SGD, Adam, AdamW, NAdam, RAdam, RMSProp, auto
PATIENCE = 50  # Early stopping patience

# Output configuration
PROJECT_NAME = "yolo_training"
EXPERIMENT_NAME = "object_detection_7"

# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================


def train_yolo():
    """
    Train YOLO model on the object detection dataset
    """
    print("=" * 80)
    print("YOLO Training Configuration")
    print("=" * 80)
    print(f"Model: {MODEL_NAME}")
    print(f"Dataset: {DATASET_PATH}")
    print(f"Data YAML: {DATA_YAML}")
    print(f"Device: {DEVICE} ({'GPU' if DEVICE != 'cpu' else 'CPU'})")
    print(f"Epochs: {EPOCHS}")
    print(f"Image Size: {IMG_SIZE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print("=" * 80)

    # Check if data.yaml exists
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"data.yaml not found at {DATA_YAML}")

    # Load pretrained YOLO model (will auto-download if not present)
    print(f"\nLoading model: {MODEL_NAME}...")
    model = YOLO(MODEL_NAME)

    # Start training
    print("\nStarting training...\n")
    results = model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        lr0=LEARNING_RATE,
        optimizer=OPTIMIZER,
        patience=PATIENCE,
        project=PROJECT_NAME,
        name=EXPERIMENT_NAME,
        exist_ok=True,
        pretrained=True,
        verbose=True,
        # Data augmentation
        hsv_h=0.015,  # HSV-Hue augmentation
        hsv_s=0.7,  # HSV-Saturation augmentation
        hsv_v=0.4,  # HSV-Value augmentation
        degrees=0.0,  # Image rotation (+/- deg)
        translate=0.1,  # Image translation (+/- fraction)
        scale=0.5,  # Image scale (+/- gain)
        shear=0.0,  # Image shear (+/- deg)
        perspective=0.0,  # Image perspective (+/- fraction)
        flipud=0.0,  # Image flip up-down (probability)
        fliplr=0.5,  # Image flip left-right (probability)
        mosaic=1.0,  # Mosaic augmentation (probability)
        mixup=0.0,  # Mixup augmentation (probability)
        copy_paste=0.0,  # Copy-paste augmentation (probability)
    )

    print("\n" + "=" * 80)
    print("Training completed!")
    print("=" * 80)
    print(f"Results saved to: {PROJECT_NAME}/{EXPERIMENT_NAME}")
    print(f"Best weights: {PROJECT_NAME}/{EXPERIMENT_NAME}/weights/best.pt")
    print(f"Last weights: {PROJECT_NAME}/{EXPERIMENT_NAME}/weights/last.pt")

    return results


def validate_model(weights_path="yolo_training/object_detection_7/weights/best.pt"):
    """
    Validate the trained model
    """
    print("\n" + "=" * 80)
    print("Running validation...")
    print("=" * 80)

    model = YOLO(weights_path)
    metrics = model.val(data=str(DATA_YAML))

    print(f"\nValidation Results:")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

    return metrics


def predict_sample(
    weights_path="yolo_training/object_detection_7/weights/best.pt",
    source="251117-SmartClassify-resource/object_detection-7/valid/images",
    save_dir="predictions",
):
    """
    Run predictions on sample images
    """
    print("\n" + "=" * 80)
    print("Running predictions...")
    print("=" * 80)

    model = YOLO(weights_path)
    results = model.predict(
        source=source,
        save=True,
        project=save_dir,
        name="results",
        conf=0.25,  # Confidence threshold
        iou=0.7,  # NMS IoU threshold
    )

    print(f"\nPredictions saved to: {save_dir}/results")
    return results


def export_model(
    weights_path="yolo_training/object_detection_7/weights/best.pt", format="onnx"
):
    """
    Export model to different formats
    Supported formats: onnx, torchscript, coreml, saved_model, pb, tflite, edgetpu, tfjs
    """
    print("\n" + "=" * 80)
    print(f"Exporting model to {format}...")
    print("=" * 80)

    model = YOLO(weights_path)
    path = model.export(format=format)

    print(f"\nModel exported to: {path}")
    return path


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLO Training Script")
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "validate", "predict", "export"],
        help="Mode to run: train, validate, predict, or export",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_NAME,
        help="Model name (e.g., yolo11n.pt, yolo11s.pt)",
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS, help="Number of training epochs"
    )
    parser.add_argument("--batch", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--img-size", type=int, default=IMG_SIZE, help="Image size")
    parser.add_argument(
        "--weights",
        type=str,
        default="yolo_training/object_detection_7/weights/best.pt",
        help="Path to trained weights (for validate/predict/export)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="251117-SmartClassify-resource/object_detection-7/valid/images",
        help="Source for prediction",
    )
    parser.add_argument(
        "--export-format",
        type=str,
        default="onnx",
        help="Export format (onnx, torchscript, etc.)",
    )

    args = parser.parse_args()

    # Update configuration from arguments
    MODEL_NAME = args.model
    EPOCHS = args.epochs
    BATCH_SIZE = args.batch
    IMG_SIZE = args.img_size

    # Execute based on mode
    if args.mode == "train":
        results = train_yolo()
        print("\nTo validate the model, run:")
        print("  python train_yolo.py --mode validate")

    elif args.mode == "validate":
        metrics = validate_model(args.weights)

    elif args.mode == "predict":
        results = predict_sample(args.weights, args.source)

    elif args.mode == "export":
        path = export_model(args.weights, args.export_format)

    print("\n✅ Done!")
