#!/bin/bash
# Quick start script for YOLO training

echo "🚀 YOLO Training Quick Start"
echo "=============================="
echo ""

# Activate virtual environment
echo "📦 Activating virtual environment..."
cd /home/yui/Documents/FPTU/smartclassify
source .venv_yolo/bin/activate

# Check if ultralytics is installed
if ! python -c "import ultralytics" 2>/dev/null; then
    echo "❌ Ultralytics not installed. Installing now..."
    pip install ultralytics
fi

# Check CUDA
echo ""
echo "🔍 Checking GPU availability..."
python -c "import torch; print(f'✅ CUDA available: {torch.cuda.is_available()}'); print(f'   GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

echo ""
echo "🎯 Starting YOLO training..."
echo "   Model: YOLO11n (nano)"
echo "   Epochs: 100"
echo "   Dataset: object_detection-7"
echo ""
echo "Press Ctrl+C to stop training"
echo ""

# Start training
python train_yolo.py

echo ""
echo "✅ Training completed!"
echo "📊 Results saved to: yolo_training/object_detection_7/"
echo ""
echo "Next steps:"
echo "  - View results: ls -la yolo_training/object_detection_7/"
echo "  - Validate model: python train_yolo.py --mode validate"
echo "  - Run predictions: python train_yolo.py --mode predict"
