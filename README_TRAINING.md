# YOLO Training Guide - Object Detection

Complete guide for training YOLO models on the object_detection-7 dataset (4 classes: candle, frame, speaker, tissue box).

## 🚀 Quick Start

### 1. Activate Virtual Environment
```bash
cd /home/yui/Documents/FPTU/smartclassify
source .venv_yolo/bin/activate
```

### 2. Start Training (Basic)
```bash
python train_yolo.py
```

This will train YOLO11n for 100 epochs with default settings.

### 3. Monitor Training
Training outputs will be saved to `yolo_training/object_detection_7/`

## 📊 Training Modes

### Train with Different Models

**Nano (fastest, lowest accuracy):**
```bash
python train_yolo.py --model yolo11n.pt --epochs 100
```

**Small (balanced):**
```bash
python train_yolo.py --model yolo11s.pt --epochs 100
```

**Medium (better accuracy):**
```bash
python train_yolo.py --model yolo11m.pt --epochs 150
```

**Large (high accuracy, slower):**
```bash
python train_yolo.py --model yolo11l.pt --epochs 200
```

**Extra Large (best accuracy, requires powerful GPU):**
```bash
python train_yolo.py --model yolo11x.pt --epochs 200
```

### Adjust Training Parameters

**Custom epochs and batch size:**
```bash
python train_yolo.py --epochs 150 --batch 32 --img-size 640
```

**Small batch for limited GPU memory:**
```bash
python train_yolo.py --batch 8 --img-size 416
```

**Larger image size for better detection:**
```bash
python train_yolo.py --img-size 1280 --batch 8
```

## 🔍 Validation

Validate your trained model:
```bash
python train_yolo.py --mode validate --weights yolo_training/object_detection_7/weights/best.pt
```

## 🎯 Prediction

Run predictions on validation images:
```bash
python train_yolo.py --mode predict --weights yolo_training/object_detection_7/weights/best.pt
```

Run predictions on custom images:
```bash
python train_yolo.py --mode predict --weights yolo_training/object_detection_7/weights/best.pt --source /path/to/images
```

## 📦 Export Model

Export to ONNX (for deployment):
```bash
python train_yolo.py --mode export --weights yolo_training/object_detection_7/weights/best.pt --export-format onnx
```

Export to TorchScript:
```bash
python train_yolo.py --mode export --weights yolo_training/object_detection_7/weights/best.pt --export-format torchscript
```

Export to TensorFlow:
```bash
python train_yolo.py --mode export --weights yolo_training/object_detection_7/weights/best.pt --export-format saved_model
```

## 📁 Output Structure

After training, you'll find:
```
yolo_training/
└── object_detection_7/
    ├── weights/
    │   ├── best.pt          # Best model checkpoint
    │   └── last.pt          # Last epoch checkpoint
    ├── results.png          # Training metrics plot
    ├── confusion_matrix.png # Confusion matrix
    ├── F1_curve.png         # F1 score curve
    ├── P_curve.png          # Precision curve
    ├── R_curve.png          # Recall curve
    ├── PR_curve.png         # Precision-Recall curve
    └── args.yaml            # Training arguments
```

## 🎛️ Advanced Configuration

Edit `train_yolo.py` to customize:
- **Learning rate**: `LEARNING_RATE`
- **Optimizer**: `OPTIMIZER` (SGD, Adam, AdamW, etc.)
- **Early stopping patience**: `PATIENCE`
- **Data augmentation**: HSV, rotation, scale, flip, mosaic, mixup

## 💡 Tips

### For Limited GPU Memory:
- Reduce batch size: `--batch 4` or `--batch 8`
- Reduce image size: `--img-size 416`
- Use smaller model: `--model yolo11n.pt`

### For Better Accuracy:
- Increase epochs: `--epochs 200` or `--epochs 300`
- Use larger model: `--model yolo11l.pt` or `yolo11x.pt`
- Increase image size: `--img-size 1280`
- Train longer with larger batch size

### For Faster Training:
- Use smaller model: `yolo11n.pt` or `yolo11s.pt`
- Reduce image size: `--img-size 416`
- Use GPU if available

## 📈 Metrics to Monitor

- **mAP50**: Mean Average Precision at IoU=0.5 (higher is better)
- **mAP50-95**: Mean Average Precision at IoU=0.5-0.95 (higher is better)
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)

Good results for object detection:
- mAP50 > 0.70
- mAP50-95 > 0.50

## 🐛 Troubleshooting

### Out of Memory Error
```bash
# Reduce batch size
python train_yolo.py --batch 4 --img-size 416
```

### Training Too Slow
```bash
# Use smaller model
python train_yolo.py --model yolo11n.pt --img-size 640
```

### Model Not Improving
- Increase epochs: `--epochs 200`
- Adjust learning rate in the script
- Check your dataset for labeling errors

## 🔗 Useful Commands

Check GPU availability:
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

Monitor GPU usage (in another terminal):
```bash
watch -n 1 nvidia-smi
```

Resume training from checkpoint:
```python
# In train_yolo.py, change model loading to:
model = YOLO("yolo_training/object_detection_7/weights/last.pt")
```

## 📚 Dataset Info

- **Classes**: 4 (candle, frame, speaker, tissue box)
- **Training images**: Located in `251117-SmartClassify-resource/object_detection-7/train/`
- **Validation images**: Located in `251117-SmartClassify-resource/object_detection-7/valid/`
- **Format**: YOLO format (labels in .txt files)

## 🎓 Next Steps

1. **Start training** with default settings
2. **Monitor results** in `yolo_training/object_detection_7/`
3. **Validate** the best model
4. **Run predictions** on new images
5. **Export** for deployment

Good luck with your training! 🚀
