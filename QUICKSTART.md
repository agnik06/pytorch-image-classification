# Quick Start: Cat vs Dog Classification with Transfer Learning

Get started training your Cat vs Dog classifier in 5 minutes!

## Prerequisites

```bash
# Install PyTorch and dependencies
pip install torch torchvision scikit-learn pillow
pip install torchsummary tensorboard
```

## Quick Start (5 Steps)

### Step 1: Create Validation Split

```bash
cd /home/agnik/pytorch-image-classification
python create_val_split.py
```

This splits your data into 80% train and 20% validation.

### Step 2: Train Model (Choose One)

**Option A: Fast Training (Recommended)** - ~5-10 minutes
```bash
python train_cat_dog.py --mode=transfer
```
- Model: MobileNetV2 (feature extractor)
- Accuracy: 90-95%
- Fast and efficient

**Option B: Best Accuracy** - ~15-30 minutes
```bash
python train_cat_dog.py --mode=finetune
```
- Model: ResNet18 (finetune all layers)
- Accuracy: 95-98%
- Slower but more accurate

### Step 3: Monitor Training (Optional)

In a new terminal:
```bash
tensorboard --logdir=runs
```

Open browser: http://localhost:6006

### Step 4: Test Your Model

```bash
python test_cat_dog.py
```

This will test on your validation set and show accuracy.

### Step 5: Use Your Model

```python
import torch
from torchvision import transforms, models
from PIL import Image

# Load model
model = torch.load("model_cat_dog.pth")
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Predict
image = Image.open("your_image.jpg").convert('RGB')
image_tensor = transform(image).unsqueeze(0)

with torch.no_grad():
    output = model(image_tensor)
    _, predicted = torch.max(output, 1)
    
class_names = ['Cat', 'Dog']
print(f"Prediction: {class_names[predicted.item()]}")
```

## Troubleshooting

**Issue: CUDA out of memory**
- Solution: Reduce batch size in `train_cat_dog.py`: `bs = 16`

**Issue: Training too slow**
- Solution: Use `--mode=transfer` instead of `--mode=finetune`

**Issue: Low accuracy**
- Solution: Train for more epochs (change `num_epochs = 15` or `20`)

**Issue: ModuleNotFoundError**
- Solution: Install missing dependencies: `pip install torch torchvision pillow scikit-learn`

## Expected Results

### With Transfer Mode (MobileNetV2)
- Training time: 5-10 min (GPU) or 30-60 min (CPU)
- Model size: ~10 MB
- Accuracy: 90-95%
- Best for: Fast deployment, mobile apps

### With Finetune Mode (ResNet18)
- Training time: 15-30 min (GPU) or 1-2 hours (CPU)
- Model size: ~45 MB
- Accuracy: 95-98%
- Best for: Best possible accuracy, desktop apps

## Files Created

After training, you'll have:
- `model_cat_dog.pth` - Trained model
- `runs/` - TensorBoard logs (monitor training)
- `data/train/` - Training images (80% of original)
- `data/val/` - Validation images (20% of original)

## What's Happening?

1. **Data Preparation**: Splits your Cat vs Dog images into train/val sets
2. **Model Loading**: Downloads pre-trained model (trained on ImageNet)
3. **Training**: Fine-tunes the model on your Cat vs Dog data
4. **Evaluation**: Tests model on validation set
5. **Saving**: Saves the trained model for later use

## Next Steps

- ✅ Try different hyperparameters (learning rate, batch size)
- ✅ Add more data augmentation
- ✅ Experiment with other models (EfficientNet, Vision Transformer)
- ✅ Export to mobile (TorchScript, ONNX)
- ✅ Create a web app or mobile app using the model

## Need Help?

See detailed documentation:
- `TRANSFER_LEARNING_GUIDE.md` - Complete guide with explanations
- `README.md` - Original project documentation (different dataset)

## Summary Commands

```bash
# 1. Setup
pip install torch torchvision scikit-learn pillow torchsummary tensorboard

# 2. Prepare data
python create_val_split.py

# 3. Train (choose one)
python train_cat_dog.py --mode=transfer  # Fast
# OR
python train_cat_dog.py --mode=finetune  # Best accuracy

# 4. Test
python test_cat_dog.py

# 5. Done! Your model is ready to use.
```

That's it! You now have a trained Cat vs Dog classifier.