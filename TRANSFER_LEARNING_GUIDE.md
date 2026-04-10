# Transfer Learning Guide for PyTorch Image Classification

This guide will help you train a custom image classifier using transfer learning on your Cat vs Dog dataset.

## What is Transfer Learning?

**Transfer Learning** is a machine learning technique where a model trained on one task is reused as the starting point for a model on a second task. Instead of training from scratch (which requires millions of images), we:

1. **Load a pre-trained model** (trained on ImageNet with 1.2M images)
2. **Replace the final classification layer** to match your number of classes
3. **Fine-tune** the model on your dataset

### Benefits:
- ✅ **Much less data needed** (hundreds instead of millions)
- ✅ **Faster training** (minutes instead of days)
- ✅ **Higher accuracy** (pre-trained features work well)
- ✅ **Less computational resources**

---

## Your Dataset Structure

You already have a Cat vs Dog dataset in the correct format:

```
data/
├── train/
│   ├── Cat/
│   │   ├── 0.jpg
│   │   ├── 1.jpg
│   │   └── ...
│   └── Dog/
│       ├── 0.jpg
│       ├── 1.jpg
│       └── ...
└── val/  (You need to create this)
    ├── Cat/
    └── Dog/
```

**Important**: The original script expects data in `imds_small/train` and `imds_small/val`. We need to adapt it for your `data` folder.

---

## Step 1: Prepare Your Data

### Create Validation Set

First, let's create a validation set from your training data:

```python
# create_val_split.py
import os
import shutil
from sklearn.model_selection import train_test_split
import random

# Paths
train_dir = 'data/train'
val_dir = 'data/val'

# Create validation directory structure
for class_name in os.listdir(train_dir):
    os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)

# Split data: 80% train, 20% validation
val_split = 0.2

for class_name in os.listdir(train_dir):
    class_path = os.path.join(train_dir, class_name)
    images = os.listdir(class_path)
    
    # Shuffle and split
    random.shuffle(images)
    split_idx = int(len(images) * val_split)
    
    # Move validation images
    val_images = images[:split_idx]
    for img in val_images:
        src = os.path.join(class_path, img)
        dst = os.path.join(val_dir, class_name, img)
        shutil.move(src, dst)
    
    print(f"{class_name}: {len(images) - len(val_images)} train, {len(val_images)} val")
```

**Run this script:**
```bash
cd /home/agnik/pytorch-image-classification
python create_val_split.py
```

---

## Step 2: Install Dependencies

```bash
# Install PyTorch (choose the version for your system)
pip install torch torchvision

# Install other dependencies
pip install scikit-learn pillow
pip install torchsummary
pip install tensorboard
```

---

## Step 3: Understanding Training Modes

The project supports **3 training modes**:

### Mode 1: Finetuning (`--mode=finetune`)
**Model**: ResNet18
**Approach**: Update ALL layers of the network
**Best for**: Large datasets (1000+ images per class)

```bash
python train.py --mode=finetune
```

**How it works:**
```
[Pre-trained ResNet18] → [Modify FC layer] → [Train ALL layers]
  (ImageNet weights)    (2 classes: Cat/Dog)     (High accuracy, slower)
```

**Advantages:**
- Highest possible accuracy
- Adapts features to your specific task

**Disadvantages:**
- Slower training
- Needs more data
- Can overfit on small datasets

---

### Mode 2: Feature Extractor (`--mode=transfer`)
**Model**: MobileNetV2
**Approach**: Freeze early layers, only train the final classifier
**Best for**: Small datasets (100-1000 images per class) or fast training

```bash
python train.py --mode=transfer
```

**How it works:**
```
[Pre-trained MobileNetV2] → [Freeze all but last 5 layers] → [Train only classifier]
  (ImageNet weights)              (Feature extractor)           (Fast, good accuracy)
```

**Advantages:**
- Very fast training
- Works well with small datasets
- Less memory usage
- Prevents overfitting

**Disadvantages:**
- Slightly lower accuracy than finetuning
- Limited adaptation to your specific task

---

### Mode 3: From Scratch (`--mode=scratch`)
**Model**: Custom VGG11
**Approach**: Train entire network from random initialization
**Best for**: Very large datasets (10,000+ images) or very different domain

```bash
python train.py --mode=scratch
```

**How it works:**
```
[Random VGG11] → [Train ALL layers from scratch]
  (No pre-training)    (Requires lots of data, very slow)
```

**Advantages:**
- Complete control over architecture
- Can learn domain-specific features

**Disadvantages:**
- Needs massive dataset
- Very slow training (100 epochs vs 10)
- Lower accuracy without enough data

---

## Step 4: Modify train.py for Your Data

Create a modified version for your Cat vs Dog dataset:

```python
# train_cat_dog.py
import numpy as np
import torch
import torchvision
from torchvision import datasets, models, transforms
import torch.utils.data as data
from torch.utils.tensorboard import SummaryWriter
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import time, os, copy, argparse
import multiprocessing
from torchsummary import summary

# Construct argument parser
ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, help="Training mode: finetune/transfer/scratch")
args = vars(ap.parse_args())

train_mode = args["mode"]

# Set the train and validation directory paths (ADAPTED FOR YOUR DATA)
train_directory = 'data/train'
valid_directory = 'data/val'
PATH = "model_cat_dog.pth" 

# Hyperparameters
bs = 32  # Batch size - reduce if you get CUDA out of memory
num_epochs = 10  # Start with 10 epochs
num_classes = 2  # Cat and Dog
num_cpu = multiprocessing.cpu_count()

# Data transforms
image_transforms = { 
    'train': transforms.Compose([
        transforms.RandomResizedCrop(size=256, scale=(0.8, 1.0)),
        transforms.RandomRotation(degrees=15),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.CenterCrop(size=224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ]),
    'valid': transforms.Compose([
        transforms.Resize(size=256),
        transforms.CenterCrop(size=224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
}
 
# Load data from folders
dataset = {
    'train': datasets.ImageFolder(root=train_directory, transform=image_transforms['train']),
    'valid': datasets.ImageFolder(root=valid_directory, transform=image_transforms['valid'])
}
 
dataset_sizes = {
    'train':len(dataset['train']),
    'valid':len(dataset['valid'])
}

# Create data loaders
dataloaders = {
    'train':data.DataLoader(dataset['train'], batch_size=bs, shuffle=True,
                            num_workers=num_cpu, pin_memory=True, drop_last=True),
    'valid':data.DataLoader(dataset['valid'], batch_size=bs, shuffle=True,
                            num_workers=num_cpu, pin_memory=True, drop_last=True)
}

class_names = dataset['train'].classes
print("Classes:", class_names)
print("Training-set size:", dataset_sizes['train'])
print("Validation-set size:", dataset_sizes['valid'])

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

if train_mode=='finetune':
    print("\nLoading ResNet18 for finetuning...")
    model_ft = models.resnet18(weights='ResNet18_Weights.IMAGENET1K_V1')
    num_ftrs = model_ft.fc.in_features
    model_ft.fc = nn.Linear(num_ftrs, num_classes)
    num_epochs = 15  # More epochs for finetuning

elif train_mode=='scratch':
    print("\nVGG11 from scratch not recommended for small datasets!")
    print("Use --mode=finetune or --mode=transfer instead")
    exit()

elif train_mode=='transfer':
    print("\nLoading MobileNetV2 as feature extractor...")
    model_ft = models.mobilenet_v2(weights='MobileNet_V2_Weights.IMAGENET1K_V1')
    
    # Freeze early layers
    for params in list(model_ft.parameters())[:-5]:
        params.requires_grad = False

    num_ftrs = model_ft.classifier[-1].in_features
    model_ft.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=False),
        nn.Linear(in_features=num_ftrs, out_features=num_classes, bias=True)
    )

model_ft = model_ft.to(device)

# Print model summary
print('\nModel Summary:\n')
for num, (name, param) in enumerate(model_ft.named_parameters()):
    print(f"{num:3d} {name:50s} {param.requires_grad}")

# Loss function
criterion = nn.CrossEntropyLoss()

# Only train parameters that require gradients
optimizer_ft = optim.SGD(filter(lambda p: p.requires_grad, model_ft.parameters()), 
                        lr=0.001, momentum=0.9, weight_decay=1e-4)

# Learning rate scheduler
exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)

print("\nTraining:\n")
def train_model(model, criterion, optimizer, scheduler, num_epochs=30):
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    writer = SummaryWriter()
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)

        for phase in ['train', 'valid']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'train':
                writer.add_scalar('Train/Loss', epoch_loss, epoch)
                writer.add_scalar('Train/Accuracy', epoch_acc, epoch)
                writer.flush()
            else:
                writer.add_scalar('Valid/Loss', epoch_loss, epoch)
                writer.add_scalar('Valid/Accuracy', epoch_acc, epoch)
                writer.flush()

            if phase == 'valid' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')

    model.load_state_dict(best_model_wts)
    return model

model_ft = train_model(model_ft, criterion, optimizer_ft, exp_lr_scheduler,
                       num_epochs=num_epochs)

print("\nSaving the model...")
torch.save(model_ft, PATH)
print(f"Model saved to {PATH}")
```

**Save this as `train_cat_dog.py` in the pytorch-image-classification directory.**

---

## Step 5: Start Training

### Option A: Feature Extractor (Recommended - Fast & Good Accuracy)

```bash
cd /home/agnik/pytorch-image-classification
python train_cat_dog.py --mode=transfer
```

**Expected:**
- Training time: 5-15 minutes (GPU) or 30-60 minutes (CPU)
- Accuracy: 90-95%
- Model size: ~10 MB

### Option B: Finetuning (Best Accuracy, Slower)

```bash
python train_cat_dog.py --mode=finetune
```

**Expected:**
- Training time: 15-30 minutes (GPU) or 1-2 hours (CPU)
- Accuracy: 95-98%
- Model size: ~45 MB

---

## Step 6: Monitor Training with TensorBoard

```bash
# Start TensorBoard (in a new terminal)
tensorboard --logdir=runs

# Open in browser: http://localhost:6006
```

You'll see:
- Training and validation loss
- Training and validation accuracy
- Real-time graphs

---

## Step 7: Test Your Model

Once training is complete, create a test script:

```python
# test_cat_dog.py
import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn

# Load the trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torch.load("model_cat_dog.pth")
model.eval()
model = model.to(device)

# Image transforms
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Class names
class_names = ['Cat', 'Dog']

def predict_image(image_path):
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)
        confidence = torch.nn.functional.softmax(outputs, dim=1)[0][predicted]
    
    return class_names[predicted.item()], confidence.item()

# Test
test_image = "data/train/Cat/0.jpg"
prediction, confidence = predict_image(test_image)
print(f"Image: {test_image}")
print(f"Prediction: {prediction} (confidence: {confidence:.2%})")
```

**Run:**
```bash
python test_cat_dog.py
```

---

## Troubleshooting

### Issue: CUDA out of memory
**Solution:** Reduce batch size in train_cat_dog.py:
```python
bs = 16  # or even 8
```

### Issue: Low accuracy (<80%)
**Solutions:**
1. Increase epochs: `num_epochs = 20`
2. Use finetuning mode instead of transfer
3. Check your data quality and class balance
4. Reduce learning rate: `lr=0.0001`

### Issue: Overfitting (train accuracy >> val accuracy)
**Solutions:**
1. Add more data augmentation
2. Use transfer mode (feature extractor)
3. Add dropout or weight decay
4. Reduce model complexity

### Issue: Training too slow on CPU
**Solutions:**
1. Use transfer mode (faster)
2. Reduce batch size
3. Reduce image size: `size=224, CenterCrop=196`
4. Consider using Google Colab with free GPU

---

## Comparison: Which Mode Should You Use?

| Dataset Size | Recommended Mode | Expected Accuracy | Training Time |
|-------------|-----------------|------------------|--------------|
| < 100 per class | Transfer | 85-90% | 5-10 min |
| 100-500 per class | Transfer or Finetune | 90-95% | 10-20 min |
| 500-2000 per class | Finetune | 95-98% | 15-30 min |
| > 2000 per class | Finetune | 97-99% | 20-40 min |

**For Cat vs Dog:** Start with **Transfer mode** (MobileNetV2). It's fast, accurate, and works well with your dataset size.

---

## Next Steps

After successful training:

1. **Test on new images** to verify accuracy
2. **Export for mobile deployment** if needed
3. **Add data augmentation** if you need better generalization
4. **Experiment with hyperparameters** (learning rate, batch size, etc.)
5. **Try other models** (EfficientNet, Vision Transformer)

---

## Quick Start Command Summary

```bash
# 1. Create validation split
python create_val_split.py

# 2. Train with transfer learning (RECOMMENDED)
python train_cat_dog.py --mode=transfer

# 3. Monitor training
tensorboard --logdir=runs

# 4. Test your model
python test_cat_dog.py
```

That's it! You now have a complete guide to train your Cat vs Dog classifier using transfer learning.