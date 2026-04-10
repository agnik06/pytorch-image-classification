"""
Create validation split from training data.
Splits data into 80% train and 20% validation.
"""

import os
import shutil
import random

# Paths
train_dir = 'data/train'
val_dir = 'data/val'

# Create validation directory structure
print("Creating validation directory structure...")
for class_name in os.listdir(train_dir):
    class_path = os.path.join(train_dir, class_name)
    if os.path.isdir(class_path):
        val_class_path = os.path.join(val_dir, class_name)
        os.makedirs(val_class_path, exist_ok=True)

# Split data: 80% train, 20% validation
val_split = 0.2

print("\nSplitting data into train/validation...")
print("-" * 50)

total_train = 0
total_val = 0

for class_name in sorted(os.listdir(train_dir)):
    class_path = os.path.join(train_dir, class_name)
    
    if not os.path.isdir(class_path):
        continue
    
    images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if len(images) == 0:
        print(f"{class_name}: No images found, skipping...")
        continue
    
    # Shuffle and split
    random.seed(42)  # For reproducibility
    random.shuffle(images)
    split_idx = int(len(images) * val_split)
    
    train_images = images[split_idx:]
    val_images = images[:split_idx]
    
    # Move validation images
    val_class_path = os.path.join(val_dir, class_name)
    for img in val_images:
        src = os.path.join(class_path, img)
        dst = os.path.join(val_class_path, img)
        shutil.move(src, dst)
    
    print(f"{class_name:15s}: {len(train_images):5d} train, {len(val_images):5d} val")
    total_train += len(train_images)
    total_val += len(val_images)

print("-" * 50)
print(f"{'Total':15s}: {total_train:5d} train, {total_val:5d} val")
print(f"\nValidation split created successfully!")
print(f"Train data: {train_dir}")
print(f"Val data:   {val_dir}")