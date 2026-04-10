"""
Training script for Cat vs Dog classification using transfer learning.
"""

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
# import torch.nn.functional as F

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