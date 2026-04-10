"""
Test script for Cat vs Dog classification model.
"""

import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn
import os

# Load the trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Loading model on device: {device}")

try:
    model = torch.load("model_cat_dog.pth", map_location=device)
    model.eval()
    model = model.to(device)
    print("Model loaded successfully!")
except FileNotFoundError:
    print("Error: model_cat_dog.pth not found!")
    print("Please train the model first using: python train_cat_dog.py --mode=transfer")
    exit()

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
    """Predict class for a single image"""
    if not os.path.exists(image_path):
        return None, None
    
    # Load and preprocess image
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None, None
    
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
        _, predicted = torch.max(outputs, 1)
    
    return class_names[predicted.item()], probabilities[predicted.item()].item()

def batch_predict(directory, limit=None):
    """Predict all images in a directory"""
    if not os.path.exists(directory):
        print(f"Directory not found: {directory}")
        return
    
    results = []
    
    for class_name in sorted(os.listdir(directory)):
        class_path = os.path.join(directory, class_name)
        
        if not os.path.isdir(class_path):
            continue
        
        images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if limit:
            images = images[:limit]
        
        print(f"\nProcessing {class_name}...")
        print("-" * 60)
        
        correct = 0
        total = 0
        
        for img in images:
            img_path = os.path.join(class_path, img)
            prediction, confidence = predict_image(img_path)
            
            if prediction is not None:
                is_correct = (prediction == class_name)
                status = "✓" if is_correct else "✗"
                
                results.append({
                    'image': img,
                    'path': img_path,
                    'actual': class_name,
                    'predicted': prediction,
                    'confidence': confidence,
                    'correct': is_correct
                })
                
                if is_correct:
                    correct += 1
                total += 1
                
                print(f"{img:30s} | {prediction:8s} | {confidence:.2%} | {status}")
        
        if total > 0:
            accuracy = correct / total * 100
            print(f"\n{class_name} Accuracy: {accuracy:.2f}% ({correct}/{total})")
    
    # Overall statistics
    if results:
        overall_correct = sum(1 for r in results if r['correct'])
        overall_total = len(results)
        overall_accuracy = overall_correct / overall_total * 100
        
        print("\n" + "=" * 60)
        print(f"Overall Accuracy: {overall_accuracy:.2f}% ({overall_correct}/{overall_total})")
        print("=" * 60)

# Test on a few sample images
if __name__ == "__main__":
    print("=" * 60)
    print("Cat vs Dog Classification - Model Testing")
    print("=" * 60)
    
    # Check if validation directory exists
    if os.path.exists("data/val"):
        print("\nTesting on validation set (first 10 images per class):")
        batch_predict("data/val", limit=10)
    
    # Or test on a specific image
    elif os.path.exists("data/train/Cat/0.jpg"):
        print("\nTesting on a sample image:")
        test_image = "data/train/Cat/0.jpg"
        prediction, confidence = predict_image(test_image)
        
        if prediction is not None:
            print(f"\nImage: {test_image}")
            print(f"Prediction: {prediction}")
            print(f"Confidence: {confidence:.2%}")
        else:
            print("Could not load test image")
    
    else:
        print("\nNo test images found!")
        print("Please ensure you have:")
        print("  1. Trained the model (model_cat_dog.pth)")
        print("  2. Data in data/train and data/val directories")