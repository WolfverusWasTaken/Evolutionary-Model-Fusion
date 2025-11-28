import os
import time
import copy
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from PIL import Image
import numpy as np
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
# Path to the dataset root. 
# The script expects subfolders like 'train', 'test', 'valid' 
# containing breed folders like 'cat - breedname' or 'dog - breedname'.
DATASET_ROOT = r"d:/Mine/AI/FeatureExtractorBreeding/Classifier_Training/CatDogBreedDataset"

# Training Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 50  # Maximum epochs, early stopping will likely cut this short
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 5

# Output Directories
DOG_OUTPUT_DIR = "dog_classifier"
CAT_OUTPUT_DIR = "cat_classifier"

# Device Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
# print(f"Using device: {device}") # Moved to main to avoid multiple prints on Windows workers

# ==========================================
# DATA PREPARATION
# ==========================================

def gather_data(root_dir):
    """
    Traverses the root directory to find all images.
    Assumes structure: root/split/class_folder/image.jpg
    or root/class_folder/image.jpg
    
    Returns:
        dog_data: list of (image_path, breed_name)
        cat_data: list of (image_path, breed_name)
    """
    dog_data = []
    cat_data = []
    
    # We will look for images recursively
    # Supported extensions
    exts = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    
    print(f"Scanning {root_dir} for images...")
    
    # Walk through the directory
    for root, dirs, files in os.walk(root_dir):
        if not files:
            continue
            
        # Check the folder name to determine breed and species
        folder_name = os.path.basename(root)
        
        # Logic to identify species and breed based on folder name
        # Case 1: "cat - breed" or "dog - breed" (as seen in the user's dataset)
        species = None
        breed = None
        
        lower_name = folder_name.lower()
        
        if lower_name.startswith('dog - '):
            species = 'dog'
            breed = lower_name.replace('dog - ', '').strip()
        elif lower_name.startswith('cat - '):
            species = 'cat'
            breed = lower_name.replace('cat - ', '').strip()
        elif lower_name == 'dogs' or lower_name == 'cats':
            # Skip generic parent folders if they don't contain breed info directly
            # But if they contain images directly, we might have an issue with breed labeling.
            # Assuming breed folders are deeper or named specifically.
            continue
        else:
            # Fallback/Flexible logic: 
            # If the path contains 'dogs' or 'cats' in parent directories
            path_parts = root.split(os.sep)
            if 'dogs' in [p.lower() for p in path_parts]:
                species = 'dog'
                breed = folder_name # Assume folder name is breed
            elif 'cats' in [p.lower() for p in path_parts]:
                species = 'cat'
                breed = folder_name
        
        if species:
            # Collect valid images
            for file in files:
                if any(file.lower().endswith(ext.replace('*', '')) for ext in exts):
                    full_path = os.path.join(root, file)
                    if species == 'dog':
                        dog_data.append((full_path, breed))
                    else:
                        cat_data.append((full_path, breed))
                        
    print(f"Found {len(dog_data)} Dog images.")
    print(f"Found {len(cat_data)} Cat images.")
    
    return dog_data, cat_data

class BreedDataset(Dataset):
    def __init__(self, data_list, class_to_idx, transform=None):
        """
        data_list: list of (image_path, breed_label)
        class_to_idx: dict mapping breed_label to integer index
        """
        self.data_list = data_list
        self.class_to_idx = class_to_idx
        self.transform = transform
        
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        img_path, label_name = self.data_list[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image in case of error to prevent crash, or handle differently
            image = Image.new('RGB', (224, 224))
            
        label = self.class_to_idx[label_name]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def create_dataloaders(data, batch_size=32):
    """
    Splits data into 80/10/10 and returns dataloaders.
    """
    # Extract labels for stratification
    paths, labels = zip(*data)
    unique_labels = sorted(list(set(labels)))
    class_to_idx = {label: i for i, label in enumerate(unique_labels)}
    
    # Stratified split: 80% Train, 20% Temp (Valid + Test)
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths, labels, test_size=0.2, stratify=labels, random_state=42
    )
    
    # Split Temp into 50% Valid, 50% Test (resulting in 10% each of total)
    valid_paths, test_paths, valid_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=0.5, stratify=temp_labels, random_state=42
    )
    
    # Recombine into list of tuples
    train_data = list(zip(train_paths, train_labels))
    valid_data = list(zip(valid_paths, valid_labels))
    test_data = list(zip(test_paths, test_labels))
    
    print(f"Data Split: Train={len(train_data)}, Valid={len(valid_data)}, Test={len(test_data)}")
    print(f"Number of Classes: {len(unique_labels)}")
    
    # Transforms
    # MobileNetV2 expects 224x224 and specific normalization
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Datasets
    train_dataset = BreedDataset(train_data, class_to_idx, transform=train_transform)
    valid_dataset = BreedDataset(valid_data, class_to_idx, transform=val_test_transform)
    test_dataset = BreedDataset(test_data, class_to_idx, transform=val_test_transform)
    
    # Dataloaders
    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True),
        'val': DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True),
        'test': DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    }
    
    return dataloaders, unique_labels

# ==========================================
# TRAINING & PLOTTING
# ==========================================

def train_model(model, dataloaders, criterion, optimizer, num_epochs=25, patience=5):
    since = time.time()
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    epochs_no_improve = 0
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)
        
        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()
                
            running_loss = 0.0
            running_corrects = 0
            
            # Iterate over data
            # Use tqdm for progress bar
            pbar = tqdm(dataloaders[phase], desc=f"{phase} Phase", leave=False)
            for inputs, labels in pbar:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                optimizer.zero_grad()
                
                # Forward
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    
                    # Backward + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                        
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                # Update progress bar description with current loss/acc
                current_loss = running_loss / ((pbar.n + 1) * inputs.size(0)) # Approximate
                pbar.set_postfix(loss=f"{loss.item():.4f}")
                
            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)
            
            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_acc'].append(epoch_acc.item())
            else:
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.item())
                
                # Deep copy the model
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
        
        print()
        
        # Early Stopping
        if epochs_no_improve >= patience:
            print(f'Early stopping triggered after {epoch+1} epochs.')
            break
            
    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')
    
    # Load best model weights
    model.load_state_dict(best_model_wts)
    return model, history

def evaluate_model(model, dataloader):
    model.eval()
    running_corrects = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            running_corrects += torch.sum(preds == labels.data)
    acc = running_corrects.double() / len(dataloader.dataset)
    return acc.item()

def plot_metrics(history, test_acc, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    epochs = range(1, len(history['train_loss']) + 1)
    
    # 1. Line Graph: Training Loss vs Validation Loss
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history['train_loss'], label='Training Loss')
    plt.plot(epochs, history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'loss_curve.png'))
    plt.close()
    
    # 2. Line Graph: Training Accuracy vs Validation Accuracy
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history['train_acc'], label='Training Accuracy')
    plt.plot(epochs, history['val_acc'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'accuracy_curve.png'))
    plt.close()
    
    # 3. Bar Graph: Final Accuracy for Train, Valid, Test
    # Get final train/val acc from history (best model might be different from last epoch, 
    # but usually we report the best found or final. Let's report best val and corresponding train/test)
    # Actually, let's just use the final values from the best model evaluation
    # We need to re-evaluate train and val on the best model to be precise for the bar chart
    # But for simplicity, we can use the max val acc and the final test acc.
    
    best_val_acc = max(history['val_acc'])
    # Note: Train acc in history is from the last step of that epoch, not necessarily the best model state.
    # Ideally we re-run evaluation.
    
    final_metrics = {
        'Train': history['train_acc'][-1], # Approximate
        'Validation': best_val_acc,
        'Test': test_acc
    }
    
    plt.figure(figsize=(8, 6))
    plt.bar(final_metrics.keys(), final_metrics.values(), color=['blue', 'orange', 'green'])
    plt.title('Final Model Accuracy')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1.0)
    for i, v in enumerate(final_metrics.values()):
        plt.text(i, v + 0.01, f"{v:.4f}", ha='center')
    plt.savefig(os.path.join(output_dir, 'accuracy_bar_graph.png'))
    plt.close()

def build_mobilenet_model(num_classes):
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    # Freeze feature extractor
    for param in model.features.parameters():
        param.requires_grad = False
        
    # Modify the classifier head
    # MobileNetV2 classifier: Sequential(Dropout, Linear)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    
    return model.to(device)

# ==========================================
# MAIN EXECUTION
# ==========================================

def main():
    print(f"Using device: {device}")
    
    # 1. Gather Data
    dog_data, cat_data = gather_data(DATASET_ROOT)
    
    if not dog_data:
        print("No dog data found! Check path.")
        return
    if not cat_data:
        print("No cat data found! Check path.")
        return

    # ==========================================
    # MODEL 1: DOG BREED CLASSIFIER
    # ==========================================
    print("\n" + "="*30)
    print("STARTING DOG BREED CLASSIFIER")
    print("="*30)
    
    # Prepare Data
    dog_dataloaders, dog_classes = create_dataloaders(dog_data, BATCH_SIZE)
    print(f"Dog Breeds: {dog_classes}")
    
    # Build Model
    dog_model = build_mobilenet_model(len(dog_classes))
    
    # Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    # Optimize only the classifier parameters
    optimizer = optim.Adam(dog_model.classifier.parameters(), lr=LEARNING_RATE)
    
    # Train
    dog_model, dog_history = train_model(
        dog_model, dog_dataloaders, criterion, optimizer, 
        num_epochs=NUM_EPOCHS, patience=EARLY_STOPPING_PATIENCE
    )
    
    # Evaluate on Test Set
    print("Evaluating Dog Model on Test Set...")
    dog_test_acc = evaluate_model(dog_model, dog_dataloaders['test'])
    print(f"Dog Model Test Accuracy: {dog_test_acc:.4f}")
    
    # Save Artifacts
    if not os.path.exists(DOG_OUTPUT_DIR):
        os.makedirs(DOG_OUTPUT_DIR)
        
    torch.save(dog_model.state_dict(), os.path.join(DOG_OUTPUT_DIR, 'best_model.pth'))
    plot_metrics(dog_history, dog_test_acc, DOG_OUTPUT_DIR)
    print(f"Dog Classifier artifacts saved to {DOG_OUTPUT_DIR}")
    
    # ==========================================
    # MODEL 2: CAT BREED CLASSIFIER
    # ==========================================
    print("\n" + "="*30)
    print("STARTING CAT BREED CLASSIFIER")
    print("="*30)
    
    # Prepare Data
    cat_dataloaders, cat_classes = create_dataloaders(cat_data, BATCH_SIZE)
    print(f"Cat Breeds: {cat_classes}")
    
    # Build Model
    cat_model = build_mobilenet_model(len(cat_classes))
    
    # Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(cat_model.classifier.parameters(), lr=LEARNING_RATE)
    
    # Train
    cat_model, cat_history = train_model(
        cat_model, cat_dataloaders, criterion, optimizer, 
        num_epochs=NUM_EPOCHS, patience=EARLY_STOPPING_PATIENCE
    )
    
    # Evaluate on Test Set
    print("Evaluating Cat Model on Test Set...")
    cat_test_acc = evaluate_model(cat_model, cat_dataloaders['test'])
    print(f"Cat Model Test Accuracy: {cat_test_acc:.4f}")
    
    # Save Artifacts
    if not os.path.exists(CAT_OUTPUT_DIR):
        os.makedirs(CAT_OUTPUT_DIR)
        
    torch.save(cat_model.state_dict(), os.path.join(CAT_OUTPUT_DIR, 'best_model.pth'))
    plot_metrics(cat_history, cat_test_acc, CAT_OUTPUT_DIR)
    print(f"Cat Classifier artifacts saved to {CAT_OUTPUT_DIR}")

if __name__ == "__main__":
    main()
