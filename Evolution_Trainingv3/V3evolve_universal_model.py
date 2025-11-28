import os
import copy
import random
import torch
import torch.nn as nn
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from tqdm import tqdm
import time
import re

# Configuration
DOG_MODEL_PATH = r'd:/Mine/AI/FeatureExtractorBreeding/Classifier_Training/dog_classifier/best_model.pth'
CAT_MODEL_PATH = r'd:/Mine/AI/FeatureExtractorBreeding/Classifier_Training/cat_classifier/best_model.pth'
DATASET_ROOT = r'd:/Mine/AI/FeatureExtractorBreeding/Classifier_Training/CatDogBreedDataset'
SAVE_PATH = r'd:/Mine/AI/FeatureExtractorBreeding/Evolution_Training/universal_model_ties.pth'
LOG_PATH = r'd:/Mine/AI/FeatureExtractorBreeding/Evolution_Training/evolution_log.csv'

NUM_DOG_CLASSES = 87
NUM_CAT_CLASSES = 16
TOTAL_CLASSES = NUM_DOG_CLASSES + NUM_CAT_CLASSES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_base_model():
    """Loads the standard ImageNet MobileNetV2."""
    print("Loading Base Model (ImageNet)...")
    model = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
    return model

def load_finetuned_model(path, num_classes):
    """Loads a fine-tuned MobileNetV2 model."""
    print(f"Loading Fine-tuned Model from {path}...")
    model = torchvision.models.mobilenet_v2(weights=None)
    # Recreate the classifier head to match the fine-tuned architecture
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    
    # Load weights
    if os.path.exists(path):
        state_dict = torch.load(path, map_location='cpu')
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        model.load_state_dict(state_dict)
    else:
        raise FileNotFoundError(f"Model not found at {path}")
    
    return model

def calculate_task_vectors(base_model, dog_model, cat_model):
    """
    Calculates raw task vectors for the backbone (features).
    Returns dictionaries of tensor differences.
    """
    print("Calculating Task Vectors...")
    base_state = base_model.features.state_dict()
    dog_state = dog_model.features.state_dict()
    cat_state = cat_model.features.state_dict()
    
    vec_dog = {}
    vec_cat = {}
    
    for key in tqdm(base_state, desc="Computing Vectors"):
        vec_dog[key] = dog_state[key] - base_state[key]
        vec_cat[key] = cat_state[key] - base_state[key]
        
    return vec_dog, vec_cat

def get_layer_index(key):
    """
    Extracts the layer index from the state dict key.
    MobileNetV2 features keys are usually '0.weight', '1.conv...', etc.
    Returns -1 if no integer found at the start.
    """
    parts = key.split('.')
    if parts[0].isdigit():
        return int(parts[0])
    return -1

def ties_merging_weights(vec_dog, vec_cat, genome):
    """
    Implements Zonal Asymmetric TIES-Merging.
    Genome: [L_Dog_Lo, L_Dog_Hi, L_Cat_Lo, L_Cat_Hi, K_Dog, K_Cat]
    """
    l_dog_lo, l_dog_hi, l_cat_lo, l_cat_hi, k_dog, k_cat = genome
    
    merged_vec = {}
    
    for key in vec_dog:
        # Determine Lambdas based on Layer Index
        idx = get_layer_index(key)
        
        if idx != -1 and idx < 10:
            # Low Level Layers
            lambda_dog = l_dog_lo
            lambda_cat = l_cat_lo
        else:
            # High Level Layers (or unknown)
            lambda_dog = l_dog_hi
            lambda_cat = l_cat_hi

        # 1. Scaling
        scaled_dog = lambda_dog * vec_dog[key]
        scaled_cat = lambda_cat * vec_cat[key]
        
        # 2. Trim (Top-k%)
        def trim_tensor(tensor, k_fraction):
            if tensor.numel() == 0: return tensor
            k_num = int(tensor.numel() * k_fraction)
            if k_num == 0: return tensor 
            
            abs_t = tensor.abs()
            threshold = torch.kthvalue(abs_t.flatten(), abs_t.numel() - k_num + 1).values
            
            mask = abs_t >= threshold
            return tensor * mask

        trimmed_dog = trim_tensor(scaled_dog, k_dog)
        trimmed_cat = trim_tensor(scaled_cat, k_cat)
        
        # 3. Elect Sign
        total_vec = trimmed_dog + trimmed_cat
        elected_sign = torch.sign(total_vec)
        
        # 4. Disjoint Merge
        mask_dog = (torch.sign(trimmed_dog) == elected_sign) & (elected_sign != 0)
        mask_cat = (torch.sign(trimmed_cat) == elected_sign) & (elected_sign != 0)
        
        filtered_dog = trimmed_dog * mask_dog
        filtered_cat = trimmed_cat * mask_cat
        
        count_active = mask_dog.float() + mask_cat.float()
        count_active[count_active == 0] = 1.0 
        
        merged_val = (filtered_dog + filtered_cat) / count_active
        
        merged_vec[key] = merged_val
        
    return merged_vec

def create_chimera_model(base_model, vec_dog, vec_cat, dog_head, cat_head, genome):
    """
    Creates a merged model using Zonal Asymmetric TIES-Merging and head surgery.
    """
    # 1. Clone base model
    chimera = copy.deepcopy(base_model)
    
    # 2. Merge Backbone (Features) using Zonal TIES
    merged_vecs = ties_merging_weights(vec_dog, vec_cat, genome)
    
    base_features = chimera.features.state_dict()
    new_features = {}
    
    for key in base_features:
        new_features[key] = base_features[key] + merged_vecs[key]
        
    chimera.features.load_state_dict(new_features)
    
    # 3. Surgery on the Head (Classifier)
    in_features = chimera.classifier[1].in_features
    new_classifier = nn.Linear(in_features, TOTAL_CLASSES)
    
    # Copy weights/biases
    new_classifier.weight.data[:NUM_DOG_CLASSES] = dog_head.weight.data
    new_classifier.bias.data[:NUM_DOG_CLASSES] = dog_head.bias.data
    
    new_classifier.weight.data[NUM_DOG_CLASSES:] = cat_head.weight.data
    new_classifier.bias.data[NUM_DOG_CLASSES:] = cat_head.bias.data
    
    chimera.classifier[1] = new_classifier
    
    return chimera

def get_dataloader(split='valid'):
    """
    Creates the dataloader for evaluation.
    """
    path = os.path.join(DATASET_ROOT, split)
    if not os.path.exists(path):
        print(f"Warning: {path} does not exist. Skipping.")
        return None, None

    print(f"Creating DataLoader for {split}...")
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    dataset = datasets.ImageFolder(path, transform=transform)
    
    # Create a mapping from Dataset Label -> Model Output Index
    label_map = {}
    class_names = dataset.classes
    
    dog_classes = []
    cat_classes = []
    
    for i, name in enumerate(class_names):
        if 'dog' in name.lower():
            dog_classes.append((i, name))
        elif 'cat' in name.lower():
            cat_classes.append((i, name))
            
    dog_classes.sort(key=lambda x: x[1])
    cat_classes.sort(key=lambda x: x[1])
    
    # Map Dog classes to 0..86
    for model_idx, (dataset_idx, name) in enumerate(dog_classes):
        if model_idx < NUM_DOG_CLASSES:
            label_map[dataset_idx] = model_idx
            
    # Map Cat classes to 87..102
    for model_idx, (dataset_idx, name) in enumerate(cat_classes):
        if model_idx < NUM_CAT_CLASSES:
            label_map[dataset_idx] = NUM_DOG_CLASSES + model_idx

    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    
    return dataloader, label_map

def evaluate(model, dataloader, label_map, desc="Evaluating"):
    """
    Evaluates the model and returns (dog_accuracy, cat_accuracy).
    """
    if dataloader is None:
        return 0.0, 0.0

    model.eval()
    model.to(DEVICE)
    
    dog_correct = 0
    dog_total = 0
    cat_correct = 0
    cat_total = 0
    
    # Add tqdm to dataloader
    pbar = tqdm(dataloader, desc=desc, leave=False)
    
    with torch.no_grad():
        for inputs, labels in pbar:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            for i in range(len(labels)):
                true_label = labels[i].item()
                pred_label = preds[i].item()
                
                if true_label in label_map:
                    target_idx = label_map[true_label]
                    
                    if target_idx < NUM_DOG_CLASSES:
                        dog_total += 1
                        if pred_label == target_idx:
                            dog_correct += 1
                    else:
                        cat_total += 1
                        if pred_label == target_idx:
                            cat_correct += 1
            
            # Update progress bar with current stats
            curr_dog = dog_correct / dog_total if dog_total > 0 else 0
            curr_cat = cat_correct / cat_total if cat_total > 0 else 0
            pbar.set_postfix({'Dog': f'{curr_dog:.2f}', 'Cat': f'{curr_cat:.2f}'})
                            
    dog_acc = dog_correct / dog_total if dog_total > 0 else 0.0
    cat_acc = cat_correct / cat_total if cat_total > 0 else 0.0
    
    return dog_acc, cat_acc

def main():
    set_seed()
    
    print("Loading models...")
    base_model = load_base_model()
    dog_model = load_finetuned_model(DOG_MODEL_PATH, NUM_DOG_CLASSES)
    cat_model = load_finetuned_model(CAT_MODEL_PATH, NUM_CAT_CLASSES)
    
    vec_dog, vec_cat = calculate_task_vectors(base_model, dog_model, cat_model)
    
    dog_head = dog_model.classifier[1]
    cat_head = cat_model.classifier[1]
    
    val_loader, label_map = get_dataloader('valid')
    
    # Evolutionary Settings
    POPULATION_SIZE = 20
    GENERATIONS = 10
    
    # Initialize Population: [L_Dog_Lo, L_Dog_Hi, L_Cat_Lo, L_Cat_Hi, K_Dog, K_Cat]
    population = []
    for _ in range(POPULATION_SIZE):
        genome = [
            random.uniform(0.3, 1.0), # L_Dog_Lo
            random.uniform(0.5, 1.5), # L_Dog_Hi
            random.uniform(0.3, 1.0), # L_Cat_Lo
            random.uniform(0.5, 1.5), # L_Cat_Hi
            random.uniform(0.4, 0.8), # K_Dog
            random.uniform(0.1, 0.4)  # K_Cat
        ]
        population.append(genome)
        
    best_overall_genome = None
    best_overall_score = -999.0
    
    log_data = []
    
    print(f"Starting Zonal Asymmetric Evolution for {GENERATIONS} generations...")
    
    for gen in range(GENERATIONS):
        print(f"\n--- Generation {gen+1}/{GENERATIONS} ---")
        scores = []
        
        pop_pbar = tqdm(enumerate(population), total=len(population), desc=f"Gen {gen+1} Population")
        
        for i, genome in pop_pbar:
            pop_pbar.set_description(f"Gen {gen+1} | Cand {i+1} | Merging")
            
            # Merging
            chimera = create_chimera_model(base_model, vec_dog, vec_cat, dog_head, cat_head, genome)
            
            # Evaluating
            pop_pbar.set_description(f"Gen {gen+1} | Cand {i+1} | Eval")
            dog_acc, cat_acc = evaluate(chimera, val_loader, label_map, desc=f"Eval Cand {i+1}")
            
            # Balanced Fitness Function
            total_score = (dog_acc * 1.5) + cat_acc - abs(dog_acc - cat_acc)
            
            scores.append((total_score, dog_acc, cat_acc, genome))
            
        # Sort by score
        scores.sort(key=lambda x: x[0], reverse=True)
        
        best_gen_score, best_gen_dog, best_gen_cat, best_gen_genome = scores[0]
        
        print(f"Gen {gen+1} Best: Score={best_gen_score:.4f} | Dog={best_gen_dog:.4f}, Cat={best_gen_cat:.4f}")
        print(f"  Genome: L_Dog_Lo={best_gen_genome[0]:.2f}, L_Dog_Hi={best_gen_genome[1]:.2f}, L_Cat_Lo={best_gen_genome[2]:.2f}, L_Cat_Hi={best_gen_genome[3]:.2f}, K_Dog={best_gen_genome[4]:.2f}, K_Cat={best_gen_genome[5]:.2f}")
        
        # Log
        log_data.append({
            'Generation': gen + 1,
            'Best_Genome': str(best_gen_genome),
            'Val_Dog_Acc': best_gen_dog,
            'Val_Cat_Acc': best_gen_cat,
            'Balanced_Score': best_gen_score
        })
        
        if best_gen_score > best_overall_score:
            best_overall_score = best_gen_score
            best_overall_genome = best_gen_genome
            print(f"  >> New Global Best! Saving model...")
            chimera = create_chimera_model(base_model, vec_dog, vec_cat, dog_head, cat_head, best_gen_genome)
            torch.save(chimera.state_dict(), SAVE_PATH)
            
        # Selection & Reproduction
        top_half = scores[:POPULATION_SIZE//2]
        new_population = []
        
        # Elitism (Top 2)
        new_population.append(top_half[0][3])
        new_population.append(top_half[1][3])
        
        while len(new_population) < POPULATION_SIZE:
            parent1 = random.choice(top_half)[3]
            parent2 = random.choice(top_half)[3]
            
            child = []
            # Crossover
            for g in range(6):
                child.append((parent1[g] + parent2[g]) / 2.0)
            
            # Mutation
            for g in range(6):
                if random.random() < 0.3:
                    # Different mutation scale for K vs L? 
                    # K is 0-1, L is 0-2. 0.1 std dev is fine for both generally, maybe smaller for K.
                    sigma = 0.05 if g >= 4 else 0.1
                    child[g] += random.gauss(0, sigma)
            
            # Clamping
            child[0] = max(0.0, min(2.0, child[0])) # L_Dog_Lo
            child[1] = max(0.0, min(2.0, child[1])) # L_Dog_Hi
            child[2] = max(0.0, min(2.0, child[2])) # L_Cat_Lo
            child[3] = max(0.0, min(2.0, child[3])) # L_Cat_Hi
            child[4] = max(0.05, min(1.0, child[4])) # K_Dog
            child[5] = max(0.05, min(1.0, child[5])) # K_Cat
            
            new_population.append(child)
            
        population = new_population

    # Save Log
    df = pd.DataFrame(log_data)
    df.to_csv(LOG_PATH, index=False)
    print(f"\nEvolution Log saved to {LOG_PATH}")
    
    # Final Evaluation
    print("\n--- Final Evaluation of Best Model ---")
    best_model = create_chimera_model(base_model, vec_dog, vec_cat, dog_head, cat_head, best_overall_genome)
    
    # Train Data
    train_loader, _ = get_dataloader('train')
    if train_loader:
        t_dog, t_cat = evaluate(best_model, train_loader, label_map, desc="Eval Train")
        print(f"Train: Dog={t_dog:.4f}, Cat={t_cat:.4f}")
        
    # Test Data
    test_loader, _ = get_dataloader('test')
    if test_loader:
        test_dog, test_cat = evaluate(best_model, test_loader, label_map, desc="Eval Test")
        print(f"Test:  Dog={test_dog:.4f}, Cat={test_cat:.4f}")
    else:
        print("Test dataset not found.")

if __name__ == "__main__":
    main()
