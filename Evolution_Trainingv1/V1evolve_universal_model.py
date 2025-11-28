import os
import copy
import random
import torch
import torch.nn as nn
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np

# Configuration
DOG_MODEL_PATH = r'Classifier_Training/dog_classifier/best_model.pth'
CAT_MODEL_PATH = r'Classifier_Training/cat_classifier/best_model.pth'
DATASET_PATH = r'Classifier_Training/CatDogBreedDataset/valid'
SAVE_PATH = r'Evolution_Training/evolved_model.pth'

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
    model = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
    return model

def load_finetuned_model(path, num_classes):
    """Loads a fine-tuned MobileNetV2 model."""
    model = torchvision.models.mobilenet_v2(weights=None)
    # Recreate the classifier head to match the fine-tuned architecture
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    
    # Load weights
    if os.path.exists(path):
        state_dict = torch.load(path, map_location='cpu')
        # Handle potential key mismatches if saved differently (e.g., 'model_state_dict')
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        model.load_state_dict(state_dict)
    else:
        raise FileNotFoundError(f"Model not found at {path}")
    
    return model

def calculate_task_vectors(base_model, dog_model, cat_model):
    """
    Calculates task vectors for the backbone (features).
    Returns dictionaries of tensor differences.
    """
    base_state = base_model.features.state_dict()
    dog_state = dog_model.features.state_dict()
    cat_state = cat_model.features.state_dict()
    
    vec_dog = {}
    vec_cat = {}
    
    for key in base_state:
        vec_dog[key] = dog_state[key] - base_state[key]
        vec_cat[key] = cat_state[key] - base_state[key]
        
    return vec_dog, vec_cat

def create_chimera_model(base_model, vec_dog, vec_cat, dog_head, cat_head, genome):
    """
    Creates a merged model using task arithmetic and head surgery.
    genome: [lambda_dog, lambda_cat]
    """
    lambda_dog, lambda_cat = genome
    
    # 1. Clone base model
    chimera = copy.deepcopy(base_model)
    
    # 2. Merge Backbone (Features)
    base_features = chimera.features.state_dict()
    new_features = {}
    
    for key in base_features:
        # theta_new = theta_base + (lambda_dog * vec_dog) + (lambda_cat * vec_cat)
        new_features[key] = base_features[key] + (lambda_dog * vec_dog[key]) + (lambda_cat * vec_cat[key])
        
    chimera.features.load_state_dict(new_features)
    
    # 3. Surgery on the Head (Classifier)
    # Create new Linear layer
    in_features = chimera.classifier[1].in_features
    new_classifier = nn.Linear(in_features, TOTAL_CLASSES)
    
    # Copy weights/biases
    # Indices 0-86: Dog
    new_classifier.weight.data[:NUM_DOG_CLASSES] = dog_head.weight.data
    new_classifier.bias.data[:NUM_DOG_CLASSES] = dog_head.bias.data
    
    # Indices 87-102: Cat
    new_classifier.weight.data[NUM_DOG_CLASSES:] = cat_head.weight.data
    new_classifier.bias.data[NUM_DOG_CLASSES:] = cat_head.bias.data
    
    chimera.classifier[1] = new_classifier
    
    return chimera

def get_dataloader():
    """
    Creates the dataloader for evaluation.
    """
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    dataset = datasets.ImageFolder(DATASET_PATH, transform=transform)
    
    # Create a mapping from Dataset Label -> Model Output Index
    # Assumption: Dataset sorts folders alphabetically.
    # 'cat - ...' folders come first (0 to 15) -> Map to 87-102
    # 'dog - ...' folders come next (16 to 102) -> Map to 0-86
    
    label_map = {}
    class_names = dataset.classes
    
    dog_classes = []
    cat_classes = []
    
    for i, name in enumerate(class_names):
        if 'dog' in name.lower():
            dog_classes.append((i, name))
        elif 'cat' in name.lower():
            cat_classes.append((i, name))
            
    # Sort to ensure alignment with original models (assuming they were trained alphabetically)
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

def evaluate(model, dataloader, label_map):
    """
    Evaluates the model and returns (dog_accuracy, cat_accuracy).
    """
    model.eval()
    model.to(DEVICE)
    
    dog_correct = 0
    dog_total = 0
    cat_correct = 0
    cat_total = 0
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            for i in range(len(labels)):
                true_label = labels[i].item()
                pred_label = preds[i].item()
                
                if true_label in label_map:
                    target_idx = label_map[true_label]
                    
                    # Check if it's a Dog or Cat for reporting
                    if target_idx < NUM_DOG_CLASSES:
                        dog_total += 1
                        if pred_label == target_idx:
                            dog_correct += 1
                    else:
                        cat_total += 1
                        if pred_label == target_idx:
                            cat_correct += 1
                            
    dog_acc = dog_correct / dog_total if dog_total > 0 else 0.0
    cat_acc = cat_correct / cat_total if cat_total > 0 else 0.0
    
    return dog_acc, cat_acc

def main():
    set_seed()
    
    print("Loading models...")
    base_model = load_base_model()
    dog_model = load_finetuned_model(DOG_MODEL_PATH, NUM_DOG_CLASSES)
    cat_model = load_finetuned_model(CAT_MODEL_PATH, NUM_CAT_CLASSES)
    
    print("Calculating task vectors...")
    vec_dog, vec_cat = calculate_task_vectors(base_model, dog_model, cat_model)
    
    # Extract heads for surgery
    dog_head = dog_model.classifier[1]
    cat_head = cat_model.classifier[1]
    
    print("Preparing dataset...")
    dataloader, label_map = get_dataloader()
    
    # Evolutionary Algorithm Settings
    POPULATION_SIZE = 20
    GENERATIONS = 5
    
    # Initialize Population: [lambda_dog, lambda_cat]
    population = []
    for _ in range(POPULATION_SIZE):
        genome = [random.uniform(0.3, 1.2), random.uniform(0.3, 1.2)]
        population.append(genome)
        
    best_genome = None
    best_score = -1.0
    
    print(f"Starting evolution for {GENERATIONS} generations...")
    
    for gen in range(GENERATIONS):
        print(f"\n--- Generation {gen+1} ---")
        scores = []
        
        for i, genome in enumerate(population):
            # Create Chimera
            chimera = create_chimera_model(base_model, vec_dog, vec_cat, dog_head, cat_head, genome)
            
            # Evaluate
            dog_acc, cat_acc = evaluate(chimera, dataloader, label_map)
            total_score = dog_acc + cat_acc
            
            scores.append((total_score, dog_acc, cat_acc, genome))
            print(f"Candidate {i}: Dog={dog_acc:.4f}, Cat={cat_acc:.4f}, Sum={total_score:.4f} | Genome={genome}")
            
            if total_score > best_score:
                best_score = total_score
                best_genome = genome
                # Save best immediately
                torch.save(chimera.state_dict(), SAVE_PATH)
                print(f"  >> New Best Saved! {best_score:.4f}")
        
        # Selection (Pareto-ish: simple sum sort for now as requested)
        scores.sort(key=lambda x: x[0], reverse=True)
        top_half = scores[:POPULATION_SIZE//2]
        
        # Reproduction
        new_population = []
        
        # Elitism: Keep top 2
        new_population.append(top_half[0][3])
        new_population.append(top_half[1][3])
        
        while len(new_population) < POPULATION_SIZE:
            # Crossover
            parent1 = random.choice(top_half)[3]
            parent2 = random.choice(top_half)[3]
            
            child = [
                (parent1[0] + parent2[0]) / 2.0,
                (parent1[1] + parent2[1]) / 2.0
            ]
            
            # Mutation
            if random.random() < 0.3:
                child[0] += random.gauss(0, 0.1)
            if random.random() < 0.3:
                child[1] += random.gauss(0, 0.1)
                
            # Clip
            child[0] = max(0.0, min(2.0, child[0]))
            child[1] = max(0.0, min(2.0, child[1]))
            
            new_population.append(child)
            
        population = new_population

    print(f"\nEvolution Complete.")
    print(f"Best Genome: {best_genome}")
    print(f"Best Score: {best_score}")
    print(f"Model saved to {SAVE_PATH}")

if __name__ == "__main__":
    main()
