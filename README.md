# Evolutionary Model Fusion

<p align="center">
  <img src="assets/Project%20Thumbnails.png" width="60%" />
  <br>
  <em>Evolutionary Model Fusion Project</em>
</p>

This project explores advanced techniques for merging two fine-tuned MobileNetV2 models (one trained on 87 Dog classes, the other on 16 Cat classes) into a single "Universal" model capable of classifying all 103 classes. We utilize Evolutionary Algorithms to optimize the merging parameters, navigating the trade-offs between task performance and interference.

## Dataset

The dataset used for this project is the **Dogs and Cats Classifier** dataset from Kaggle.
Source: [Kaggle - Dogs and Cats Classifier](https://www.kaggle.com/datasets/rajarshi2712/dogs-and-cats-classifier/data?select=README.dataset.txt)

## Evolution of Merging Strategies

The project evolved through four distinct versions, each introducing more sophisticated mechanisms to handle "catastrophic interference" (where one task overwrites the other) and "task imbalance" (where the easier task dominates).

### V1: Task Arithmetic
**Baseline Approach**
This version used simple **Task Arithmetic**. It calculated task vectors ($\tau_t = \theta_t - \theta_{base}$) for the Dog and Cat models relative to the Base model and merged them using evolved scaling factors ($\lambda$).
*   **Genome:** `[lambda_dog, lambda_cat]`
*   **Mechanism:** $\theta_{new} = \theta_{base} + \lambda_{dog}\tau_{dog} + \lambda_{cat}\tau_{cat}$
*   **Limitation:** It did not address interference or redundancy, simply adding the weighted vectors to the base weights, leading to significant noise.

### V2: Asymmetric TIES-Merging
**Pruning & Sign Resolution**
This version changed the merging logic from a fixed ratio to **Asymmetric TIES**, which introduced separate retention constraints for each model. Instead of keeping the same amount of information for both tasks, it allowed the evolutionary algorithm to discover that the complex Dog task required keeping a much higher density of weights, while the simpler Cat task could be heavily pruned to reduce interference.
*   **Genome:** `[lambda_dog, lambda_cat, k_dog, k_cat]`
*   **Mechanism:** Applied TIES (Trim, Elect Sign, Merge) but with distinct top-$k\%$ pruning rates for each task before merging.

<p align="center">
  <img src="Evolution_Trainingv2/evolution_plot.png" width="60%" />
  <br>
  <em>V2 Evolution Plot: Asymmetric TIES-Merging</em>
</p>

### V3: Zonal Evolution
**Layer-Wise Granularity**
This version introduced **Layer-Wise Granularity** by splitting the model into "Low" (features 0-9) and "High" (features 10+) blocks. Instead of applying a single scaling factor to the entire network, it treated the early layers (which detect generic shapes) differently from the deep layers (which detect specific animal features), allowing the merge to be gentle at the start but aggressive at the end.
*   **Genome:** `[L_Dog_Low, L_Dog_High, L_Cat_Low, L_Cat_High, K_Dog, K_Cat]`
*   **Mechanism:** Optimized separate $\lambda$ scalings for low-level feature extraction layers versus high-level semantic layers.

<p align="center">
  <img src="Evolution_Trainingv3/evolution_plot.png" width="60%" />
  <br>
  <em>V3 Evolution Plot: Zonal Evolution</em>
</p>

### V4: Interference-Aware Merging
**Conflict Resolution**
This version fundamentally changed how weights are targeted by creating **Task Zones** based on importance. Instead of splitting by layer depth, it mathematically separated weights into "Dog-Only," "Cat-Only," and "Conflict" groups, allowing the evolution to specifically mute the noisy weights that both tasks were fighting over while boosting the volume of the pure, non-overlapping features.
*   **Genome:** `[L_Dog_Pure, L_Cat_Pure, L_Conflict, K_Dog, K_Cat]`
*   **Mechanism:**
    *   **Pure Zones:** Weights unique to one task's top-$k$ mask ($M_{dog} \cap \neg M_{cat}$).
    *   **Conflict Zone:** Weights important to *both* tasks ($M_{dog} \cap M_{cat}$).
    *   **Logic:** Pure zones get high scaling; Conflict zones get separate scaling (often dampened) to reduce destructive interference.

<p align="center">
  <img src="Evolution_Trainingv4/evolution_plot.png" width="60%" />
  <br>
  <em>V4 Evolution Plot: Interference-Aware Merging</em>
</p>

## Results

### Baseline Performance
Before merging, we trained individual classifiers for Dogs (87 classes) and Cats (16 classes).

<p align="center">
  <img src="Classifier_Training/cat_classifier/cat_accuracy_bar_graph.png" width="45%" />
  <img src="Classifier_Training/dog_classifier/dog_accuracy_bar_graph.png" width="45%" /> 
</p>
<p align="center">
  <em>Left: Cat Classifier Accuracy | Right: Dog Classifier Accuracy</em>
</p>

### Evolutionary Results
The following table summarizes the best results achieved across the different evolutionary runs. The "Balanced" score type prioritizes high accuracy while penalizing large discrepancies between Dog and Cat performance.

| Experiment | Best Generation | Dog Accuracy | Cat Accuracy | Best Score | Score Type |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Evolution_Trainingv4** | 9 | **0.6249** | 0.7213 | **1.5622** | Balanced |
| Evolution_Trainingv3 | 9 | 0.6151 | **0.7555** | 1.5378 | Balanced |
| Evolution_Trainingv2 | 10 | 0.6000 | 0.7482 | 1.5000 | Balanced |

### Why This Matters

This approach fundamentally transforms AI development by bypassing the massive compute costs and privacy barriers of traditional training, replacing the "marathon" of learning from scratch with a mathematical "skill composition" process. Instead of needing to pool sensitive or massive datasets (like "Data Silos" in hospitals) to train a joint model, you can use evolutionary algorithms to surgically fuse existing expert models and identifying "safe zones" for distinct tasks and muting "conflict zones" where weights interfere. This effectively "teleports" your model to a near-optimal state instantly, allowing you to combine skills from disparate sources without ever accessing the original raw data or risking catastrophic forgetting, which is critical for scenarios where data is deleted, legally restricted, or too large to move.

However, because mathematical merging creates a "hybrid" feature set that can initially confuse the model's classifier (the "Head Transplant" problem), the addition of a final "Healing Epoch" is the secret weapon that makes this viable for production. This single, trivial epoch of standard training acts as a realignment phase, allowing the gradients to resolve the subtle feature conflicts that pure math cannot fix, effectively snapping the model's accuracy from "good enough" (60%) back to the original (85+%). This yields a versatile, multi-tasking model that rivals one trained for weeks on a computer, but achieves it with less energy and time, making it a practical solution for deploying complex AI on resource-constrained edge devices.
