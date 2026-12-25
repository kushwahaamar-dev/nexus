# NEXUS: Neural EXtraction & Understanding System

**Rice Datathon 2026 — NeuroTrack Challenge**

Hey! I'm an undergrad and this is my solution for the NeuroTrack EEG classification challenge. I spent way too many hours on this, but I'm really proud of how it turned out. I named it **NEXUS** because it connects multiple models and signal processing techniques together.

## Results at a Glance

| Challenge | Task | Accuracy | Submission |
|-----------|------|----------|------------|
| **Primary** | 4-class limb classification | **76.66%** (validation) | `primary/predictions/submission.zip` ([see note](#about-the-submitted-predictions)) |
| **Advanced** | Limb + Real vs Imagined | **68.99%** | `advanced/predictions/submission_challenge.zip` |

---

## The Problem

We're given EEG recordings from people doing motor imagery tasks. The brain activity looks different depending on which limb they're thinking about moving.

**Primary Challenge:** Classify into 4 limb types:
- `left_hand`
- `right_hand`  
- `both_hands`
- `both_feet`

**Advanced Challenge:** Same thing, but ALSO figure out if the movement was:
- `real` (they actually moved)
- `imagined` (they just thought about moving)

Each trial is **64 EEG channels × 656 time points** at **160 Hz** sampling rate.

The tricky part? The test subjects are completely different people from the training set. So the model has to generalize across different brains, which is honestly really hard.

---

## My Approach

I tried a bunch of things before landing on what worked. Here's the journey:

### What Didn't Work Well
- Single models alone (too much variance between subjects)
- Training without any preprocessing (noisy signals killed accuracy)
- Standard normalization (didn't account for subject differences)

### What Actually Worked
1. **Bandpass filtering (4-40 Hz)** — removes noise outside the motor imagery frequency range
2. **Euclidean Alignment** for CSP + SVM — it whitens the EEG channels with one matrix computed from all the training subjects together
3. **Multi-model ensemble** — different models catch different patterns
4. **CSP + SVM** — old-school BCI method but it adds complementary spatial information

---

## Project Structure

```
NEXUS/
├── primary/                        # Primary challenge (4-class limb)
│   ├── models/                     # All neural network architectures
│   │   ├── eegnet.py              # EEGNet and EEGNet-Attention
│   │   ├── deepconv.py            # ShallowConvNet, DeepConvNet
│   │   ├── ctnet.py               # CNN-Transformer hybrid
│   │   └── advanced.py            # ATCNet, EEGConformer, STGNN, MixNet
│   ├── utils/                      # Data loading and preprocessing
│   ├── checkpoints/                # Saved model weights
│   ├── predictions/                # Final predictions
│   │   └── submission.zip         # ← SUBMIT THIS FOR PRIMARY
│   ├── visualizations/             # All the plots I made
│   ├── train_final_push.py        # Training script that got 76.66%
│   ├── generate_predictions.py    # Creates submission.zip
│   └── README.md
│
├── advanced/                       # Advanced challenge (limb + execution type)
│   ├── checkpoints/                # Multi-task model weights
│   ├── predictions/
│   │   └── submission_challenge.zip  # ← SUBMIT THIS FOR ADVANCED
│   ├── train_advanced_ensemble.py  # Training script for advanced
│   └── generate_advanced_predictions.py
│
└── [Public] Dataset + Challenge Statement/
    └── Dataset/
        ├── Training/               # Primary challenge data
        ├── Evaluation/             # Primary test data (no labels)
        └── Challenge_Dataset/      # Advanced challenge data
            ├── Training_Challenge/
            └── Evaluation_Challenge/
```

---

## How to Run Everything

### Prerequisites

```bash
# I used conda but pip works too
conda create -n neurotrack python=3.11 pytorch torchvision scipy scikit-learn numpy -c pytorch
conda activate neurotrack

# Or with pip:
pip install torch numpy scipy scikit-learn matplotlib
```

### Primary Challenge (76.66%)

```bash
cd NEXUS/primary

# Step 1: Train the ensemble (takes ~30-40 min on Mac M1)
python train_final_push.py

# Step 2: Generate predictions
python generate_predictions.py

# Your submission is now at: predictions_ensemble/submission.zip
```

### Advanced Challenge (68.99%)

```bash
cd NEXUS/advanced

# Step 1: Train multi-task ensemble (takes ~90 min on Mac M1)
python train_advanced_ensemble.py

# Step 2: Generate predictions
python generate_advanced_predictions.py

# Your submission is now at: predictions/submission_challenge.zip
```

### Generate Visualizations (optional but cool)

```bash
cd NEXUS/primary
python visualizations.py
python advanced_visualizations.py
```

---

## The Models I Used

### Primary Challenge Ensemble (9 models)

| Model | What it does | Weight in ensemble |
|-------|--------------|-------------------|
| EEGNet | Compact CNN designed for EEG, uses depthwise convolutions | 6% |
| EEGNet-Attention | EEGNet + self-attention for temporal patterns | 9% |
| ShallowConvNet-EA | Mimics filter bank CSP with neural network | 17% |
| CTNet | CNN + Transformer hybrid | 12% |
| ATCNet | Attention + Temporal Convolution, sliding windows | 5% |
| STGNN-EA | Treats electrodes as graph nodes, learns connectivity | 5% |
| MixNet-EA | Multi-scale temporal branches (fine/medium/coarse) | 10% |
| EEGConformer-EA | Full transformer with convolutional embedding | 13% |
| CSP + SVM | Classic BCI, projects to discriminative spatial patterns | **19%** |

The `-EA` suffix marks the models from the Euclidean Alignment training run.

Funny thing: CSP+SVM is the oldest technique here but got the highest weight! It captures spatial patterns that the deep models miss.

### Advanced Challenge Ensemble (9 models)

Same architectures but with **two output heads**:
- Head 1: Limb classification (4 classes)
- Head 2: Execution type (real vs imagined)

The loss is weighted: `0.7 * limb_loss + 0.3 * exec_loss` since the scoring formula weights limb accuracy more.

---

## Key Techniques Explained

### Euclidean Alignment

Different people have different brain activity patterns even for the same task. Standard EA handles that by computing a separate whitening matrix for each subject. **My version is simpler:** it averages the covariance of every trial from every subject and applies that one matrix to everyone, so it doesn't correct for differences between people.

```python
# Simplified version of what I did
mean_cov = average of all trial covariances
whitening_matrix = inverse_sqrt(mean_cov)
aligned_data = whitening_matrix @ original_data
```

The covariances come from z-scored trials, but the matrix is applied to the filtered data before z-scoring.

I used to say here that this boosted my accuracy by 5-8%. I can't back that up. When I re-scored the four saved `-EA` networks, all of them did better on data that was filtered but not aligned (ShallowConvNet-EA: 61.9% vs 52.1%), so `generate_predictions.py` skips alignment for them. Fitting one matrix per subject is the obvious next thing to try.

### Common Spatial Patterns (CSP)

CSP finds spatial filters that maximize variance for one class while minimizing it for another. It's been used in BCIs since the 2000s. I did one-vs-one CSP for all class pairs then concatenated the log-variance features.

### Ensemble Optimization

I used Dirichlet random search to find optimal weights. Basically:
1. Generate random weight vectors that sum to 1
2. Compute weighted average of all model predictions
3. Keep the weights that give best accuracy
4. Repeat 500-1000 times

I picked the weights on the same validation trials I report accuracy on, so the ensemble score is a bit optimistic.

---

## Signal Analysis

Before building models, I looked at the data to make sure it made sense. Here's what I found:

### Band Power Topographies
The mu band (8-12 Hz) shows clear lateralization — left hand movements suppress activity on the right side of the brain and vice versa. Feet movements show activity at the top center (Cz electrode).

![Band Power](primary/visualizations/band_power_by_class.png)

### Power Spectral Density
Clear differences in the mu and beta bands across classes, especially over motor cortex electrodes.

![PSD](primary/visualizations/psd_by_class.png)

### Event-Related Desynchronization
You can see the mu rhythm suppression during motor imagery, which is the classic ERD pattern.

![ERD/ERS](primary/visualizations/erd_ers.png)

---

## Results Breakdown

### Primary Challenge

| Model | Validation Accuracy |
|-------|-------------------|
| **MEGA ENSEMBLE** | **76.66%** |
| ShallowConvNet-EA | 68.5% |
| EEGConformer-EA | 66.2% |
| ATCNet | 64.8% |
| MixNet-EA | 63.1% |
| EEGNet-Attention | 61.3% |
| CSP + SVM | 58.4% |

These are the numbers I recorded during the datathon. In December 2026 I re-scored the saved checkpoints on the same split. The ensemble gets 77.11% with the weights above, but some single models come out lower than the table: ShallowConvNet-EA 61.9%, EEGConformer-EA 50.2%, MixNet-EA 57.8% and CSP + SVM 49.9%.

Random chance is 25%, so 76.66% is about **3x better than guessing**.

**What this score does and doesn't show:** I validated on a random 85/15 split of trials, so the same people appear in both training and validation. The alignment matrix was computed before that split, and the ensemble weights were tuned on the validation trials. To see how much the mixed split helps, I later compared split types on the public PhysioNet EEGMMIDB recordings. With CSP + SVM, the mixed split scored 45.3% and holding out whole subjects scored 33.3%, a 12-point gap. Expect lower accuracy on new people. Code: `primary/leakage_diagnostic.py`, results: `primary/leakage_results/`.

#### About the submitted predictions

The files in `primary/predictions/` came from CSP + SVM alone, not the ensemble. The original `generate_predictions.py` looked for checkpoint files that didn't exist and skipped every network without stopping. A CSP + SVM-only rebuild matches 1,687 of the 1,706 predictions. I've left those files as they were and fixed the script, which now stops if a network can't load and writes to `primary/predictions_ensemble/`. The evaluation labels aren't public, so I don't have an accuracy for either set.

### Advanced Challenge

| Model | Combined Score |
|-------|---------------|
| **ENSEMBLE** | **68.99%** |
| ShallowConv-MT | 64.0% |
| MixNet-MT | 63.5% |
| ATCNet-MT | 59.2% |
| EEGNet-MT | 53.2% |
| CSP+SVM | 50.1% |

Final breakdown:
- Limb accuracy: 67.23%
- Execution type accuracy: 73.12%
- Combined (0.7×limb + 0.3×exec): 68.99%

---

## Submission Files

As requested by the organizers, here are my predictions on the evaluation data:

**Primary Challenge:**
```
primary/predictions/submission.zip
├── y_pred_87.npy
├── y_pred_88.npy
├── ...
└── y_pred_106.npy
```
Each file is shape `(N,)` with string labels like `'left_hand'`, `'right_hand'`, etc.

**Advanced Challenge:**
```
advanced/predictions/submission_challenge.zip
├── y_pred_challenge_87.npy
├── y_pred_challenge_88.npy
├── ...
└── y_pred_challenge_106.npy
```
Each file is shape `(N, 2)` with columns `[limb_type, execution_type]`.

---

## What I'd Do With More Time

1. **Subject-adaptive fine-tuning** — use a few labeled trials from test subjects to adapt
2. **Test-time augmentation** — average predictions over shifted/scaled versions
3. **Riemannian geometry** — work directly on SPD manifold instead of tangent space
4. **Contrastive learning** — pre-train embeddings to be subject-invariant
5. **More hyperparameter tuning** — I mostly used defaults from papers

---

## Dataset Setup

The code expects the dataset at:
```
NEXUS/[Public] Dataset + Challenge Statement/Dataset/
```

If your path is different, set `NEXUS_DATA` for `primary/generate_predictions.py` and update these files:
- `primary/train_final_push.py`
- `advanced/train_advanced_ensemble.py`
- `advanced/generate_advanced_predictions.py`

---

## Technologies Used

- **Python 3.11**
- **PyTorch 2.5** — for all the deep learning models
- **NumPy / SciPy** — signal processing and linear algebra
- **scikit-learn** — CSP, SVM, preprocessing
- **Matplotlib** — visualizations
- **Apple MPS** — GPU acceleration on Mac (way faster than CPU)

---

## References

These papers helped me a lot:

1. **EEGNet** — Lawhern et al., 2018. "EEGNet: A Compact CNN for EEG-based BCIs"
2. **ShallowConvNet** — Schirrmeister et al., 2017. "Deep Learning with CNNs for EEG Decoding"
3. **EEG Conformer** — Song et al., 2022. "EEG Conformer: Convolutional Transformer for EEG Decoding"
4. **ATCNet** — Altaheri et al., 2023. "Physics-Informed ATCNet"
5. **Euclidean Alignment** — He & Wu, 2019. "Transfer Learning for BCIs"
6. **CSP** — Blankertz et al., 2008. "Optimizing Spatial Filters for BCI"
7. **Motor Imagery ERD** — Pfurtscheller & Neuper, 1997. "Motor Imagery and Direct Brain-Computer Communication"

---

## Acknowledgments

Thanks to the Rice Datathon organizers and Neurotech@Rice for putting together this challenge. It was honestly a great learning experience working with real EEG data.

---

## Author

**NEXUS Team**  
Rice Datathon 2026

---

*This was my first serious EEG project and I learned so much. The hardest part was dealing with cross-subject generalization — every brain is different! The ensemble approach really saved me here.*
