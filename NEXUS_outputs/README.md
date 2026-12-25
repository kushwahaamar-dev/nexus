# NEXUS: NeuroTrack Solution (Rice Datathon 2026)

Hi! I’m an undergrad who built this for the NeuroTrack challenge. I wanted something that was **easy to explain** but still strong enough to compete. I named it **NEXUS** (Neural EXtraction & Understanding System).

**Best validation accuracy:** **76.66%**  
**Submission file:** `predictions/submission.zip` (from CSP + SVM alone, see the [main README](../README.md#about-the-submitted-predictions))  
**Runs on:** Mac (MPS), but works on CPU too

---

## 1. Challenge Summary (in my own words)

We’re given EEG recordings and have to classify **motor imagery** into 4 classes:

- `left_hand`
- `right_hand`
- `both_hands`
- `both_feet`

Each trial is **64 channels × 656 time points** sampled at **160 Hz**.  
The hard part: the **test subjects are all new people**, so the model has to generalize across subjects.

---

## 2. What I built (high level)

NEXUS is a **multi‑model ensemble** with strong preprocessing:

1. **Bandpass filter (4–40 Hz)**  
2. **Euclidean Alignment (EA)**, using one whitening matrix pooled over all training subjects  
3. **Deep models** (EEGNet, CTNet, ATCNet, etc.)  
4. **Classical CSP + SVM**  
5. **Optimized ensemble weights** (Dirichlet search)

---

## 3. Signal Analysis (what I looked at before modeling)

I validated the problem using classic EEG signals:

### Band power topographies
![Band Power by Class](visualizations/band_power_by_class.png)

### Mu band differences (8–12 Hz)
![Mu Band Differences](visualizations/mu_band_differences.png)

### Power spectral density (motor cortex)
![PSD by Class](visualizations/psd_by_class.png)

### ERD / ERS over time
![ERD/ERS](visualizations/erd_ers.png)

These match expected motor‑imagery patterns (contralateral mu suppression, central Cz for feet, etc.).

---

## 4. Full Pipeline (step by step)

### Step 1 — Setup
```bash
pip install torch numpy scipy scikit-learn matplotlib einops tqdm pyyaml
```

### Step 2 — Generate visualizations
```bash
python3 visualizations.py
```

### Step 3 — Train models
```bash
# Quick baseline (4 models)
python3 train_local.py

# Better baseline (6 models + CSP)
python3 train_optimized.py

# Final push (EA + 9 models + ensemble)  ← best result
python3 train_final_push.py
```

### Step 4 — Generate final predictions (submission)
```bash
python3 generate_predictions.py
```

This creates:
```
predictions_ensemble/y_pred_87.npy
...
predictions_ensemble/y_pred_106.npy
predictions_ensemble/submission.zip
```

---

## 6. Important Files (what to look at)

```
primary/
├── models/                 # All model architectures
├── utils/                  # Data loading + preprocessing
├── train_final_push.py     # Best training script
├── generate_predictions.py # Creates submission.zip
├── predictions/            # y_pred_*.npy + submission.zip
├── visualizations/         # All plots
└── README.md
```

---

## 7. Models in the ensemble

| Model | Notes |
|------|------|
| EEGNet | Compact CNN baseline |
| EEGNet‑Attention | EEGNet + attention |
| ShallowConvNet | FBCSP‑style CNN |
| CTNet | CNN + Transformer |
| ATCNet | EEGNet + TCN + attention |
| STGNN‑EA | Graph model on electrodes |
| MixNet‑EA | Multi‑scale temporal model |
| EEGConformer‑EA | Transformer model |
| CSP + SVM | Classic BCI model |

**Fun fact:** CSP+SVM got the **highest ensemble weight (0.19)** even though its solo accuracy was lower. It adds complementary spatial info.

---

## 8. Results

**Best validation accuracy:** **76.66%**  
**Random chance:** 25%  
That’s about **3.07× better than random**.

---

## 9. Predictions (required by organizers)

The organizers asked us to include predictions on the evaluation data.  
I included them here:

```
predictions/submission.zip
predictions/y_pred_87.npy
...
predictions/y_pred_106.npy
```

If you’re viewing this repo, the zip is already ready to upload.

---

## 10. Dataset Path (local setup)

This code assumes the dataset is located here:

```
/Users/amar/Codes/Neurotrack/[Public] Dataset + Challenge Statement/Dataset
```

If your folder is different, set `NEXUS_DATA` for `generate_predictions.py` and update the paths in:
- `train_final_push.py`
- `visualizations.py`

---

## 11. Repro Tips (what worked for me)

- **MPS** gave me the fastest training on Mac.
- If you see NaN warnings from Euclidean Alignment, the run still finishes, but EA models can drop in accuracy.
- I used `train_final_push.py` for the best score. `generate_predictions.py` now runs the full ensemble and writes to `predictions_ensemble/`.

---

## 12. Technologies Used

- Python  
- PyTorch  
- NumPy / SciPy  
- scikit‑learn  
- Matplotlib  
- Apple MPS

---

## 13. References I used

1. **EEGNet** — Lawhern et al., 2018  
2. **ShallowConvNet** — Schirrmeister et al., 2017  
3. **EEG Conformer** — Song et al., 2022  
4. **ATCNet** — Altaheri et al., 2023  
5. **Euclidean Alignment** — He & Wu, 2019  
6. **CSP** — Blankertz et al., 2008  
7. **Mu Rhythm & Motor Imagery** — Pfurtscheller & Neuper, 1997  

---

## 14. Author

**NEXUS Team** — Rice Datathon 2026  

---

*I’m proud of this result — it’s the best model I’ve built so far in EEG.*  
