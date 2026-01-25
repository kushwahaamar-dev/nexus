# advanced (Primary + Advanced NeuroTrack)

Hi! I’m an undergrad and I made this folder so I can run **both** the primary and advanced NeuroTrack challenges from one place. I kept it as simple as I could while still using the strong models from the main `primary` folder.

---

## Dataset Paths (as used here)

**Primary dataset root:**
```
/Users/amar/Codes/Neurotrack/[Public] Dataset + Challenge Statement/Dataset
```

**Advanced challenge dataset folders:**
```
.../Dataset/Challenge_Dataset/Training_Challenge
.../Dataset/Challenge_Dataset/Evaluation_Challenge
```

If your path is different, set:
```
export NEXUS_DATA_ROOT="/your/path/to/Dataset"
```

---

## Primary Challenge (4-class motor imagery)

### Train (best pipeline)
```bash
python3 train_primary.py
```

### Predict (submission.zip)
```bash
python3 predict_primary.py
```

Output:
```
../primary/predictions/submission.zip
../primary/predictions/y_pred_87.npy
...
../primary/predictions/y_pred_106.npy
```

---

## Advanced Challenge (limb + execution type)

This task predicts **two things per trial**:
1. Limb type (4 classes)
2. Execution type (real vs imagined)

### Train
```bash
python3 train_advanced.py
```

### Predict
```bash
python3 predict_advanced.py
```

Output:
```
predictions_challenge/y_pred_challenge_87.npy
...
predictions_challenge/y_pred_challenge_106.npy
predictions_challenge/submission_challenge.zip
```

---

## File Map

```
advanced/
├── common.py                 # shared paths
├── train_primary.py          # uses primary/train_final_push.py
├── predict_primary.py        # uses primary/generate_predictions.py
├── train_advanced.py         # multi-task EEGNet (limb + execution)
├── predict_advanced.py       # predictions for advanced eval
└── README.md
```

---

## Notes (from my runs)

- I used **MPS** on Mac; CPU works but is slower.
- The advanced challenge model is **multi-task EEGNet** with two heads.
- The primary challenge still uses the best NEXUS pipeline from `primary/`.

