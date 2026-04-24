# Number Plate Recognition System - Technical Report

**Project:** Indian Number Plate Recognition System  
**Author:** Kavya  
**Date:** April 23, 2026  

---

## 1. Executive Summary

This report details the simplified implementation of the number plate recognition system. After failed attempts with Transformer and CRNN+CTC approaches, this version uses a simple ResNet18 + direct classification approach with significantly more training data.

### Version History

| Version | Architecture | Result |
|---------|-------------|--------|
| 1.0 | EfficientNet + Transformer | 0% plate accuracy |
| 2.0 | CRNN + CTC | 0% plate accuracy |
| 3.0 | ResNet18 + Direct Classification | **In Progress** |

### Current Status
| Metric | Previous Best | Target |
|--------|-------------|--------|
| Character Accuracy | 11% | 85-90% |
| Full Plate Accuracy | 0% | 70-85% |

---

## 2. Problem Analysis

### 2.1 Previous Failures

**Version 1.0 - Transformer:**
- Severe overfitting (47% train vs 17% val)
- Model memorized training data
- No generalization to test data

**Version 2.0 - CRNN + CTC:**
- CTC loss not converging properly
- Model outputting fixed patterns (always "AA03" or "AP03" prefix)
- Sequence modeling too complex for dataset size

### 2.2 Lessons Learned

1. Complex sequence models need more data than available
2. Pre-trained backbones need proper fine-tuning strategy
3. Simpler classification tasks work better with limited data

---

## 3. Proposed Solution: ResNet18 + Direct Classification

### 3.1 Architecture

```
Input Image (128x128x3)
    ↓
┌─────────────────────────┐
│  ResNet18 Backbone       │  (Pre-trained ImageNet)
│  - Frozen initially     │
│  - Unfrozen at epoch 1 │
└─────────────────────────┘
    ↓ (512 features)
┌─────────────────────────┐
│  Dense(512 → 256)       │
│  + ReLU + Dropout(0.5) │
└─────────────────────────┘
    ↓
┌─────────────────────────┐
│  Dense(256 → 370)       │
│  (10 chars × 37 classes)│
└─────────────────────────┘
    ↓
Reshape: (B, 10, 37)
    ↓
Output: Plate string
```

### 3.2 Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| ResNet18 over EfficientNet | Lighter, faster, proven for classification |
| Direct classification | Simpler than sequence modeling |
| 10 separate classifiers | One per character position |
| More data (3000 samples) | Compensates for simpler model |
| Smaller images (128x128) | Faster training, less overfitting |
| Larger batches (64) | More stable gradients |

---

## 4. Technical Specifications

### 4.1 Data Configuration

| Parameter | Value |
|-----------|-------|
| Total Samples | 3404 (404 real + 3000 synthetic) |
| Training Split | 70% (2383 samples) |
| Validation Split | 15% (511 samples) |
| Test Split | 15% (510 samples) |
| Image Size | 128×128 |
| Batch Size | 64 |
| Vocabulary | 37 characters |

### 4.2 Model Architecture

```
ResNet18:
- Initial: Frozen (lr=3e-4)
- Epoch 1: Unfrozen (lr=1e-4)
- Output: 512-dim feature vector

Classification Head:
- Linear(512 → 256) + ReLU + Dropout(0.5)
- Linear(256 → 370) = 10 chars × 37 classes
```

### 4.3 Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning Rate | 3e-4 (frozen), 1e-4 (unfrozen) |
| Weight Decay | 1e-4 |
| Scheduler | OneCycleLR |
| Max Epochs | 100 |
| Early Stopping | Patience: 30 |
| Mixed Precision | Enabled |

---

## 5. Data Augmentation

| Augmentation | Parameters |
|--------------|------------|
| Rotation | ±20° |
| Gaussian Noise | σ: 10-50 |
| Blur | Kernel: 3-7 |
| Brightness/Contrast | ±30% |
| Perspective | Scale: 5-15% |
| CLAHE | Clip limit: 2.0 |
| Elastic Transform | α: 1, σ: 50 |
| Grid Distortion | 5 steps, 0.3 limit |

---

## 6. Expected Outputs

### 6.1 Model Performance

| Metric | Expected | Notes |
|--------|----------|-------|
| Character Accuracy | 85-90% | Based on similar classification tasks |
| Full Plate Accuracy | 70-85% | 10 positions must all match |
| Mean Edit Distance | <2.0 | Good generalization |
| Training Time | 1-2 hours | ~50 epochs expected |

### 6.2 Training Outputs

| File | Description |
|------|-------------|
| `simple_plate_classifier.pt` | Best model checkpoint |
| `checkpoint_epoch_N.pt` | Periodic saves |
| `training_history.json` | Metrics log |

### 6.3 Evaluation Outputs

| File | Description |
|------|-------------|
| `test_predictions.csv` | Per-image predictions |
| `prediction_results.png` | Visual results |

---

## 7. Computer Vision Preprocessing (Per Guidelines)

The following CV preprocessing is applied before feeding to the model:

1. **Otsu Thresholding**: Isolate bright regions
2. **Morphological Operations**: Clean segmentation
3. **Contour Detection**: Find plate candidates
4. **Harris Corner Detection**: Identify plate boundaries
5. **Perspective Correction**: Rectify skewed plates

---

## 8. Risk Assessment

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| Still overfitting | Medium | Strong dropout (0.5), weight decay |
| Low accuracy | Low | More data, simpler model |
| Training too long | Low | Early stopping at 30 epochs |

---

## 9. Conclusion

The simplified ResNet18 + direct classification approach addresses the failures of previous complex models by:

1. **Simpler architecture** - proven to work with limited data
2. **More data** - 3x synthetic samples
3. **Proper fine-tuning** - unfreeze at epoch 1
4. **Stable training** - OneCycleLR + larger batches

Expected outcome: **70-85% full plate accuracy** within 1-2 hours of training.

---

**Document Status:** Updated for Version 3.0  
**Last Updated:** April 23, 2026