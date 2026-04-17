# Project Structure

```
emoji-sentiment-training/
├── train.py                  # Main training script (with GPU checking)
├── check_gpu.py              # GPU diagnostic tool
├── requirements.txt          # Python dependencies
├── SETUP_GUIDE.md            # Setup and usage instructions
├── README.md                 # This file
│
├── data/                     # Dataset directory
│   ├── dataset.csv           # 👈 ADD YOUR TRAINING DATA HERE
│   ├── test_dataset.csv      # (Optional) Additional test data
│   └── sample_dataset.csv    # Example format
│
├── models/                   # Trained models (auto-created during training)
│   ├── best_text_model.pth
│   ├── best_emoji_model.pth
│   └── best_combined_model.pth
│
└── results/                  # Training results (auto-created)
    ├── summary.txt           # Final accuracy & F1 scores
    ├── config.json           # Training configuration used
    └── loss_curves.png       # Visualization of loss curves
```

## Quick Start

### 1. Verify GPU Setup
```bash
python check_gpu.py
```

Expected output:
```
✅ GPU DETECTED:
   Device Name: NVIDIA GeForce RTX 3090
   GPU Memory: 24.00 GB
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Add Your Dataset
- Place your CSV file in `data/dataset.csv`
- Columns needed: `text` and `label`
- Labels: "Negative", "Neutral", "Positive"

### 4. Run Training
```bash
python train.py
```

The script will automatically:
- ✓ Detect your GPU
- ✓ Load and preprocess data
- ✓ Build emoji vocabulary
- ✓ Train 3 models (Text, Emoji, Combined)
- ✓ Save best models to `models/`
- ✓ Generate results in `results/`

## Three Models Trained

| Pipeline | Architecture | Input |
|----------|-------------|-------|
| **Text** | BERT + Classifier | Text only (emojis removed) |
| **Emoji** | LSTM with Custom Vocab | Emojis only (text removed) |
| **Combined** | BERT + LSTM Fusion | Text + Emojis together |

## GPU Training Benefits

✅ **Much faster** - 3-20x speedup vs CPU  
✅ **Can train larger models**  
✅ **Real-time feedback** - Progress visible during training  

The script automatically uses GPU if available, falls back to CPU otherwise.

## Configuration

Edit `train.py` → `CONFIG` dict to customize:

```python
CONFIG = {
    'batch_size': 32,           # Reduce if out of memory
    'num_epochs': 5,            # More epochs for better accuracy
    'learning_rate': 2e-4,      # Tune if loss doesn't decrease
    'max_text_len': 128,        # Max BERT token length
    'max_emoji_len': 20,        # Max emojis per sample
    'hidden_dim_text': 256,     # Text model hidden size
    'hidden_dim_emoji': 128,    # Emoji model hidden size
    ...
}
```

## Expected Results

After training you'll see:

```
====== FINAL RESEARCH RESULTS SUMMARY ======
Pipeline     Accuracy    F1 Score
text         0.7850      0.7823
emoji        0.6920      0.6891
combined     0.8120      0.8105  <-- BEST
=============================================
```

## Troubleshooting

### GPU Not Detected?
```bash
python check_gpu.py
# Follow the suggestions in output
```

### Out of Memory?
Reduce in `train.py`:
- `batch_size`: 32 → 16 or 8
- `hidden_dim_text`: 256 → 128
- `hidden_dim_emoji`: 128 → 64

### Slow Training?
- Make sure GPU is being used (check `check_gpu.py`)
- GPU memory might be shared with display
- Restart PC to free GPU memory

## Monitoring Training

During training, you'll see per-epoch stats:
```
Epoch 1/5 | Loss: 0.9234 | Train Acc: 0.6523 | Val Acc: 0.6890 | Val F1: 0.6812
Epoch 2/5 | Loss: 0.7821 | Train Acc: 0.7123 | Val Acc: 0.7234 | Val F1: 0.7156
  ✓ New best model saved (F1=0.7156)
```

Loss should decrease, accuracy should increase.

## Output Files

After training:

1. **models/best_*_model.pth** - Trained model weights
2. **results/summary.txt** - Accuracy and F1 scores
3. **results/config.json** - Exact configuration used
4. **results/loss_curves.png** - Visual comparison of losses

## For More Help

See: `SETUP_GUIDE.md` for detailed setup instructions
