# GPU Setup & Training Guide
## Emoji Sentiment Analysis - Local Training

### Prerequisites Installed:
- CUDA Toolkit (check version below)
- cuDNN (compatible with your CUDA version)
- Python 3.8+

### Step 1: Verify CUDA/GPU Setup

```bash
# Check CUDA installation
nvidia-smi

# Check CUDA version
nvcc --version

# You should see:
# - GPU name (e.g., NVIDIA GeForce RTX 3090)
# - CUDA Version: 12.x
# - GPU Memory
```

### Step 2: Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv emoji_env
emoji_env\Scripts\activate  # Windows
# source emoji_env/bin/activate  # Linux/Mac

# Install PyTorch with CUDA support
# IMPORTANT: Select the right CUDA version from https://pytorch.org/get-started/locally/

# For CUDA 12.1 (most common):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# For CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt
```

### Step 3: Prepare Your Data

1. **Create dataset directory:**
   ```bash
   mkdir data
   ```

2. **Add training dataset:**
   - Place your main dataset at: `data/dataset.csv`
   - Expected columns:
     - `text` (or `comment`) - The tweet/comment text with emojis
     - `label` (or `sentiment`) - Sentiment label: "Negative", "Neutral", or "Positive"

3. **Add test dataset (optional):**
   - Place test set at: `data/test_dataset.csv`
   - Same column format as above

### Step 4: Run Training

```bash
# Make sure your virtual environment is activated
python train.py
```

### What the Script Does:

1. **GPU Detection** - Automatically checks if CUDA is available
2. **Data Loading** - Loads and validates your CSV files
3. **Preprocessing** - Extracts text, emojis, and combined features
4. **3-Model Training:**
   - **Pipeline A (Text-only)**: BERT-based text classifier
   - **Pipeline B (Emoji-only)**: LSTM with custom emoji vocabulary
   - **Pipeline C (Combined)**: BERT + LSTM for text + emojis
5. **Evaluation** - Tests on validation and test sets
6. **Results** - Saves models and comparison charts

### Output Files:

```
project/
├── data/
│   ├── dataset.csv              (your training data)
│   └── test_dataset.csv         (optional test data)
├── models/
│   ├── best_text_model.pth
│   ├── best_emoji_model.pth
│   └── best_combined_model.pth
├── results/
│   ├── summary.txt              (accuracy & F1 scores)
│   ├── config.json              (training parameters)
│   └── loss_curves.png          (training visualizations)
```

### Configuration:

Edit `CONFIG` dictionary in `train.py` to customize:
- `batch_size`: 32 (default)
- `num_epochs`: 5 (default)
- `learning_rate`: 2e-4 (default)
- `embed_dim`: 64
- `hidden_dim_text`: 256
- `hidden_dim_emoji`: 128

### Troubleshooting:

**GPU not detected:**
```bash
# Run this to verify PyTorch GPU support
python -c "import torch; print(f'GPU Available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

**CUDA Version Mismatch:**
- Check your CUDA version: `nvcc --version`
- Install correct PyTorch: https://pytorch.org/get-started/locally/

**cuDNN Issues:**
- Ensure cuDNN is in your system PATH
- Or add to environment: `set CUDNN_PATH=C:\path\to\cudnn\bin`

**Out of Memory (OOM):**
- Reduce `batch_size` in CONFIG (e.g., 16 or 8)
- Reduce model `hidden_dim` values

### Dataset Format Example:

```csv
text,label
"Love this product! 😍✨ #amazing",Positive
"Not happy with this 😢",Negative
"It's okay, nothing special 😐",Neutral
```

### Next Steps:

1. Add your `data/dataset.csv`
2. Run: `python train.py`
3. Check `results/summary.txt` for model performance
4. Review trained models in `models/` directory
