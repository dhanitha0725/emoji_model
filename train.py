# -*- coding: utf-8 -*-
"""
Emoji Sentiment Analysis - 3-Model Training Pipeline
Adapted from Google Colab notebook for local GPU training with CUDA
"""

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import emoji
import re
import os
import json
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# ============================================================
# GPU/DEVICE SETUP - Check if CUDA is available
# ============================================================

print("="*60)
print("GPU/DEVICE SETUP")
print("="*60)

if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
    print(f"✓ GPU Available: {torch.cuda.get_device_name(0)}")
    print(f"  - CUDA Version: {torch.version.cuda}")
    print(f"  - cuDNN Version: {torch.backends.cudnn.version()}")
    print(f"  - GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
else:
    DEVICE = torch.device('cpu')
    print("✗ GPU NOT available. Falling back to CPU.")
    print("  - Check NVIDIA drivers: https://www.nvidia.com/Download/driverDetails.aspx")
    print("  - Check CUDA Toolkit installation")
    print("  - Command to test: 'nvidia-smi'")

print(f"\nUsing device: {DEVICE}\n")

# ============================================================
# CONFIG - Set training parameters
# ============================================================

CONFIG = {
    'batch_size': 32,
    'num_epochs': 5,
    'learning_rate': 2e-4,
    'max_text_len': 128,
    'max_emoji_len': 20,
    'embed_dim': 64,
    'hidden_dim_text': 256,
    'hidden_dim_emoji': 128,
    'dropout': 0.3,
    'random_seed': 42,
    'test_split': 0.25,
    'val_split': 0.15
}

torch.manual_seed(CONFIG['random_seed'])
np.random.seed(CONFIG['random_seed'])

print("Configuration loaded:")
for key, val in CONFIG.items():
    print(f"  {key}: {val}")
print()

# ============================================================
# PATHS - Create directories for data and models
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
MODELS_DIR = os.path.join(SCRIPT_DIR, 'models')
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')

for directory in [DATA_DIR, MODELS_DIR, RESULTS_DIR]:
    os.makedirs(directory, exist_ok=True)
    print(f"✓ Directory ready: {directory}")

# Dataset paths (placeholders - ADD YOUR DATASETS HERE)
DATASET_PATH = os.path.join(DATA_DIR, 'dataset.csv')
NEW_TEST_PATH = os.path.join(DATA_DIR, 'test_dataset.csv')

print(f"\n📁 Dataset locations:")
print(f"  - Training data: {DATASET_PATH}")
print(f"  - Test data: {NEW_TEST_PATH}")
print()

# ============================================================
# DATA LOADING - Load and preprocess datasets
# ============================================================

def load_dataset(csv_path):
    """Load and clean dataset"""
    if not os.path.exists(csv_path):
        print(f"⚠️  ERROR: {csv_path} not found!")
        print(f"   Please add your CSV file with columns: 'text' (or 'comment') and 'label' (or 'sentiment')")
        return None
    
    try:
        df = pd.read_csv(csv_path, encoding='utf-8-sig', on_bad_lines='skip', engine='python', encoding_errors='replace')
        print(f"✓ Loaded {csv_path}: {len(df)} rows")
        
        # Handle column name variations
        if 'comment' in df.columns:
            df = df.rename(columns={'comment': 'text'})
        if 'sentiment' in df.columns:
            df = df.rename(columns={'sentiment': 'label'})
        
        # Map sentiment labels to numerical values
        sentiment_map = {'Negative': 0, 'Neutral': 1, 'Positive': 2}
        if 'label' in df.columns and df['label'].dtype == object:
            df['label'] = df['label'].str.strip().str.title().map(sentiment_map)
        
        # Clean data
        df = df.dropna(subset=['text', 'label'])
        df['label'] = df['label'].astype(int)
        df = df.drop_duplicates(subset=['text', 'label'])
        
        print(f"✓ Cleaned dataset: {len(df)} rows remaining")
        return df
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        return None


# ============================================================
# PREPROCESSING - Extract text, emojis, and combined features
# ============================================================

def extract_text_only(text):
    """Remove all emojis, keep only words"""
    cleaned = emoji.replace_emoji(str(text), replace='')
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned if cleaned else "[empty]"


def extract_emojis_only(text):
    """Extract only emojis, convert to text descriptions"""
    emoji_list = emoji.emoji_list(str(text))
    if not emoji_list:
        return "[no_emoji]"
    return ' '.join(emoji.demojize(e['emoji']) for e in emoji_list)


def extract_combined(text):
    """Keep original text with emojis"""
    return str(text)


def process_dataframe(df):
    """Apply preprocessing to all columns"""
    df['raw_text'] = df['text']
    df['text_only'] = df['text'].apply(extract_text_only)
    df['emoji_only'] = df['text'].apply(extract_emojis_only)
    df['combined'] = df['text'].apply(extract_combined)
    return df[['raw_text', 'text_only', 'emoji_only', 'combined', 'label']]


# ============================================================
# EMOJI VOCABULARY - Build from training data
# ============================================================

def build_emoji_vocab(train_df):
    """Create emoji vocabulary from training set"""
    all_emoji_tokens = []
    for text in train_df['emoji_only']:
        tokens = text.split()
        all_emoji_tokens.extend(tokens)
    
    token_counts = Counter(all_emoji_tokens)
    vocab_tokens = [tok for tok, cnt in token_counts.items() if cnt >= 2]
    
    emoji_vocab = {'[PAD]': 0, '[UNK]': 1}
    for i, tok in enumerate(vocab_tokens, start=2):
        emoji_vocab[tok] = i
    
    return emoji_vocab


# ============================================================
# PYTORCH DATASETS - Three pipelines
# ============================================================

from transformers import BertTokenizer

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')


class TextDataset(Dataset):
    """Pipeline A - Text only with BERT"""
    def __init__(self, df, max_len=128):
        self.texts = df['text_only'].tolist()
        self.labels = df['label'].tolist()
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        encoding = tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }


class EmojiDataset(Dataset):
    """Pipeline B - Emoji only with custom vocab"""
    def __init__(self, df, emoji_vocab, max_len=20):
        self.emojis = df['emoji_only'].tolist()
        self.labels = df['label'].tolist()
        self.emoji_vocab = emoji_vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def encode_emojis(self, emoji_str):
        tokens = emoji_str.split()[:self.max_len]
        indices = [self.emoji_vocab.get(t, 1) for t in tokens]
        indices += [0] * (self.max_len - len(indices))
        return torch.tensor(indices, dtype=torch.long)

    def __getitem__(self, idx):
        return {
            'emoji_ids': self.encode_emojis(self.emojis[idx]),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }


class CombinedDataset(Dataset):
    """Pipeline C - Text + Emojis combined"""
    def __init__(self, df, emoji_vocab):
        self.emoji_ds = EmojiDataset(df, emoji_vocab)
        self.text_ds = TextDataset(df)

    def __len__(self):
        return len(self.emoji_ds)

    def __getitem__(self, idx):
        text_item = self.text_ds[idx]
        emoji_item = self.emoji_ds[idx]
        return {
            'input_ids': text_item['input_ids'],
            'attention_mask': text_item['attention_mask'],
            'emoji_ids': emoji_item['emoji_ids'],
            'label': text_item['label']
        }


# ============================================================
# MODELS - Three neural network architectures
# ============================================================

from transformers import BertModel


class TextSentimentModel(nn.Module):
    """Pipeline A: BERT-based text classifier"""
    def __init__(self, hidden_dim=256, output_dim=3, dropout=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        for param in self.bert.parameters():
            param.requires_grad = False
        self.classifier = nn.Sequential(
            nn.Linear(768, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(outputs.last_hidden_state[:, 0, :])


class EmojiSentimentModel(nn.Module):
    """Pipeline B: LSTM-based emoji classifier"""
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, output_dim=3, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, emoji_ids):
        embedded = self.embedding(emoji_ids)
        _, (hidden, _) = self.lstm(embedded)
        hidden_cat = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.fc(self.dropout(hidden_cat))


class CombinedSentimentModel(nn.Module):
    """Pipeline C: Combined text + emoji classifier"""
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=256, output_dim=3, dropout=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        for param in self.bert.parameters():
            param.requires_grad = False
        self.text_fc = nn.Linear(768, 128)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, 64, batch_first=True, bidirectional=True)
        self.emoji_fc = nn.Linear(128, 128)
        self.combined = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, input_ids, attention_mask, emoji_ids):
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        text_feat = torch.relu(self.text_fc(bert_out.last_hidden_state[:, 0, :]))
        
        embedded = self.embedding(emoji_ids)
        _, (hidden, _) = self.lstm(embedded)
        emoji_feat = torch.relu(self.emoji_fc(torch.cat([hidden[-2], hidden[-1]], dim=1)))
        
        return self.combined(torch.cat([text_feat, emoji_feat], dim=1))


# ============================================================
# TRAINING & EVALUATION FUNCTIONS
# ============================================================

def train_epoch(model, loader, optimizer, criterion, pipeline='text'):
    """Train for one epoch"""
    model.train()
    total_loss, correct, total = 0, 0, 0

    for batch in loader:
        optimizer.zero_grad()
        labels = batch['label'].to(DEVICE)

        if pipeline == 'text':
            outputs = model(
                batch['input_ids'].to(DEVICE),
                batch['attention_mask'].to(DEVICE)
            )
        elif pipeline == 'emoji':
            outputs = model(batch['emoji_ids'].to(DEVICE))
        else:  # combined
            outputs = model(
                batch['input_ids'].to(DEVICE),
                batch['attention_mask'].to(DEVICE),
                batch['emoji_ids'].to(DEVICE)
            )

        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total


def evaluate(model, loader, pipeline='text'):
    """Evaluate model on validation/test set"""
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in loader:
            labels = batch['label'].to(DEVICE)

            if pipeline == 'text':
                outputs = model(
                    batch['input_ids'].to(DEVICE),
                    batch['attention_mask'].to(DEVICE)
                )
            elif pipeline == 'emoji':
                outputs = model(batch['emoji_ids'].to(DEVICE))
            else:
                outputs = model(
                    batch['input_ids'].to(DEVICE),
                    batch['attention_mask'].to(DEVICE),
                    batch['emoji_ids'].to(DEVICE)
                )

            loss = criterion(outputs, labels)
            total_loss += loss.item()

            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    avg_loss = total_loss / len(loader)
    return acc, f1, avg_loss, all_preds, all_labels


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def main():
    print("\n" + "="*60)
    print("STARTING TRAINING PIPELINE")
    print("="*60 + "\n")

    # 1. Load and preprocess data
    print("Step 1: Loading dataset...")
    df_raw = load_dataset(DATASET_PATH)
    
    if df_raw is None:
        print("✗ Training cancelled: No dataset found.")
        return

    # 2. Split data
    print("\nStep 2: Splitting data...")
    train_val, test_df = train_test_split(
        df_raw, 
        test_size=CONFIG['test_split'], 
        random_state=CONFIG['random_seed'],
        stratify=df_raw['label']
    )
    val_relative_size = CONFIG['val_split'] / (1 - CONFIG['test_split'])
    train_df, val_df = train_test_split(
        train_val,
        test_size=val_relative_size,
        random_state=CONFIG['random_seed'],
        stratify=train_val['label']
    )
    print(f"✓ Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # 3. Preprocess
    print("\nStep 3: Preprocessing data...")
    train_df = process_dataframe(train_df.copy())
    val_df = process_dataframe(val_df.copy())
    test_df = process_dataframe(test_df.copy())
    print("✓ Data preprocessed")

    # 4. Build emoji vocabulary
    print("\nStep 4: Building emoji vocabulary...")
    emoji_vocab = build_emoji_vocab(train_df)
    print(f"✓ Emoji vocab size: {len(emoji_vocab)}")

    # 5. Create dataloaders
    print("\nStep 5: Creating data loaders...")
    train_text_loader = DataLoader(TextDataset(train_df, CONFIG['max_text_len']), 
                                   batch_size=CONFIG['batch_size'], shuffle=True)
    val_text_loader = DataLoader(TextDataset(val_df, CONFIG['max_text_len']), 
                                 batch_size=CONFIG['batch_size'])
    test_text_loader = DataLoader(TextDataset(test_df, CONFIG['max_text_len']), 
                                  batch_size=CONFIG['batch_size'])

    train_emoji_loader = DataLoader(EmojiDataset(train_df, emoji_vocab, CONFIG['max_emoji_len']), 
                                    batch_size=CONFIG['batch_size'], shuffle=True)
    val_emoji_loader = DataLoader(EmojiDataset(val_df, emoji_vocab, CONFIG['max_emoji_len']), 
                                  batch_size=CONFIG['batch_size'])
    test_emoji_loader = DataLoader(EmojiDataset(test_df, emoji_vocab, CONFIG['max_emoji_len']), 
                                   batch_size=CONFIG['batch_size'])

    train_comb_loader = DataLoader(CombinedDataset(train_df, emoji_vocab), 
                                   batch_size=CONFIG['batch_size'], shuffle=True)
    val_comb_loader = DataLoader(CombinedDataset(val_df, emoji_vocab), 
                                 batch_size=CONFIG['batch_size'])
    test_comb_loader = DataLoader(CombinedDataset(test_df, emoji_vocab), 
                                  batch_size=CONFIG['batch_size'])

    print(f"✓ Created data loaders (batch_size={CONFIG['batch_size']})")

    # 6. Initialize models
    print("\nStep 6: Initializing models on", DEVICE)
    text_model = TextSentimentModel(hidden_dim=CONFIG['hidden_dim_text'], dropout=CONFIG['dropout']).to(DEVICE)
    emoji_model = EmojiSentimentModel(len(emoji_vocab), embed_dim=CONFIG['embed_dim'], 
                                      hidden_dim=CONFIG['hidden_dim_emoji'], dropout=CONFIG['dropout']).to(DEVICE)
    comb_model = CombinedSentimentModel(len(emoji_vocab), embed_dim=CONFIG['embed_dim'], 
                                        hidden_dim=CONFIG['hidden_dim_text'], dropout=CONFIG['dropout']).to(DEVICE)
    print("✓ Models initialized")

    # 7. Training loop
    print("\nStep 7: Training models...\n")

    criterion = nn.CrossEntropyLoss()
    results = {}
    
    pipeline_configs = [
        ('text', text_model, train_text_loader, val_text_loader),
        ('emoji', emoji_model, train_emoji_loader, val_emoji_loader),
        ('combined', comb_model, train_comb_loader, val_comb_loader),
    ]

    for pipeline, model, train_loader, val_loader in pipeline_configs:
        print(f"\n{'='*50}")
        print(f"Training Pipeline: {pipeline.upper()}")
        print(f"{'='*50}")

        optimizer = Adam(model.parameters(), lr=CONFIG['learning_rate'])
        best_val_f1 = 0
        train_losses = []
        val_losses = []

        for epoch in range(CONFIG['num_epochs']):
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, pipeline)
            val_acc, val_f1, val_loss, _, _ = evaluate(model, val_loader, pipeline)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            print(f"Epoch {epoch+1}/{CONFIG['num_epochs']} | "
                  f"Loss: {train_loss:.4f} | "
                  f"Train Acc: {train_acc:.4f} | "
                  f"Val Acc: {val_acc:.4f} | "
                  f"Val F1: {val_f1:.4f}")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                model_path = os.path.join(MODELS_DIR, f'best_{pipeline}_model.pth')
                torch.save(model.state_dict(), model_path)
                print(f"  ✓ New best model saved (F1={val_f1:.4f})")

        results[pipeline] = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'best_val_f1': best_val_f1
        }

    # 8. Test models
    print("\n" + "="*60)
    print("TESTING MODELS")
    print("="*60)

    CLASS_NAMES = ['Negative', 'Neutral', 'Positive']
    final_results = {}

    for pipeline, model, test_loader in [
        ('text', text_model, test_text_loader),
        ('emoji', emoji_model, test_emoji_loader),
        ('combined', comb_model, test_comb_loader),
    ]:
        try:
            model_path = os.path.join(MODELS_DIR, f'best_{pipeline}_model.pth')
            model.load_state_dict(torch.load(model_path, map_location=DEVICE))

            acc, f1, _, preds, labels = evaluate(model, test_loader, pipeline)
            final_results[pipeline] = {
                'accuracy': acc,
                'f1': f1,
                'preds': preds,
                'labels': labels
            }

            print(f"\n{pipeline.upper()} Pipeline - Test Results:")
            print(f"  Accuracy: {acc:.4f}")
            print(f"  F1 Score: {f1:.4f}")
            print(classification_report(labels, preds, target_names=CLASS_NAMES))
        except Exception as e:
            print(f"✗ Error testing {pipeline} model: {e}")

    # 9. Save results
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)

    # Summary table
    if final_results:
        summary_path = os.path.join(RESULTS_DIR, 'summary.txt')
        with open(summary_path, 'w') as f:
            f.write("="*55 + "\n")
            f.write("FINAL RESEARCH RESULTS SUMMARY\n")
            f.write("="*55 + "\n")
            f.write(f"{'Pipeline':<12} {'Accuracy':>10} {'F1 Score':>10}\n")
            f.write("-"*55 + "\n")

            best_f1 = max(final_results[p]['f1'] for p in final_results)
            for p in final_results:
                acc = final_results[p]['accuracy']
                f1_val = final_results[p]['f1']
                tag = " <-- BEST" if f1_val == best_f1 else ""
                f.write(f"{p:<12} {acc:>10.4f} {f1_val:>10.4f}{tag}\n")
            f.write("="*55 + "\n")

        print(f"✓ Summary saved: {summary_path}")

    # Save config
    config_path = os.path.join(RESULTS_DIR, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(CONFIG, f, indent=2)
    print(f"✓ Config saved: {config_path}")

    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"\nResults saved to: {RESULTS_DIR}")
    print(f"Models saved to: {MODELS_DIR}")


if __name__ == '__main__':
    main()
