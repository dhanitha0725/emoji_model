# DeepLearningExpert Custom Agent Guide

## What This Agent Does

The **DeepLearningExpert** agent is a specialized AI assistant trained specifically for this emoji sentiment analysis research project. It understands:

- ✅ Your 3-pipeline architecture (Text, Emoji, Combined)
- ✅ Model evaluation metrics and what they mean
- ✅ Deep learning best practices for neural networks
- ✅ How to interpret results and provide insights
- ✅ Hyperparameter optimization strategies

## When to Use This Agent

### 📊 After Training - Result Analysis

```
"Analyze the training results and tell me which model performed best"
"Why is the text model better than the emoji model?"
"What do these F1 scores mean for our research?"
```

### 🔧 During Development - Architecture Help

```
"Should I increase the number of epochs?"
"How can I improve the combined model?"
"What batch size should I use?"
```

### 📈 Understanding Model Behavior

```
"Why does the combined model work better than individual models?"
"What is the emoji-only model learning?"
"Can you explain the confusion matrix patterns?"
```

### 🎯 Research Planning

```
"What should we test next?"
"Is our approach following deep learning best practices?"
"What's missing from our experiment?"
```

## How to Use in VS Code

### Method 1: Chat Command

1. Open VS Code Chat (Cmd+Shift+P → "Chat: Open")
2. Start your message with: `@DeepLearningExpert`
3. Ask your question

Example:

```
@DeepLearningExpert Analyze the training results from our last run and tell me:
1. Which pipeline performed best?
2. Why do you think it performed better?
3. What should we try next?
```

### Method 2: Copilot CLI

```bash
copilot ask "@DeepLearningExpert what improvements would help our emoji model?"
```

## Example Conversations

### Example 1: Result Analysis

```
You: @DeepLearningExpert Here are our test results:
     Text Model: Accuracy 0.785, F1 0.782
     Emoji Model: Accuracy 0.692, F1 0.689
     Combined Model: Accuracy 0.812, F1 0.810

     Which is best and why?

Agent: The Combined Model is clearly the winner with the highest accuracy
and F1 score. This makes sense because:
1. Text carries semantic meaning (words express sentiment)
2. Emojis carry emotional signals (😍 clearly positive, 😠 clearly negative)
3. Together they provide complementary information
4. The BERT+LSTM fusion captures both modalities

Next steps: Increase training epochs to 10-15 to see if you can push
combined model above 0.82 F1.
```

### Example 2: Model Improvement

```
You: @DeepLearningExpert The emoji-only model is underperforming.
     How can I improve it?

Agent: The emoji model underperforms because:
1. Emojis are sparse (many tweets have few emojis)
2. Emoji meaning can be context-dependent
3. LSTM needs more data to learn patterns

Recommendations:
1. Increase training epochs (5→10)
2. Reduce dropout (0.3→0.2) to allow more learning
3. Increase LSTM hidden_dim (128→256)
4. Consider using pre-trained emoji embeddings
5. Collect more emoji-rich data
```

### Example 3: Best Practices Check

```
You: @DeepLearningExpert Is our training approach following
     deep learning best practices?

Agent: Overall good! Here's the checklist:
✅ Train/val/test split (correct 60/15/25 split)
✅ GPU acceleration enabled
✅ Early stopping (saving best models by F1)
✅ Data preprocessing (handling emojis correctly)

⚠️ Areas to improve:
- Consider adding learning rate scheduling
- No data augmentation (could help small datasets)
- Could validate on validation set more frequently

📚 Recommendations:
- Implement cosine annealing for learning rate
- Try random emoji replacements for augmentation
```

## Key Insights This Agent Provides

### Performance Interpretation

- "Is 0.78 F1 good?" → Yes, that's solid for sentiment analysis
- "Why is one model better?" → Analyzes which information matters more
- "Are we overfitting?" → Reviews loss curves and metrics

### Architecture Insights

- "How does fusion work?" → Explains BERT+LSTM combination
- "Why freeze BERT?" → Transfer learning efficiency
- "Should I use attention?" → Architectural recommendations

### Data Insights

- "Is our dataset balanced?" → Class distribution analysis
- "What causes errors?" → Pattern analysis in confusion matrix
- "Do we need more data?" → Data requirements assessment

### Research Direction

- "What's next?" → Proposes follow-up experiments
- "Is this production-ready?" → Honest assessment of model quality
- "How do we validate results?" → Statistical significance testing

## Tips for Better Results

### Be Specific

❌ "The model is bad"
✅ "The model achieves 0.65 F1 on test data, with many false positives for 'Neutral' class"

### Provide Context

❌ "Why is accuracy low?"
✅ "Accuracy is 0.78, but the emoji model is 0.69. Why is emoji model underperforming?"

### Include Data

❌ "Analyze the results"
✅ "Here are the results: [paste metrics]. What does this mean for our research?"

### Ask for Multiple Perspectives

❌ "Is the model good?"
✅ "Is the model production-ready? What are its strengths and weaknesses?"

## What This Agent Knows About Your Project

### Architecture Details

- **Text Pipeline:** BERT (768-dim) → Linear(256) → ReLU → Linear(3)
- **Emoji Pipeline:** Custom Vocab → Embedding(64) → BiLSTM(128) → Linear(3)
- **Combined:** BERT feat(128) + LSTM feat(128) → Linear(256) → Linear(3)

### Training Setup

- **Optimizer:** Adam with lr=2e-4
- **Loss:** CrossEntropyLoss
- **Batch Size:** 32
- **Epochs:** 5 (configurable)
- **GPU:** NVIDIA RTX 4060 (8.59 GB)

### Evaluation Metrics

- Accuracy
- Weighted F1 Score
- Per-class Precision/Recall
- Confusion Matrix
- Training/Validation Loss Curves

### Data Format

- Input: Tweets/comments with text and emojis
- Output: 3-class sentiment (Negative, Neutral, Positive)
- Preprocessing: Text extraction, emoji demojizing, BERT tokenization

## Common Questions

**Q: When should I use the agent vs just looking at metrics?**
A: Use the agent when you need interpretation, recommendations, or understanding WHY something is happening. Metrics are what, agent is why.

**Q: Can the agent modify my code?**
A: The agent can suggest code changes and explain them, but you should review and test changes.

**Q: Does it know my specific dataset?**
A: No, but you can paste results, metrics, and description and it will analyze them in context of your project.

**Q: Can I use it for other projects?**
A: You can mention other projects, but this agent is optimized for emoji sentiment analysis with the 3-pipeline approach.

---

**Remember:** This agent is your research assistant. Use it to validate ideas, understand results, and improve your models! 🚀
