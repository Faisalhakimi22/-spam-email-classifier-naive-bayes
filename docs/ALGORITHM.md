# Naive Bayes Algorithm - Deep Dive

## 📊 Mathematical Foundation

### Bayes' Theorem

The core of our classifier is Bayes' theorem:

```
P(Class|Document) = P(Document|Class) × P(Class) / P(Document)
```

For spam classification:

```
P(Spam|Email) = P(Email|Spam) × P(Spam) / P(Email)
P(Ham|Email) = P(Email|Ham) × P(Ham) / P(Email)
```

Since P(Email) is constant for both classes, we only need to compare:

```
P(Email|Spam) × P(Spam)  vs  P(Email|Ham) × P(Ham)
```

### Multinomial Naive Bayes

We use the **multinomial** variant which models word counts:

```
P(Email|Class) = P(w1, w2, ..., wn|Class)
```

With the "naive" independence assumption:

```
P(Email|Class) = P(w1|Class) × P(w2|Class) × ... × P(wn|Class)
```

## 🔢 Implementation Details

### 1. Training Phase

#### Step 1: Build Vocabulary

```python
vocabulary = set()
for email in training_emails:
    words = tokenize(email)
    vocabulary.update(words)
```

**Result**: Set of all unique words across all emails

#### Step 2: Calculate Class Priors

```python
P(spam) = count(spam_emails) / total_emails
P(ham) = count(ham_emails) / total_emails
```

**Example with our dataset:**
- Total emails: 5,171
- Spam: 1,499 → P(spam) = 0.29
- Ham: 3,672 → P(ham) = 0.71

#### Step 3: Calculate Word Frequencies

For each class, count word occurrences:

```python
word_counts[class][word] = frequency
total_words[class] = sum of all word counts
```

#### Step 4: Calculate Conditional Probabilities with Laplace Smoothing

```python
P(word|class) = (count(word, class) + α) / (total_words[class] + α × |vocabulary|)
```

Where:
- `count(word, class)` = how many times word appears in class
- `total_words[class]` = total word count in class
- `|vocabulary|` = vocabulary size
- `α` = smoothing parameter (default: 1.0)

**Why smoothing?**
Without smoothing, if a word never appears in training data for a class:
```
P(word|class) = 0  →  P(email|class) = 0  (entire probability becomes 0!)
```

With Laplace smoothing (α=1.0):
```
P(word|class) = 1 / (total_words + |vocabulary|)  (small but non-zero)
```

### 2. Classification Phase

#### Step 1: Tokenize New Email

```python
words = tokenize(new_email)
# Example: ["win", "free", "money", "now"]
```

#### Step 2: Calculate Log Probabilities

Use **log probabilities** to avoid numerical underflow:

```python
log P(spam|email) = log P(spam) + Σ log P(word|spam)
log P(ham|email) = log P(ham) + Σ log P(word|ham)
```

**Why log probabilities?**

Multiplying many small probabilities (e.g., 0.001 × 0.002 × ...) causes underflow.

With logs:
```
log(a × b) = log(a) + log(b)  (addition is stable)
```

#### Step 3: Predict Class

```python
predicted_class = argmax(log P(class|email))
```

The class with the highest log probability wins!

#### Step 4: Convert to Probabilities

Using the **log-sum-exp trick** for numerical stability:

```python
# Log probabilities
log_p_spam = -5.2
log_p_ham = -7.8

# Find max
max_log_p = max(log_p_spam, log_p_ham) = -5.2

# Subtract max before exp
exp_spam = exp(log_p_spam - max_log_p) = exp(0) = 1.0
exp_ham = exp(log_p_ham - max_log_p) = exp(-2.6) = 0.074

# Normalize
total = exp_spam + exp_ham = 1.074
P(spam) = 1.0 / 1.074 = 0.931 (93.1%)
P(ham) = 0.074 / 1.074 = 0.069 (6.9%)
```

## 🎯 Example Walkthrough

### Training Example

**Training Data:**
- Spam: ["win free money", "click here now"]
- Ham: ["meeting at 3pm", "project deadline tomorrow"]

**Step 1: Build Vocabulary**
```
vocabulary = {win, free, money, click, here, now, meeting, at, 3pm, project, deadline, tomorrow}
vocab_size = 12
```

**Step 2: Class Priors**
```
P(spam) = 2/4 = 0.5
P(ham) = 2/4 = 0.5
```

**Step 3: Word Counts**
```
spam: {win:1, free:1, money:1, click:1, here:1, now:1}
ham: {meeting:1, at:1, 3pm:1, project:1, deadline:1, tomorrow:1}
total_words[spam] = 6
total_words[ham] = 6
```

**Step 4: Conditional Probabilities (α=1.0)**
```
P(win|spam) = (1+1) / (6 + 1×12) = 2/18 = 0.111
P(win|ham) = (0+1) / (6 + 1×12) = 1/18 = 0.056
```

### Classification Example

**New Email:** "win money now"

**Words:** ["win", "money", "now"]

**Calculate Log Probabilities:**
```
log P(spam|email) = log(0.5) + log(0.111) + log(0.111) + log(0.111)
                  = -0.693 + (-2.197) + (-2.197) + (-2.197)
                  = -7.284

log P(ham|email) = log(0.5) + log(0.056) + log(0.056) + log(0.056)
                 = -0.693 + (-2.890) + (-2.890) + (-2.890)
                 = -9.363
```

**Prediction:**
```
log P(spam|email) = -7.284 > log P(ham|email) = -9.363
→ Predicted class: SPAM ✅
```

## 🔍 Feature Analysis

### Top Contributing Words

For each word in the email, we calculate its contribution to the final decision:

```python
contribution = |log P(word|spam) - log P(word|ham)|
```

High contribution means the word strongly indicates one class over the other.

**Example:**
- "free" appears often in spam, rarely in ham
  ```
  P(free|spam) = 0.05
  P(free|ham) = 0.001
  contribution = |log(0.05) - log(0.001)| = 3.91 (high!)
  ```

- "meeting" appears often in ham, rarely in spam
  ```
  P(meeting|spam) = 0.001
  P(meeting|ham) = 0.04
  contribution = |log(0.001) - log(0.04)| = 3.69 (high!)
  ```

## 📈 Performance Characteristics

### Time Complexity

**Training:**
- Vocabulary building: O(n × m) where n = documents, m = avg words/doc
- Probability calculation: O(|V|) where |V| = vocabulary size
- **Total:** O(n × m + |V|)

**Prediction:**
- Tokenization: O(m)
- Probability calculation: O(m)
- **Total:** O(m) per document

### Space Complexity

- Vocabulary: O(|V|)
- Word probabilities: O(|V| × |C|) where |C| = number of classes
- **Total:** O(|V| × |C|)

**Our Dataset:**
- |V| ≈ 12,000 words
- |C| = 2 classes (spam, ham)
- Memory: ~12,000 × 2 = 24,000 probability values

## 🎓 Why "Naive"?

The algorithm assumes **conditional independence** of features:

```
P(w1, w2|class) = P(w1|class) × P(w2|class)
```

This is "naive" because in reality, words are often correlated:
- "free" and "money" often appear together
- "meeting" and "tomorrow" often appear together

**But it works!** Despite the naive assumption, Naive Bayes performs remarkably well in practice, especially for text classification.

## 🚀 Advantages

1. **Simple**: Easy to understand and implement
2. **Fast**: Linear time complexity for both training and prediction
3. **Scalable**: Works well with large vocabularies and datasets
4. **Probabilistic**: Provides confidence scores, not just labels
5. **Few Parameters**: Only smoothing parameter α to tune
6. **Good with Limited Data**: Performs well even with small training sets

## ⚠️ Limitations

1. **Independence Assumption**: Ignores word correlations
2. **Zero Frequency**: Needs smoothing for unseen words
3. **Feature Engineering**: Sensitive to preprocessing choices
4. **Continuous Features**: Better suited for discrete/categorical data

## 📚 Further Reading

- [Naive Bayes Classifier - Wikipedia](https://en.wikipedia.org/wiki/Naive_Bayes_classifier)
- [Text Classification with Naive Bayes](https://web.stanford.edu/~jurafsky/slp3/)
- [A Practical Explanation of Naive Bayes](https://towardsdatascience.com/naive-bayes-classifier-81d512f50a7c)

---

**Last Updated**: January 2025
