# 📧 Spam Email Classifier - Naive Bayes Project

A simple, productive, and easy-to-use Naive Bayes classification system for spam email detection, built with Streamlit.

## 🎯 Features

- **Simple Naive Bayes Implementation**: Clean, easy-to-understand code
- **Interactive Streamlit UI**: Beautiful and user-friendly interface
- **Real-time Classification**: Classify emails instantly
- **Probability Visualization**: See confidence scores and feature contributions
- **Real Kaggle Dataset**: 5,000+ real spam/ham emails from Kaggle
- **Sample Dataset**: Built-in small dataset for quick testing
- **Automatic Dataset Download**: Downloads dataset automatically via kagglehub
- **Educational**: Great for learning Naive Bayes algorithm

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Application

```bash
streamlit run app.py
```

The app will open in your default web browser at `http://localhost:8501`

## 📖 How to Use

1. **Choose Dataset**: 
   - Select "Kaggle Dataset (Real)" for 5,000+ real emails (recommended)
   - Or select "Sample Dataset" for quick testing with 35 examples
2. **Load Dataset**: Click "📊 Load Dataset" in the sidebar
   - First time: The Kaggle dataset will be automatically downloaded
   - Subsequent times: Uses cached dataset for faster loading
3. **Train Classifier**: Click "🚀 Train Classifier" to train the model
4. **Classify Emails**: 
   - Go to the "🔍 Classify Email" tab
   - Paste or type an email in the text area
   - Click "🔍 Classify" to see results with probability scores

## 🏗️ Project Structure

```
.
├── app.py                 # Main Streamlit application
├── naive_bayes.py         # Naive Bayes classifier implementation
├── data_utils.py          # Data loading and preprocessing utilities
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore file
└── README.md             # This file
```

## 📦 Dataset Information

### Kaggle Dataset (Default)
- **Source**: [venky73/spam-mails-dataset](https://www.kaggle.com/datasets/venky73/spam-mails-dataset) on Kaggle
- **Total Emails**: 5,171 emails
- **Ham (Legitimate)**: 3,672 emails
- **Spam**: 1,499 emails
- **Format**: CSV with 'text' and 'label' columns
- **Auto-download**: Automatically downloads on first use via `kagglehub`

### Sample Dataset
- **Total Emails**: 35 emails (15 spam + 20 ham)
- **Purpose**: Quick testing and demonstration
- **Built-in**: No download required

## 🔬 How Naive Bayes Works

1. **Training Phase**:
   - Builds vocabulary from training emails
   - Calculates word frequencies for spam and ham classes
   - Computes prior probabilities (P(spam), P(ham))
   - Estimates conditional probabilities P(word|class) with Laplace smoothing

2. **Classification Phase**:
   - Tokenizes input email
   - Calculates posterior probabilities using Bayes' theorem
   - Predicts class with highest probability
   - Returns probability scores for both classes

## 📊 Features

- **Multinomial Naive Bayes**: Handles word counts and frequencies
- **Laplace Smoothing**: Prevents zero probability issues
- **Log Probabilities**: Avoids numerical underflow
- **Feature Analysis**: Shows top contributing words

## 🛠️ Customization

### Add Your Own Data

Modify `data_utils.py` to load your own dataset:

```python
def load_your_data():
    # Your data loading logic
    # Expected format: list of texts and list of labels ('spam' or 'ham')
    X_train, y_train = ...
    return X_train, y_train, X_test, y_test
```

### Manual Dataset Download

If automatic download fails, manually download the dataset:

```python
import kagglehub

# Download dataset
path = kagglehub.dataset_download("venky73/spam-mails-dataset")
print("Dataset path:", path)
```

### Adjust Smoothing Parameter

In `app.py`, modify the classifier initialization:

```python
classifier = NaiveBayesClassifier(alpha=1.0)  # Change alpha value
# Higher alpha = more smoothing (good for small datasets)
# Lower alpha = less smoothing (good for large datasets)
```

## 📝 Example Usage

### Using the Streamlit App

1. Run `streamlit run app.py`
2. Select dataset and train the model
3. Use the interactive UI to classify emails

### Programmatic Usage

```python
from naive_bayes import NaiveBayesClassifier
from data_utils import load_kaggle_dataset, preprocess_text

# Load real dataset
X_train, y_train, X_test, y_test = load_kaggle_dataset()

# Initialize and train
classifier = NaiveBayesClassifier()
classifier.fit(X_train, y_train)

# Evaluate on test set
predictions = classifier.predict(X_test)
accuracy = (predictions == y_test).mean()
print(f"Test Accuracy: {accuracy:.2%}")

# Classify new email
email = "Win a free iPhone! Click now!"
processed = preprocess_text(email)
prediction = classifier.predict([processed])
probabilities = classifier.predict_proba([processed])
print(f"Prediction: {prediction[0]}")
print(f"Probabilities: {probabilities[0]}")
```

## 🌐 Deployment

### Deploy to Streamlit Cloud

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repository
4. Deploy!
5. **Note**: The app will automatically download the Kaggle dataset on first use

### Local Deployment

```bash
streamlit run app.py --server.port 8501
```

### Production Considerations

- The Kaggle dataset is cached locally after first download
- For production, consider pre-downloading the dataset
- Dataset size: ~5.5 MB (compressed)

## 📚 Learning Resources

- **Naive Bayes Algorithm**: Probabilistic classifier based on Bayes' theorem
- **Text Classification**: Common NLP task for email filtering
- **Streamlit**: Python framework for building web apps
- **Kaggle Datasets**: [venky73/spam-mails-dataset](https://www.kaggle.com/datasets/venky73/spam-mails-dataset)

## ⚡ Performance

With the Kaggle dataset (5,171 emails):
- **Training Time**: ~1-2 seconds
- **Classification Time**: < 0.1 seconds per email
- **Typical Accuracy**: 95-98% on test set
- **Vocabulary Size**: ~10,000-15,000 unique words

## 🔧 Requirements

- Python 3.8+
- Streamlit 1.28+
- Pandas 2.0+
- NumPy 1.24+
- Kagglehub 0.3+ (for dataset download)

## 🤝 Contributing

Feel free to fork, modify, and improve this project!

## 📄 License

This project is open source and available for educational purposes.

## 🐛 Troubleshooting

### Dataset Download Issues

If the Kaggle dataset fails to download:
1. Check your internet connection
2. Verify kagglehub is installed: `pip install kagglehub`
3. Try manual download (see Customization section)
4. Use the sample dataset as fallback

### Import Errors

If you see import errors:
```bash
pip install -r requirements.txt
```

### Streamlit Not Starting

Make sure Streamlit is installed:
```bash
pip install streamlit
streamlit --version
```

---

**Built with ❤️ using Streamlit, Python, and Kaggle Datasets**

