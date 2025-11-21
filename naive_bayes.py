import numpy as np
from collections import Counter, defaultdict
import re

class NaiveBayesClassifier:
    """
    A simple Naive Bayes classifier for text classification.
    Implements multinomial Naive Bayes with Laplace smoothing.
    """
    
    def __init__(self, alpha=1.0):
        """
        Initialize the Naive Bayes classifier.
        
        Args:
            alpha: Laplace smoothing parameter (default: 1.0)
        """
        self.alpha = alpha
        self.vocabulary = set()
        self.word_counts = defaultdict(lambda: defaultdict(int))
        self.class_counts = Counter()
        self.class_priors = {}
        self.word_probs = defaultdict(lambda: defaultdict(float))
        self.total_words_per_class = defaultdict(int)
        self.is_fitted = False
    
    def fit(self, X, y):
        """
        Train the Naive Bayes classifier.
        
        Args:
            X: List of text documents (emails)
            y: List of class labels (spam/ham)
        """
        # Build vocabulary
        for text in X:
            words = self._tokenize(text)
            self.vocabulary.update(words)
        
        # Count words per class
        for text, label in zip(X, y):
            words = self._tokenize(text)
            self.class_counts[label] += 1
            
            for word in words:
                self.word_counts[label][word] += 1
                self.total_words_per_class[label] += 1
        
        # Calculate class priors
        total_docs = len(y)
        for label in self.class_counts:
            self.class_priors[label] = self.class_counts[label] / total_docs
        
        # Calculate word probabilities with Laplace smoothing
        vocab_size = len(self.vocabulary)
        for label in self.class_counts:
            total_words = self.total_words_per_class[label]
            for word in self.vocabulary:
                count = self.word_counts[label][word]
                # Laplace smoothing: (count + alpha) / (total + alpha * vocab_size)
                self.word_probs[label][word] = (count + self.alpha) / (
                    total_words + self.alpha * vocab_size
                )
        
        self.is_fitted = True
    
    def predict(self, X):
        """
        Predict class labels for given texts.
        
        Args:
            X: List of text documents
            
        Returns:
            List of predicted class labels
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before prediction!")
        
        predictions = []
        for text in X:
            words = self._tokenize(text)
            scores = {}
            
            # Calculate log probabilities for each class
            for label in self.class_priors:
                # Use log probabilities to avoid underflow
                log_prob = np.log(self.class_priors[label])
                
                for word in words:
                    if word in self.vocabulary:
                        log_prob += np.log(self.word_probs[label][word])
                
                scores[label] = log_prob
            
            # Predict class with highest probability
            predicted_label = max(scores, key=scores.get)
            predictions.append(predicted_label)
        
        return predictions
    
    def predict_proba(self, X):
        """
        Predict class probabilities for given texts.
        
        Args:
            X: List of text documents
            
        Returns:
            List of dictionaries with class probabilities
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before prediction!")
        
        probabilities = []
        for text in X:
            words = self._tokenize(text)
            scores = {}
            
            # Calculate log probabilities
            for label in self.class_priors:
                log_prob = np.log(self.class_priors[label])
                
                for word in words:
                    if word in self.vocabulary:
                        log_prob += np.log(self.word_probs[label][word])
                
                scores[label] = log_prob
            
            # Convert log probabilities to probabilities using log-sum-exp trick
            max_score = max(scores.values())
            exp_scores = {label: np.exp(score - max_score) for label, score in scores.items()}
            total = sum(exp_scores.values())
            
            prob_dict = {label: exp_scores[label] / total for label in scores}
            probabilities.append(prob_dict)
        
        return probabilities
    
    def get_top_features(self, text, top_n=10):
        """
        Get top contributing words for classification.
        
        Args:
            text: Input text
            top_n: Number of top features to return
            
        Returns:
            List of tuples (word, spam_score, ham_score)
        """
        if not self.is_fitted:
            return []
        
        words = self._tokenize(text)
        feature_scores = []
        
        for word in set(words):  # Unique words only
            if word in self.vocabulary:
                spam_score = self.word_probs.get('spam', {}).get(word, 0)
                ham_score = self.word_probs.get('ham', {}).get(word, 0)
                
                # Calculate contribution (log ratio)
                if spam_score > 0 and ham_score > 0:
                    contribution = abs(np.log(spam_score) - np.log(ham_score))
                    feature_scores.append((word, spam_score, ham_score, contribution))
        
        # Sort by contribution and return top N
        feature_scores.sort(key=lambda x: x[3], reverse=True)
        return [(word, f"{spam:.4f}", f"{ham:.4f}") 
                for word, spam, ham, _ in feature_scores[:top_n]]
    
    def _tokenize(self, text):
        """
        Tokenize text into words.
        
        Args:
            text: Input text string
            
        Returns:
            List of lowercase words
        """
        # Convert to lowercase and split by whitespace/punctuation
        words = re.findall(r'\b\w+\b', text.lower())
        return words

