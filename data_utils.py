import numpy as np
import re
import pandas as pd
import os
import kagglehub

def preprocess_text(text):
    """
    Preprocess text for classification.
    
    Args:
        text: Raw text string
        
    Returns:
        Preprocessed text string
    """
    if not text:
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text

def load_sample_data():
    """
    Load sample spam/ham email dataset.
    
    Returns:
        X_train, y_train, X_test, y_test
    """
    # Sample spam emails
    spam_emails = [
        "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only.",
        "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010 T&C www.dbuk.net LCCLTD POBOX 4403LDNW1A7RW18",
        "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate). T&C's apply 08452810075over18's",
        "You have been selected for a free iPhone! Click here now to claim your prize. Limited time offer!",
        "Congratulations! You've won $1000 cash prize. Reply with your bank details to claim immediately.",
        "URGENT: Your account will be suspended. Verify your identity now by clicking this link.",
        "Make money fast! Work from home and earn $5000 per week. No experience needed. Start today!",
        "Free gift card worth $500! Click here to redeem. Offer expires in 24 hours.",
        "You have 1 new voicemail. Call 09058094597 to listen. Premium rate applies.",
        "Exclusive offer: Get 50% off all products. Use code SAVE50 at checkout. Shop now!",
        "Your package delivery failed. Click here to reschedule: http://fake-link.com/delivery",
        "Bank alert: Unusual activity detected. Verify your account: http://fake-bank.com/verify",
        "You've inherited $1,000,000! Contact lawyer immediately: lawyer@fake.com",
        "Limited time: Buy now and get 3 months free! Act fast before offer ends.",
        "Your subscription expires tomorrow. Renew now to avoid service interruption.",
    ]
    
    # Sample ham (legitimate) emails
    ham_emails = [
        "Hey, are we still meeting for lunch tomorrow? Let me know what time works for you.",
        "Thanks for the report. I'll review it and get back to you by end of day.",
        "Can you send me the meeting notes from yesterday? I need them for the presentation.",
        "The project deadline has been moved to next Friday. Please update your schedule accordingly.",
        "I'll be out of office next week. For urgent matters, please contact Sarah at extension 1234.",
        "Great job on the presentation today! The client was very impressed with your work.",
        "Don't forget about the team meeting at 3 PM in the conference room.",
        "I've attached the budget proposal for your review. Let me know if you have any questions.",
        "Happy birthday! Hope you have a wonderful day filled with joy and celebration.",
        "The quarterly report is ready. I've shared it in the shared drive for your review.",
        "Can we reschedule our call to tomorrow afternoon? Something urgent came up.",
        "Thanks for your help with the project. I really appreciate your support.",
        "I'll send you the updated schedule by end of day. Please check your email.",
        "The conference room is booked for our meeting. See you there at 2 PM.",
        "Please review the attached document and provide your feedback by Friday.",
        "I wanted to follow up on our conversation from yesterday. Are you available to discuss?",
        "The training session has been moved to next week. I'll send the new schedule soon.",
        "Thanks for the update. I'll incorporate your suggestions into the next version.",
        "Can you provide an update on the project status? We need to report to management.",
        "I've completed the analysis you requested. The results are in the attached file.",
    ]
    
    # Combine and create labels
    all_emails = spam_emails + ham_emails
    all_labels = ['spam'] * len(spam_emails) + ['ham'] * len(ham_emails)
    
    # Shuffle data
    indices = np.random.RandomState(42).permutation(len(all_emails))
    all_emails = [all_emails[i] for i in indices]
    all_labels = [all_labels[i] for i in indices]
    
    # Split into train and test (80/20)
    split_idx = int(len(all_emails) * 0.8)
    
    X_train = all_emails[:split_idx]
    y_train = np.array(all_labels[:split_idx])
    X_test = all_emails[split_idx:]
    y_test = np.array(all_labels[split_idx:])
    
    # Preprocess texts
    X_train = [preprocess_text(email) for email in X_train]
    X_test = [preprocess_text(email) for email in X_test]
    
    return X_train, y_train, X_test, y_test

def load_kaggle_dataset():
    """
    Load spam/ham email dataset from Kaggle.
    
    Returns:
        X_train, y_train, X_test, y_test
    """
    # Try to download or find cached dataset
    csv_path = None
    
    # First, try to download/find via kagglehub
    try:
        path = kagglehub.dataset_download("venky73/spam-mails-dataset")
        csv_path = os.path.join(path, "spam_ham_dataset.csv")
        if not os.path.exists(csv_path):
            csv_path = None
    except Exception:
        pass
    
    # If that didn't work, try common cache locations
    if csv_path is None or not os.path.exists(csv_path):
        possible_paths = [
            r"C:\Users\HP\.cache\kagglehub\datasets\venky73\spam-mails-dataset\versions\1\spam_ham_dataset.csv",
            os.path.expanduser("~/.cache/kagglehub/datasets/venky73/spam-mails-dataset/versions/1/spam_ham_dataset.csv"),
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                csv_path = path
                break
    
    if csv_path is None or not os.path.exists(csv_path):
        raise FileNotFoundError(
            "Dataset not found. Please download it first using:\n"
            "import kagglehub\n"
            "path = kagglehub.dataset_download('venky73/spam-mails-dataset')"
        )
    
    # Load the CSV file
    df = pd.read_csv(csv_path)
    
    # Extract text and labels
    texts = df['text'].astype(str).tolist()
    labels = df['label'].astype(str).tolist()
    
    # Shuffle data
    indices = np.random.RandomState(42).permutation(len(texts))
    texts = [texts[i] for i in indices]
    labels = [labels[i] for i in indices]
    
    # Split into train and test (80/20)
    split_idx = int(len(texts) * 0.8)
    
    X_train = texts[:split_idx]
    y_train = np.array(labels[:split_idx])
    X_test = texts[split_idx:]
    y_test = np.array(labels[split_idx:])
    
    # Preprocess texts
    X_train = [preprocess_text(email) for email in X_train]
    X_test = [preprocess_text(email) for email in X_test]
    
    return X_train, y_train, X_test, y_test

