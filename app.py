import streamlit as st
import pandas as pd
import numpy as np
from naive_bayes import NaiveBayesClassifier
from data_utils import load_sample_data, load_kaggle_dataset, preprocess_text
import pickle
import os

# Page configuration
st.set_page_config(
    page_title="Spam Email Classifier",
    page_icon="📧",
    layout="wide"
)

# Title and description
st.title("📧 Spam Email Classifier")
st.markdown("**A Simple Naive Bayes Classification System**")
st.markdown("---")

# Initialize session state
if 'classifier' not in st.session_state:
    st.session_state.classifier = None
if 'is_trained' not in st.session_state:
    st.session_state.is_trained = False
if 'training_data' not in st.session_state:
    st.session_state.training_data = None

# Sidebar for training
with st.sidebar:
    st.header("🔧 Training")
    
    # Dataset selection
    dataset_choice = st.radio(
        "Choose Dataset:",
        ["Kaggle Dataset (Real)", "Sample Dataset"],
        help="Kaggle dataset has 5000+ real emails, sample has 35 examples"
    )
    
    # Load data option
    if st.button("📊 Load Dataset", use_container_width=True):
        with st.spinner("Loading dataset..."):
            try:
                if dataset_choice == "Kaggle Dataset (Real)":
                    X_train, y_train, X_test, y_test = load_kaggle_dataset()
                else:
                    X_train, y_train, X_test, y_test = load_sample_data()
                
                st.session_state.training_data = {
                    'X_train': X_train,
                    'y_train': y_train,
                    'X_test': X_test,
                    'y_test': y_test
                }
                st.success(f"✅ Loaded {len(X_train)} training samples!")
                st.info(f"📈 Test set: {len(X_test)} samples")
            except Exception as e:
                st.error(f"❌ Error loading dataset: {str(e)}")
                st.info("💡 Trying sample dataset instead...")
                X_train, y_train, X_test, y_test = load_sample_data()
                st.session_state.training_data = {
                    'X_train': X_train,
                    'y_train': y_train,
                    'X_test': X_test,
                    'y_test': y_test
                }
                st.success(f"✅ Loaded {len(X_train)} training samples!")
    
    st.markdown("---")
    
    # Train classifier
    if st.button("🚀 Train Classifier", use_container_width=True, 
                 disabled=st.session_state.training_data is None):
        if st.session_state.training_data:
            with st.spinner("Training Naive Bayes classifier..."):
                classifier = NaiveBayesClassifier()
                classifier.fit(
                    st.session_state.training_data['X_train'],
                    st.session_state.training_data['y_train']
                )
                st.session_state.classifier = classifier
                st.session_state.is_trained = True
                
                # Calculate accuracy on test set
                predictions = classifier.predict(st.session_state.training_data['X_test'])
                accuracy = np.mean(predictions == st.session_state.training_data['y_test'])
                st.success(f"✅ Training complete! Test Accuracy: {accuracy:.2%}")
        else:
            st.error("Please load data first!")
    
    st.markdown("---")
    
    # Model info
    if st.session_state.is_trained:
        st.success("✅ Model Trained")
        st.info(f"📊 Vocabulary size: {len(st.session_state.classifier.vocabulary)} words")
    else:
        st.warning("⚠️ Model not trained yet")

# Main content area
tab1, tab2, tab3 = st.tabs(["🔍 Classify Email", "📊 Training Data", "ℹ️ About"])

with tab1:
    st.header("Email Classification")
    
    if not st.session_state.is_trained:
        st.warning("⚠️ Please train the classifier first using the sidebar!")
        st.info("💡 Click 'Load Sample Dataset' and then 'Train Classifier' to get started.")
    else:
        # Input area
        st.subheader("Enter Email Text")
        email_text = st.text_area(
            "Paste or type the email content here:",
            height=200,
            placeholder="Enter email text here..."
        )
        
        col1, col2 = st.columns([1, 4])
        with col1:
            classify_button = st.button("🔍 Classify", type="primary", use_container_width=True)
        
        if classify_button and email_text:
            # Preprocess and classify
            processed_text = preprocess_text(email_text)
            prediction = st.session_state.classifier.predict([processed_text])[0]
            probabilities = st.session_state.classifier.predict_proba([processed_text])[0]
            
            # Display results
            st.markdown("---")
            st.subheader("📊 Classification Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == 'spam':
                    st.error(f"**Prediction: SPAM** 🚫")
                else:
                    st.success(f"**Prediction: HAM (Not Spam)** ✅")
            
            with col2:
                st.metric("Spam Probability", f"{probabilities['spam']:.2%}")
                st.metric("Ham Probability", f"{probabilities['ham']:.2%}")
            
            # Probability bar chart
            st.markdown("### Probability Distribution")
            prob_df = pd.DataFrame({
                'Class': ['Spam', 'Ham'],
                'Probability': [probabilities['spam'], probabilities['ham']]
            })
            st.bar_chart(prob_df.set_index('Class'))
            
            # Show top features
            st.markdown("### 🔍 Top Contributing Words")
            top_features = st.session_state.classifier.get_top_features(processed_text, top_n=10)
            if top_features:
                feature_df = pd.DataFrame(top_features, columns=['Word', 'Spam Score', 'Ham Score'])
                st.dataframe(feature_df, use_container_width=True, hide_index=True)

with tab2:
    st.header("Training Data Overview")
    
    if st.session_state.training_data:
        X_train = st.session_state.training_data['X_train']
        y_train = st.session_state.training_data['y_train']
        X_test = st.session_state.training_data['X_test']
        y_test = st.session_state.training_data['y_test']
        
        # Statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Training Samples", len(X_train))
        with col2:
            st.metric("Test Samples", len(X_test))
        with col3:
            spam_count = sum(y_train == 'spam')
            st.metric("Spam (Train)", spam_count)
        with col4:
            ham_count = sum(y_train == 'ham')
            st.metric("Ham (Train)", ham_count)
        
        # Distribution chart
        st.markdown("### Class Distribution")
        dist_df = pd.DataFrame({
            'Class': ['Spam', 'Ham'],
            'Count': [spam_count, ham_count]
        })
        st.bar_chart(dist_df.set_index('Class'))
        
        # Sample data
        st.markdown("### Sample Training Data")
        sample_df = pd.DataFrame({
            'Email': X_train[:10],
            'Label': y_train[:10]
        })
        st.dataframe(sample_df, use_container_width=True, hide_index=True)
    else:
        st.info("📊 Load sample data to see training statistics")

with tab3:
    st.header("About Naive Bayes Classification")
    
    st.markdown("""
    ### What is Naive Bayes?
    
    Naive Bayes is a simple but powerful probabilistic classification algorithm based on 
    Bayes' theorem with the "naive" assumption of feature independence.
    
    ### How it works:
    
    1. **Training Phase:**
       - Calculates prior probabilities for each class (spam/ham)
       - Computes word frequencies for each class
       - Builds a vocabulary from training data
       - Estimates conditional probabilities P(word|class)
    
    2. **Classification Phase:**
       - For a new email, calculates posterior probabilities
       - Uses Bayes' theorem: P(class|words) ∝ P(class) × P(words|class)
       - Predicts the class with highest probability
    
    ### Why it's useful:
    
    - ✅ Simple and fast
    - ✅ Works well with text data
    - ✅ Requires less training data
    - ✅ Handles high-dimensional features
    - ✅ Provides probability estimates
    
    ### This Project:
    
    This implementation classifies emails as **SPAM** or **HAM** (legitimate email) using
    word frequencies and probabilistic reasoning.
    """)
    
    st.markdown("---")
    st.markdown("**Built with:** Streamlit, Python, NumPy, Pandas")

