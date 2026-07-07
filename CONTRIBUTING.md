# Contributing to Spam Email Classifier

Thank you for considering contributing to this project! 🎉

## 🤝 How to Contribute

### Reporting Bugs

If you find a bug, please create an issue with:
- **Clear title** describing the problem
- **Steps to reproduce** the issue
- **Expected vs actual behavior**
- **Screenshots** if applicable
- **Environment details** (Python version, OS, package versions)

### Suggesting Features

Feature suggestions are welcome! Please:
- **Check existing issues** to avoid duplicates
- **Describe the feature** clearly
- **Explain the use case** and benefits
- **Provide examples** if possible

### Code Contributions

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/amazing-feature`
3. **Make your changes**
4. **Add tests** if applicable
5. **Update documentation**
6. **Commit your changes**: `git commit -m 'Add amazing feature'`
7. **Push to your fork**: `git push origin feature/amazing-feature`
8. **Open a Pull Request**

## 💻 Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR-USERNAME/Spam-Email-Classifier-ML.git
cd Spam-Email-Classifier-ML

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt  # If available

# Run the app
streamlit run app.py
```

## 📝 Code Style

- Follow **PEP 8** Python style guide
- Use **meaningful variable names**
- Add **docstrings** to functions and classes
- Keep functions **focused and small**
- Use **type hints** where appropriate (Python 3.8+)

### Example

```python
def calculate_probability(word: str, class_label: str) -> float:
    """
    Calculate the probability of a word given a class.
    
    Args:
        word: The word to calculate probability for
        class_label: The class (spam or ham)
        
    Returns:
        float: Probability value between 0 and 1
    """
    # Implementation
    pass
```

## 🧪 Testing

If adding new features, please include tests:

```python
# tests/test_naive_bayes.py
def test_classifier_predicts_spam():
    classifier = NaiveBayesClassifier()
    classifier.fit(X_train, y_train)
    result = classifier.predict(["Win free money now!"])
    assert result[0] == 'spam'
```

Run tests with:
```bash
pytest tests/
```

## 📚 Documentation

- Update **README.md** if adding features
- Add **docstrings** to new functions
- Update **type hints** appropriately
- Add examples in **docs/** if needed

## 🎯 Areas for Contribution

### High Priority
- [ ] Unit tests for all modules
- [ ] CI/CD pipeline (GitHub Actions)
- [ ] Type hints throughout codebase
- [ ] Performance benchmarking
- [ ] Additional datasets support

### Medium Priority
- [ ] TF-IDF feature extraction option
- [ ] Bigram/trigram support
- [ ] Cross-validation implementation
- [ ] Model persistence (save/load)
- [ ] REST API endpoint

### Low Priority
- [ ] Additional preprocessing options
- [ ] Multi-language support
- [ ] Dark mode for Streamlit UI
- [ ] Export classification reports
- [ ] Batch processing mode

## 🔄 Pull Request Process

1. **Ensure** all tests pass
2. **Update** documentation
3. **Add** relevant issue numbers in PR description
4. **Wait** for review from maintainers
5. **Address** any requested changes
6. **Celebrate** when merged! 🎉

## 📋 Commit Message Guidelines

Use clear, descriptive commit messages:

```
feat: add TF-IDF feature extraction
fix: resolve probability underflow issue
docs: update installation instructions
refactor: simplify tokenization logic
test: add unit tests for classifier
perf: optimize vocabulary building
```

### Format
```
<type>: <subject>

<body (optional)>

<footer (optional)>
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation
- `style`: Formatting
- `refactor`: Code restructuring
- `perf`: Performance improvement
- `test`: Adding tests
- `chore`: Maintenance

## 🌟 Recognition

Contributors will be:
- Listed in README
- Mentioned in release notes
- Acknowledged in documentation

## 📧 Questions?

- Open a **GitHub Discussion**
- Comment on **relevant issues**
- Reach out to maintainers

## 📜 Code of Conduct

### Our Pledge

We pledge to make participation in this project a harassment-free experience for everyone.

### Our Standards

**Positive behavior:**
- Being respectful and inclusive
- Welcoming newcomers
- Accepting constructive feedback
- Focusing on what's best for the project

**Unacceptable behavior:**
- Harassment or discrimination
- Trolling or inflammatory comments
- Publishing others' private information
- Unprofessional conduct

---

Thank you for contributing! 🚀
