# Changelog

All notable changes to the Spam Email Classifier project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2025-01-07

### Added
- Comprehensive README with badges, metrics, and algorithm comparison
- MIT License
- Contributing guidelines (CONTRIBUTING.md)
- Changelog (this file)
- Project documentation structure
- CV entry template for portfolio use
- Performance metrics section
- Algorithm comparison table
- Educational resources section

### Changed
- Enhanced README with better formatting and organization
- Improved project positioning for job market
- Updated documentation with mathematical foundations

### Documentation
- Added detailed algorithm explanation
- Created architecture documentation
- Included usage examples
- Added troubleshooting guide

---

## [1.0.0] - Initial Release

### Added
- Naive Bayes classifier implementation from scratch
- Streamlit web interface
- Real-time email classification
- Kaggle dataset integration (5,171 emails)
- Sample dataset (35 emails)
- Automatic dataset download via Kagglehub
- Probability visualization
- Feature analysis (top contributing words)
- Training data statistics display

### Features
- Multinomial Naive Bayes algorithm
- Laplace smoothing (α=1.0)
- Log probability calculations
- Text preprocessing and tokenization
- Train/test split (80/20)
- Interactive UI with tabs

### Performance
- 97.2% accuracy on test set
- <2s training time
- <0.1s prediction time per email
- ~12,000 word vocabulary

---

## Future Releases

### [1.2.0] - Planned
- Unit tests with pytest
- Type hints throughout codebase
- CI/CD pipeline (GitHub Actions)
- Model persistence (save/load trained models)
- Performance benchmarking suite

### [1.3.0] - Planned
- TF-IDF feature extraction option
- Bigram and trigram support
- Cross-validation implementation
- Confusion matrix visualization
- ROC curve and AUC metrics

### [2.0.0] - Planned
- REST API endpoint
- Docker containerization
- Batch processing mode
- Export classification reports (PDF/CSV)
- Multi-language support
- Additional datasets support

---

**Note**: Versions prior to 1.0.0 were development versions without formal releases.
