"""
Spam Email Classifier - Setup Configuration
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="spam-email-classifier",
    version="1.1.0",
    author="Faisal Hakimi",
    author_email="faisalhakimi22@gmail.com",
    description="Production-ready spam detection system implementing Naive Bayes from scratch",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Faisalhakimi22/Spam-Email-Classifier-ML",
    project_urls={
        "Bug Tracker": "https://github.com/Faisalhakimi22/Spam-Email-Classifier-ML/issues",
        "Documentation": "https://github.com/Faisalhakimi22/Spam-Email-Classifier-ML#readme",
        "Source Code": "https://github.com/Faisalhakimi22/Spam-Email-Classifier-ML",
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Communications :: Email :: Filters",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "streamlit>=1.28.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "kagglehub>=0.3.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "spam-classifier=app:main",
        ],
    },
    keywords=[
        "spam-detection",
        "naive-bayes",
        "machine-learning",
        "nlp",
        "text-classification",
        "email-filtering",
        "streamlit",
        "data-science",
    ],
)
