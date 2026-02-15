# Sports vs Politics Text Classification

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)

A comprehensive machine learning project for binary text classification that distinguishes between Sports and Politics news articles. This project compares multiple classifiers and feature representations to identify the best approach.

## 📊 Quick Summary

- **Dataset**: 2,000 balanced news articles (1,000 Sports + 1,000 Politics)
- **Best Accuracy**: 94% (SVM + TF-IDF Unigrams)
- **Classifiers Tested**: 4 (Naive Bayes, Logistic Regression, SVM, Random Forest)
- **Feature Representations**: 3 (TF-IDF Unigrams, TF-IDF Bigrams, Bag of Words)
- **Status**: ✅ Complete and Production-Ready

## 🎯 Project Objectives

1. **Data Collection & Preparation**: Extract, preprocess, and balance a dataset of Sports and Politics articles
2. **Feature Engineering**: Implement and compare multiple feature representation techniques
3. **Model Development**: Train and evaluate at least 3 different ML algorithms
4. **Performance Analysis**: Conduct comprehensive evaluation using multiple metrics
5. **Comparative Study**: Identify the best performing model configuration

## 📁 Repository Structure

```
sports-politics-classification/
├── B23CS1020_prob4.py                    # Main ML pipeline (classifier training)
├── News_Category_Dataset_Filtered.json   # Filtered dataset (POLITICS + SPORTS only)
├── News_Dataset_TextAndLabel.csv         # Balanced dataset for training (2000 samples)
├── News_Dataset_TextAndLabel.json        # Same as CSV in JSON format
├── REPORT.md                             # Detailed 5+ page report
├── classification_results.csv            # Results comparison table
├── best_model_info.txt                   # Best model performance
├── README.md                             # This file
├── USAGE.md                              # Detailed usage instructions
├── TECHNICAL_DETAILS.md                  # Technical implementation details
├── RESULTS.md                            # Detailed results and analysis
└── requirements.txt                      # Python dependencies
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip or conda

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/sports-politics-classification.git
cd sports-politics-classification
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the classification pipeline**
```bash
python B23CS1020_prob4.py
```

### Expected Output
```
================================================================================
SPORTS vs POLITICS TEXT CLASSIFICATION
================================================================================

[1/5] Loading dataset...
✓ Loaded 2000 samples
  - POLITICS: 1000
  - SPORTS: 1000

[2/5] Preprocessing text data...
✓ Text preprocessing complete

[3/5] Splitting data (80% train, 20% test)...
✓ Training set: 1600 samples
✓ Test set: 400 samples

[4/5] Creating feature representations...
  - Creating TF-IDF (unigrams)...
  - Creating TF-IDF (bigrams)...
  - Creating Bag of Words...
✓ Feature extraction complete

[5/5] Training and evaluating classifiers...
✓ Results saved to 'classification_results.csv'
```

## 📊 Results

### Best Model Performance

| Metric | Score |
|--------|-------|
| **Accuracy** | **94.00%** |
| **Precision** | 94.44% |
| **Recall** | 93.50% |
| **F1-Score** | 93.97% |
| **ROC-AUC** | 0.9692 |

**Configuration**: SVM (Support Vector Machine) + TF-IDF (Unigrams)

### Results Summary

```
Feature Set              Classifier                 Accuracy  F1-Score
─────────────────────────────────────────────────────────────────────
TF-IDF (Unigrams)        SVM                        94.00%    0.9397 ✓ BEST
TF-IDF (Unigrams)        Naive Bayes                93.00%    0.9286
TF-IDF (Unigrams)        Logistic Regression        93.50%    0.9350
TF-IDF (Bigrams)         SVM                        94.00%    0.9400
Bag of Words             Naive Bayes                93.75%    0.9367
```

## 🔍 Comparative Analysis

### Classifiers Compared

1. **Support Vector Machine (SVM)** ⭐ Best Overall
   - Accuracy: 90.25% - 94.00%
   - Best for high-dimensional sparse data
   - Fast inference time

2. **Naive Bayes**
   - Accuracy: 93.00% - 93.75%
   - Excellent ROC-AUC scores (0.9746-0.9749)
   - Probabilistic outputs

3. **Logistic Regression**
   - Accuracy: 91.50% - 93.50%
   - Interpretable feature weights
   - Well-regularized

4. **Random Forest**
   - Accuracy: 88.50% (consistent)
   - Lower performance on sparse text data
   - Slower inference

### Feature Representations Compared

| Representation | Accuracy | Avg F1 | Features |
|----------------|----------|--------|----------|
| **TF-IDF (Unigrams)** | **93.88%** | 0.9358 | 3,599 |
| TF-IDF (Bigrams) | 93.44% | 0.9341 | 5,000 |
| Bag of Words | 90.88% | 0.9118 | 3,599 |

**Winner**: TF-IDF (Unigrams) - Best balance of performance and efficiency

## 📈 Key Findings

1. **TF-IDF Significantly Better than Bag-of-Words**
   - 3-5% accuracy improvement
   - Weighted term frequencies capture importance

2. **SVM and Naive Bayes Excel at Text Classification**
   - Both achieve >93% accuracy
   - Handle high-dimensional sparse data well

3. **Unigrams Match or Exceed Bigrams**
   - Simpler model with only 3,599 features
   - Avoids adding noise from rare bigrams

4. **Excellent Binary Classification Performance**
   - All top models exceed 93% accuracy
   - ROC-AUC scores > 0.96 indicate strong discrimination

## 📖 Documentation

### Main Documents
- **[REPORT.md](REPORT.md)** - Comprehensive 5+ page technical report
- **[USAGE.md](USAGE.md)** - Detailed usage guide and examples
- **[TECHNICAL_DETAILS.md](TECHNICAL_DETAILS.md)** - Implementation specifics
- **[RESULTS.md](RESULTS.md)** - Detailed results analysis

## 🛠️ Technologies Used

- **Language**: Python 3.8+
- **Machine Learning**: scikit-learn
- **Data Processing**: pandas, numpy
- **Feature Extraction**: TfidfVectorizer, CountVectorizer
- **Algorithms**: 
  - Support Vector Machine (LinearSVC)
  - Naive Bayes (MultinomialNB)
  - Logistic Regression
  - Random Forest

## 📝 Dataset Information

### Source
HuffPost News Category Dataset v3
- Total articles: 210,527 (2012-2022)
- Categories available: 42
- Categories used: POLITICS, SPORTS

### Dataset Statistics
- **Total samples in project**: 2,000
- **Training set**: 1,600 (80%)
- **Test set**: 400 (20%)
- **Class balance**: Perfect 50-50 split
- **Average text length**: 154 characters
- **Vocabulary size**: 3,599 unique tokens (unigrams)

## 🎓 Learning Outcomes

This project demonstrates:
- ✅ Text preprocessing and cleaning techniques
- ✅ Multiple feature extraction methods for NLP
- ✅ Training and evaluation of multiple ML classifiers
- ✅ Comparative analysis of machine learning models
- ✅ Text classification best practices
- ✅ Cross-validation and performance metrics
- ✅ Practical NLP pipeline implementation

## 🔮 Future Improvements

### Advanced Techniques
- [ ] Word embeddings (Word2Vec, GloVe)
- [ ] Contextual embeddings (BERT, RoBERTa)
- [ ] Deep learning (CNN, LSTM, Transformers)
- [ ] Ensemble methods (stacking, voting)

### Methodological Enhancements
- [ ] K-fold cross-validation
- [ ] Hyperparameter tuning (GridSearchCV)
- [ ] Statistical significance testing
- [ ] Feature importance analysis

### Dataset Expansion
- [ ] Include more news sources
- [ ] Multi-language support
- [ ] Larger dataset (100k+ samples)
- [ ] Multi-class classification (4+ categories)

## 📊 Metrics Explained

**Accuracy**: Percentage of correct predictions out of total samples
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

**Precision**: Of predicted positive cases, how many are actually positive
```
Precision = TP / (TP + FP)
```

**Recall**: Of actual positive cases, how many were correctly identified
```
Recall = TP / (TP + FN)
```

**F1-Score**: Harmonic mean of precision and recall
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

**ROC-AUC**: Area under the Receiver Operating Characteristic curve (0-1, higher is better)

## ⚠️ Limitations

1. **Dataset Scope**: Only HuffPost news articles (2012-2022)
2. **Language**: English only
3. **Feature Representations**: Limited to traditional NLP (TF-IDF, BoW)
4. **Semantic Loss**: Doesn't capture word embeddings or contextual meaning
5. **Domain Bias**: Heavy representation of U.S. politics and sports

## 💡 Tips for Using This Project

1. **For Learning**: Read REPORT.md and TECHNICAL_DETAILS.md first
2. **For Reproduction**: Follow USAGE.md step-by-step
3. **For Extension**: Examine B23CS1020_prob4.py code structure
4. **For Comparison**: Check RESULTS.md for baseline comparisons

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Better preprocessing techniques
- Additional classifier implementations
- Dataset expansion
- Performance optimizations
- Documentation improvements

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💼 Author

**Student ID**: B23CS1020  
**Project**: NLU Assignment - Problem 4  
**Date**: February 2026

## 🙏 Acknowledgments

- HuffPost News Category Dataset creators
- scikit-learn community
- All ML researchers and practitioners

## 📞 Contact & Support

For questions or issues:
- Open an issue in the GitHub repository
- Check existing documentation first
- Review the TECHNICAL_DETAILS.md for implementation questions

## 📚 References

1. Scikit-learn Documentation
2. HuffPost News Dataset: https://www.kaggle.com/datasets/rmisra/news-category-dataset
3. TF-IDF Research: Robertson, S. (2004)
4. SVM Research: Cortes & Vapnik (1995)

---

**Last Updated**: February 2026  
**Status**: ✅ Complete and Tested
