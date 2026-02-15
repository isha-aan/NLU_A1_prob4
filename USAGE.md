# Usage Guide - Sports vs Politics Text Classification

## Table of Contents
1. [Installation](#installation)
2. [Running the Pipeline](#running-the-pipeline)
3. [Understanding the Output](#understanding-the-output)
4. [Using the Model](#using-the-model)
5. [Customization](#customization)
6. [Troubleshooting](#troubleshooting)

---

## Installation

### Step 1: Set Up Python Environment

**Minimum Requirements:**
- Python 3.8 or higher
- pip (Python package manager)

**Check your Python version:**
```bash
python --version
```

### Step 2: Install Dependencies

Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

Install required packages:
```bash
pip install -r requirements.txt
```

**Alternative (if requirements.txt not available):**
```bash
pip install scikit-learn>=1.0
pip install pandas>=1.3
pip install numpy>=1.21
pip install matplotlib>=3.4
```

### Step 3: Verify Installation

```bash
python -c "import sklearn; import pandas; import numpy; print('All packages installed!')"
```

---

## Running the Pipeline

### Basic Execution

```bash
cd sports-politics-classification
python B23CS1020_prob4.py
```

### Expected Runtime
- **Total Duration**: 2-5 minutes
- **Slowest Part**: Text preprocessing
- **Output**: CSV file with results

### What Happens When You Run

The script executes 5 main stages:

1. **[1/5] Loading Dataset** (~10 seconds)
   - Loads 2,000 samples from CSV
   - Verifies class distribution

2. **[2/5] Preprocessing Text** (~30 seconds)
   - Lowercases all text
   - Removes special characters
   - Removes stopwords
   - Filters short words

3. **[3/5] Train-Test Split** (~2 seconds)
   - Splits into 1,600 training + 400 test
   - Maintains class balance

4. **[4/5] Feature Extraction** (~1 minute)
   - Creates TF-IDF representations (2 variants)
   - Creates Bag-of-Words representation
   - Total 3 feature sets created

5. **[5/5] Model Training** (~3 minutes)
   - Trains 4 classifiers on 3 feature sets
   - Total 12 models trained (4 × 3)
   - Evaluates each model

---

## Understanding the Output

### Console Output

#### Stage 1: Data Loading
```
[1/5] Loading dataset...
✓ Loaded 2000 samples
  - POLITICS: 1000
  - SPORTS: 1000
```
**Meaning**: Successfully loaded balanced dataset

#### Stage 4: Feature Extraction
```
[4/5] Creating feature representations...
  - Creating TF-IDF (unigrams)...
  - Creating TF-IDF (bigrams)...
  - Creating Bag of Words...
✓ Feature extraction complete
  - TF-IDF (unigrams): 3599 features
  - TF-IDF (bigrams): 5000 features
  - Bag of Words: 3599 features
```
**Meaning**: Three different text representations created with different feature counts

#### Stage 5: Model Training
```
  Feature Set: TF-IDF (Unigrams)
  ──────────────────────────────────────────────────────────────────────
    Training Naive Bayes... ✓ Acc: 0.9300, F1: 0.9286
    Training Logistic Regression... ✓ Acc: 0.9350, F1: 0.9350
    Training Support Vector Machine (SVM)... ✓ Acc: 0.9400, F1: 0.9397
    Training Random Forest... ✓ Acc: 0.8850, F1: 0.8889
```
**Meaning**: Training progress with accuracy and F1-score for each model

### Output Files

#### 1. `classification_results.csv`
Complete results table in CSV format.

**Contents:**
```
Feature Set,Classifier,Accuracy,Precision,Recall,F1-Score,ROC-AUC
TF-IDF (Unigrams),Naive Bayes,0.93,0.9479,0.91,0.9286,0.9749
...
```

**How to use:**
```python
import pandas as pd
results = pd.read_csv('classification_results.csv')
print(results)
print(results[results['Accuracy'].max()])  # Best model
```

#### 2. `best_model_info.txt`
Performance metrics of the best-performing model.

**Contents:**
```
BEST MODEL: TF-IDF (Unigrams) + Support Vector Machine (SVM)
Accuracy: 0.9400
Precision: 0.9444
Recall: 0.9350
F1-Score: 0.9397
```

---

## Using the Model

### Option 1: Using Saved Results

The trained classifiers are not saved by default, but you can modify the script to save them:

```python
import pickle
# After training SVM
pickle.dump(svm, open('best_model.pkl', 'wb'))

# Later, load and use
import pickle
svm = pickle.load(open('best_model.pkl', 'rb'))
prediction = svm.predict(new_text_vectorized)
```

### Option 2: Modifying the Script for Prediction

Add this function to `B23CS1020_prob4.py`:

```python
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

def save_best_model(classifier, vectorizer):
    """Save the best model and vectorizer"""
    pickle.dump(classifier, open('best_svm_model.pkl', 'wb'))
    pickle.dump(vectorizer, open('tfidf_vectorizer.pkl', 'wb'))

def predict_article(text):
    """Predict whether article is POLITICS or SPORTS"""
    # Load models
    svm = pickle.load(open('best_svm_model.pkl', 'rb'))
    tfidf = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))
    
    # Vectorize text
    text_tfidf = tfidf.transform([text])
    
    # Predict
    prediction = svm.predict(text_tfidf)[0]
    confidence = max(svm.decision_function(text_tfidf)[0])
    
    label = 'POLITICS' if prediction == 0 else 'SPORTS'
    return label, confidence

# Test
article = "The basketball championship was won by Team A in overtime"
label, confidence = predict_article(article)
print(f"Prediction: {label} (confidence: {confidence:.2f})")
```

### Option 3: Quick Testing

After training, add this to the script:

```python
# Test on a new sample
test_samples = [
    "The senator spoke about new policy changes",
    "The baseball team won the championship game"
]

from sklearn.feature_extraction.text import TfidfVectorizer
tfidf_uni = TfidfVectorizer(max_features=5000, ngram_range=(1, 1), min_df=2, max_df=0.8)
tfidf_uni.fit(X_train)  # Fit on training data

for sample in test_samples:
    X_sample = tfidf_uni.transform([sample])
    pred = svm_classifier.predict(X_sample)[0]
    print(f"Text: {sample}")
    print(f"Prediction: {'POLITICS' if pred == 0 else 'SPORTS'}\n")
```

---

## Customization

### Change Feature Set

**To use only TF-IDF with bigrams:**

In the script, comment out other feature creation and keep:
```python
tfidf_bi = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.8)
X_train_tfidf_bi = tfidf_bi.fit_transform(X_train)
X_test_tfidf_bi = tfidf_bi.transform(X_test)
```

### Change Classifiers

**To test additional classifiers:**

```python
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

classifiers = {
    'Naive Bayes': MultinomialNB(),
    'SVM': LinearSVC(random_state=42, max_iter=2000),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),  # New
    'KNN': KNeighborsClassifier(n_neighbors=5)  # New
}
```

### Change Train-Test Split

```python
# Current: 80-20 split
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label_encoded'], 
    test_size=0.2,  # Change this
    random_state=42, 
    stratify=df['label_encoded']
)

# For 70-30 split:
test_size=0.3

# For 90-10 split:
test_size=0.1
```

### Change Maximum Features

```python
# Current: 5000 features
tfidf_uni = TfidfVectorizer(
    max_features=5000,  # Change this
    ngram_range=(1, 1), 
    min_df=2, 
    max_df=0.8
)

# For more features:
max_features=10000

# For fewer features:
max_features=2000
```

### Add Cross-Validation

```python
from sklearn.model_selection import cross_val_score

# After training
cv_scores = cross_val_score(best_clf, X_train_feat, y_train, cv=5)
print(f"Cross-validation scores: {cv_scores}")
print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
```

---

## Troubleshooting

### Problem: FileNotFoundError - News_Dataset_TextAndLabel.csv not found

**Solution:**
1. Ensure you're in the correct directory: `cd path/to/sports-politics-classification`
2. Verify the file exists: `ls News_Dataset_TextAndLabel.csv`
3. If missing, regenerate it by running the dataset creation script first

### Problem: ModuleNotFoundError - No module named 'sklearn'

**Solution:**
```bash
pip install scikit-learn --upgrade
```

Or install all dependencies:
```bash
pip install -r requirements.txt
```

### Problem: Memory Error or Out of Memory

**Solution 1: Reduce features**
```python
max_features = 2000  # Reduce from 5000
```

**Solution 2: Use scikit-learn's incremental learning**
```python
from sklearn.linear_model import SGDClassifier
clf = SGDClassifier(loss='hinge')  # Online learning
```

### Problem: Script runs very slowly

**Solution 1: Reduce dataset size**
```python
df = df.sample(n=1000)  # Use only 1000 samples
```

**Solution 2: Disable features you don't need**
```python
# Comment out UnusedFeatureSet
# comment out classifiers - keep only best ones
```

### Problem: Results differ from previous runs

**This is expected** because:
1. Random train-test split varies
2. Some algorithms have randomness (Random Forest)

**To get identical results:**
- Use the same random_state values everywhere
- They're already set to 42 in the script

### Problem: Low accuracy on custom data

**Possible causes:**
1. Different text format or language
2. Different time period (older/newer news)
3. Different news source with different style
4. Out-of-domain text

**Solutions:**
1. Retrain on similar data
2. Use fine-tuned transformer models (BERT)
3. Combine with other features

---

## Tips for Best Results

1. **Always preprocess consistently** with the training data
2. **Use the same vectorizer** that was trained (don't fit new ones)
3. **Test on similar domains** - model works best on news articles
4. **For production**: Save models with pickle or joblib
5. **Monitor performance** on new data periodically

---

## Advanced Usage

### Making Predictions Programmatically

See the ["Using the Model"](#using-the-model) section above for code examples.

### Analyzing Feature Importance

```python
# Get top features from TF-IDF
feature_names = tfidf_uni.get_feature_names_out()
top_indices = np.argsort(svm.coef_[0])[-10:]  # Top 10
print("Top discriminative features:")
for idx in top_indices:
    print(f"{feature_names[idx]}: {svm.coef_[0][idx]:.4f}")
```

### Hyperparameter Tuning

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'C': [0.1, 1, 10],
    'loss': ['hinge', 'squared_hinge']
}

svm = LinearSVC(random_state=42, max_iter=2000)
grid_search = GridSearchCV(svm, param_grid, cv=5)
grid_search.fit(X_train_tfidf, y_train)

print(f"Best parameters: {grid_search.best_params_}")
print(f"Best CV score: {grid_search.best_score_:.4f}")
```

---

## Next Steps

1. **Read the Full Report**: See `REPORT.md` for detailed analysis
2. **Explore Technical Details**: Check `TECHNICAL_DETAILS.md`
3. **Review Results**: Examine `RESULTS.md` for comprehensive findings
4. **Experiment**: Try the customization examples above
5. **Extend the Project**: Implement advanced techniques from future work section

---

**Last Updated**: February 2026
