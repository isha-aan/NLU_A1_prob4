import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
import re
import warnings
warnings.filterwarnings('ignore')

# Simple text cleaning without NLTK
STOPWORDS = {'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'he',
             'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the', 'to', 'was', 'will', 'with',
             'this', 'but', 'or', 'so', 'if', 'what', 'which', 'who', 'when', 'where', 'why',
             'how', 'all', 'each', 'every', 'both', 'few', 'more', 'most', 'other', 'some'}

print("\n" + "="*80)
print("SPORTS vs POLITICS TEXT CLASSIFICATION")
print("="*80)

# ============================================================================
# 1. LOAD DATASET
# ============================================================================
print("\n[1/5] Loading dataset...")
dataset_path = 'News_Dataset_TextAndLabel.csv'
df = pd.read_csv(dataset_path)
print(f"✓ Loaded {len(df)} samples")
print(f"  - POLITICS: {len(df[df['label'] == 'POLITICS'])}")
print(f"  - SPORTS: {len(df[df['label'] == 'SPORTS'])}")

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================
print("\n[2/5] Preprocessing text data...")

def preprocess_text(text):
    """Clean and preprocess text"""
    if pd.isna(text):
        return ""
    # Convert to lowercase
    text = text.lower()
    # Remove special characters and digits
    text = re.sub(r'[^a-z\s]', '', text)
    # Split into words
    words = text.split()
    # Remove stopwords
    words = [word for word in words if word not in STOPWORDS and len(word) > 2]
    return ' '.join(words)

df['processed_text'] = df['text'].apply(preprocess_text)
print(f"✓ Text preprocessing complete")

# Encode labels
label_mapping = {'POLITICS': 0, 'SPORTS': 1}
df['label_encoded'] = df['label'].map(label_mapping)

# ============================================================================
# 3. TRAIN-TEST SPLIT
# ============================================================================
print("\n[3/5] Splitting data (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label_encoded'], test_size=0.2, random_state=42, stratify=df['label_encoded']
)
print(f"✓ Training set: {len(X_train)} samples")
print(f"✓ Test set: {len(X_test)} samples")

# ============================================================================
# 4. FEATURE EXTRACTION (3 TECHNIQUES)
# ============================================================================
print("\n[4/5] Creating feature representations...")

# 4a. TF-IDF with unigrams
print("  - Creating TF-IDF (unigrams)...")
tfidf_uni = TfidfVectorizer(max_features=5000, ngram_range=(1, 1), min_df=2, max_df=0.8)
X_train_tfidf_uni = tfidf_uni.fit_transform(X_train)
X_test_tfidf_uni = tfidf_uni.transform(X_test)

# 4b. TF-IDF with bigrams
print("  - Creating TF-IDF (bigrams)...")
tfidf_bi = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.8)
X_train_tfidf_bi = tfidf_bi.fit_transform(X_train)
X_test_tfidf_bi = tfidf_bi.transform(X_test)

# 4c. Bag of Words (CountVectorizer)
print("  - Creating Bag of Words...")
bow = CountVectorizer(max_features=5000, ngram_range=(1, 1), min_df=2, max_df=0.8)
X_train_bow = bow.fit_transform(X_train)
X_test_bow = bow.transform(X_test)

print(f"✓ Feature extraction complete")
print(f"  - TF-IDF (unigrams): {X_train_tfidf_uni.shape[1]} features")
print(f"  - TF-IDF (bigrams): {X_train_tfidf_bi.shape[1]} features")
print(f"  - Bag of Words: {X_train_bow.shape[1]} features")

# ============================================================================
# 5. TRAIN AND EVALUATE CLASSIFIERS
# ============================================================================
print("\n[5/5] Training and evaluating classifiers...")

classifiers = {
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Support Vector Machine (SVM)': LinearSVC(random_state=42, max_iter=2000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
}

feature_sets = {
    'TF-IDF (Unigrams)': (X_train_tfidf_uni, X_test_tfidf_uni),
    'TF-IDF (Bigrams)': (X_train_tfidf_bi, X_test_tfidf_bi),
    'Bag of Words': (X_train_bow, X_test_bow)
}

results = []

for feature_name, (X_train_feat, X_test_feat) in feature_sets.items():
    print(f"\n  {'─'*70}")
    print(f"  Feature Set: {feature_name}")
    print(f"  {'─'*70}")
    
    for clf_name, clf in classifiers.items():
        print(f"    Training {clf_name}...", end=" ", flush=True)
        
        # Train
        clf.fit(X_train_feat, y_train)
        
        # Predict
        y_pred = clf.predict(X_test_feat)
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # ROC-AUC
        try:
            if hasattr(clf, 'decision_function'):
                y_proba = clf.decision_function(X_test_feat)
            else:
                y_proba = clf.predict_proba(X_test_feat)[:, 1]
            roc_auc = roc_auc_score(y_test, y_proba)
        except:
            roc_auc = None
        
        results.append({
            'Feature Set': feature_name,
            'Classifier': clf_name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': roc_auc,
            'Model': clf,
            'X_test': X_test_feat,
            'y_pred': y_pred
        })
        
        print(f"✓ Acc: {acc:.4f}, F1: {f1:.4f}")

# ============================================================================
# 6. RESULTS COMPARISON
# ============================================================================
print("\n" + "="*80)
print("COMPREHENSIVE RESULTS COMPARISON")
print("="*80)

results_df = pd.DataFrame(results)
results_df_display = results_df[['Feature Set', 'Classifier', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']].copy()

print("\n" + results_df_display.to_string(index=False))

# Find best model
best_model_idx = results_df['Accuracy'].idxmax()
best_result = results.pop(best_model_idx)

print("\n" + "─"*80)
print("BEST MODEL")
print("─"*80)
print(f"Feature Set: {best_result['Feature Set']}")
print(f"Classifier: {best_result['Classifier']}")
print(f"Accuracy: {best_result['Accuracy']:.4f}")
print(f"Precision: {best_result['Precision']:.4f}")
print(f"Recall: {best_result['Recall']:.4f}")
print(f"F1-Score: {best_result['F1-Score']:.4f}")
if best_result['ROC-AUC']:
    print(f"ROC-AUC: {best_result['ROC-AUC']:.4f}")

# ============================================================================
# 7. DETAILED ANALYSIS OF TOP 3 MODELS
# ============================================================================
print("\n" + "="*80)
print("DETAILED ANALYSIS - TOP 3 MODELS")
print("="*80)

top_3_indices = results_df['Accuracy'].nlargest(3).index

for rank, idx in enumerate(top_3_indices, 1):
    result = results[idx]
    print(f"\n{'═'*80}")
    print(f"RANK {rank}: {result['Feature Set']} + {result['Classifier']}")
    print(f"{'═'*80}")
    
    print(f"\nMetrics:")
    print(f"  Accuracy:  {result['Accuracy']:.4f}")
    print(f"  Precision: {result['Precision']:.4f}")
    print(f"  Recall:    {result['Recall']:.4f}")
    print(f"  F1-Score:  {result['F1-Score']:.4f}")
    
    print(f"\nClassification Report:")
    print(classification_report(y_test, result['y_pred'], 
                              target_names=['POLITICS', 'SPORTS']))
    
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_test, result['y_pred'])
    print(f"  True Negatives:  {cm[0, 0]}")
    print(f"  False Positives: {cm[0, 1]}")
    print(f"  False Negatives: {cm[1, 0]}")
    print(f"  True Positives:  {cm[1, 1]}")

# ============================================================================
# 8. SAVE RESULTS
# ============================================================================
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

results_df_display.to_csv('classification_results.csv', index=False)
print("✓ Results saved to 'classification_results.csv'")

# Save best model info
with open('best_model_info.txt', 'w') as f:
    f.write(f"BEST MODEL: {best_result['Feature Set']} + {best_result['Classifier']}\n")
    f.write(f"Accuracy: {best_result['Accuracy']:.4f}\n")
    f.write(f"Precision: {best_result['Precision']:.4f}\n")
    f.write(f"Recall: {best_result['Recall']:.4f}\n")
    f.write(f"F1-Score: {best_result['F1-Score']:.4f}\n")

print("✓ Best model info saved to 'best_model_info.txt'")

print("\n" + "="*80)
print("✓ CLASSIFICATION PIPELINE COMPLETE")
print("="*80 + "\n")
