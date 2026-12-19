# Amazon Product Review Sentiment Analysis

Binary sentiment classifier (**Positive** vs. **Negative**) trained on Amazon product reviews using **Python**, **Pandas**, **NumPy**, **Scikit-learn**, and **Matplotlib**.

## Dataset & Preprocessing
- **Source:** `test.ft.txt.csv` (bzip2-compressed FastText format, 400,000 rows, balanced 50/50 split: 200k negative, 200k positive)
- **Cleaning:** Decompressed with `bz2`, parsed `__label__1` / `__label__2`, removed empty/duplicate rows, normalized URLs/HTML/punctuation
- **Split:** Stratified 80/20 train/test split (80,000 test reviews)

## Model & Evaluation
- **Pipeline:** `TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True, min_df=2)` + `LogisticRegression(max_iter=1000, C=2.0)`
- **Accuracy:** **0.9255**
- **F1-Score:** **0.9255** (macro & weighted precision/recall/F1: 0.93)
- **Top Positive N-Grams:** `great`, `excellent`, `awesome`, `perfect`, `amazing`, `wonderful`, `not bad`, `fantastic`, `better than`, `good`
- **Top Negative N-Grams:** `disappointing`, `not`, `boring`, `not worth`, `poor`, `disappointment`, `worst`, `disappointed`, `terrible`, `horrible`

![Amazon Review Sentiment Confusion Matrix](confusion_matrix.png)

## Sample Predictions
- *"Great sound quality and fast shipping, easily worth it."* → **Positive (1.00)**
- *"Stopped working after two days, terrible build quality."* → **Negative (1.00)**
- *"Not bad for the price, though the cable feels short."* → **Positive (0.84)**