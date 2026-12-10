# Spam Message Classifier

A machine learning tool that classifies a text message (SMS, email body, or support ticket) as **Spam** or **Not Spam (Ham)**, with a Streamlit web app for instant predictions.

## Dataset

- **SMS Spam Collection** (UCI Machine Learning, via Kaggle)
- 5,572 labeled messages: about 4,825 ham (87%) and 747 spam (13%)
- The data is imbalanced, so F1-score, precision, and recall matter more than accuracy alone

## Preprocessing (NLTK)

Each message goes through these steps (`clean_text` function):

1. Lowercase the text
2. Remove URLs and HTML tags
3. Remove numbers and special characters
4. Tokenize (`word_tokenize`)
5. Remove English stop words
6. Lemmatize (`WordNetLemmatizer`)

Cleaned text is converted to numbers with **TF-IDF** (unigrams and bigrams, up to 5,000 features).

## Model

- **TF-IDF + Logistic Regression**, bundled in a scikit-learn `Pipeline`
- `class_weight="balanced"` so the model pays attention to the rarer spam class
- 80/20 train/test split (4,457 train, 1,115 test), stratified so both sets keep the same spam ratio
- Saved with `joblib` as `models/spam_model.pkl`

## Results (test set, 1,115 messages)

| Metric | Not Spam | Spam |
|---|---|---|
| Precision | 0.99 | 0.91 |
| Recall | 0.99 | 0.92 |
| F1-score | 0.99 | 0.91 |

**Overall accuracy: 97.67%**

### Confusion matrix

|  | Predicted Not Spam | Predicted Spam |
|---|---|---|
| **Actual Not Spam** | 952 | 14 |
| **Actual Spam** | 12 | 137 |

- 137 of 149 spam messages were caught (recall 0.92)
- 14 normal messages were wrongly flagged as spam (false alarms)
- 12 spam messages slipped through (missed spam)

## Error analysis

- **Missed spam:** casual-sounding spam, for example "FreeMsg Hey there darling it's been 3 week's now and no word back...", has no loud spam words, so the model treats it like a normal text.
- **False alarms:** ordinary messages such as "Call me da, i am waiting for your call." were flagged because the word "call" is common in spam.
- **Takeaway:** the model learns word patterns, not meaning.

## Limitations

- Numbers are removed during cleaning, so phone numbers (a strong spam signal) are lost. Keeping a "has a long number" feature could improve recall.
- Trained on short SMS text only, so performance on long emails is untested.

## Streamlit app

Features: multiline text input, Predict button, color-coded result (red = Spam, green = Not Spam), confidence score, and probability bars.

## How to run

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux

# 2. Install dependencies
python -m pip install pandas numpy scikit-learn nltk matplotlib seaborn joblib streamlit ipykernel

# 3. Run the notebook notebooks/spam_classifier.ipynb to train and save the model

# 4. Start the app (from the project root)
python -m streamlit run app.py
```

## Project structure

```
spam-classifier/
├── data/spam.csv
├── models/spam_model.pkl
├── notebooks/spam_classifier.ipynb
├── app.py
└── README.md
```

## Future improvements

- Fine-tune DistilBERT for higher accuracy
- Batch prediction by uploading a CSV file
- Add features such as message length and presence of a phone number
