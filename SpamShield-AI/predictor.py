"""
predictor.py - prediction logic (no user-interface code here).

The saved pipeline contains TF-IDF + Logistic Regression, so one call to
pipeline.predict_proba(...) does both steps in the right order.
"""
import json

import joblib
import numpy as np
import pandas as pd

import utils


def load_pipeline():
    """Load the saved pipeline. If the file is missing or was saved with a
    different scikit-learn version, retrain it once from data/spam.csv."""
    try:
        return joblib.load(utils.MODEL_PATH)
    except Exception:
        import train_model            # retrain and save a fresh model
        train_model.main()
        return joblib.load(utils.MODEL_PATH)


def load_metrics():
    """Read the evaluation results saved by train_model.py."""
    with open(utils.METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


def predict_message(pipeline, text, threshold=0.5):
    """Classify one SMS. Returns label, spam_probability and ham_probability."""
    probs = pipeline.predict_proba([text])[0]
    # classes_ is [0, 1] -> look up the column for spam (1) instead of assuming.
    spam_index = list(pipeline.classes_).index(1)
    spam_prob = float(probs[spam_index])
    ham_prob = float(1.0 - spam_prob)
    label = "Spam" if spam_prob >= threshold else "Ham"
    return {"label": label, "spam_probability": spam_prob, "ham_probability": ham_prob}


def top_spam_words(pipeline, text, n=6):
    """Words in this SMS that pushed the Logistic Regression score toward spam.

    contribution = TF-IDF value of the word x model coefficient of the word.
    Only words known to the model's vocabulary can appear here.
    """
    tfidf, clf = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    row = tfidf.transform([text])
    words = np.array(tfidf.get_feature_names_out())
    contributions = row.toarray()[0] * clf.coef_[0]
    order = np.argsort(contributions)[::-1][:n]
    return [(words[i], float(contributions[i])) for i in order if contributions[i] > 0]


def predict_batch(pipeline, messages):
    """Classify a list of messages. Returns a DataFrame with probabilities."""
    spam_index = list(pipeline.classes_).index(1)
    spam_probs = pipeline.predict_proba(list(messages))[:, spam_index]
    return pd.DataFrame({
        "message": list(messages),
        "prediction": np.where(spam_probs >= 0.5, "Spam", "Ham"),
        "spam_probability": np.round(spam_probs, 4),
        "ham_probability": np.round(1 - spam_probs, 4),
    })


def read_batch_csv(uploaded_file):
    """Read and validate an uploaded CSV. Returns (messages_list, notes, error)."""
    size_mb = getattr(uploaded_file, "size", 0) / (1024 * 1024)
    if size_mb > utils.MAX_UPLOAD_MB:
        return None, [], f"File is {size_mb:.1f} MB. The limit is {utils.MAX_UPLOAD_MB} MB."
    try:
        try:
            df = pd.read_csv(uploaded_file, encoding="utf-8")
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding="latin-1")
    except Exception:
        return None, [], "This file could not be read as a CSV. Please use the sample template."
    # Find a column called "message" (any capital letters allowed).
    match = [c for c in df.columns if str(c).strip().lower() == "message"]
    if not match:
        return None, [], "The CSV must have a column named 'message'."
    notes = []
    msgs = df[match[0]]
    empty = msgs.isna() | (msgs.astype(str).str.strip() == "")
    if empty.sum():
        notes.append(f"{int(empty.sum())} empty message(s) were skipped.")
    msgs = msgs[~empty].astype(str)
    too_long = msgs.str.len() > utils.MAX_MESSAGE_CHARS
    if too_long.sum():
        notes.append(f"{int(too_long.sum())} message(s) longer than {utils.MAX_MESSAGE_CHARS} characters were skipped.")
    msgs = msgs[~too_long]
    if len(msgs) == 0:
        return None, notes, "No valid messages were found in the file."
    if len(msgs) > utils.MAX_BATCH_ROWS:
        notes.append(f"Only the first {utils.MAX_BATCH_ROWS} messages were analysed.")
        msgs = msgs.iloc[:utils.MAX_BATCH_ROWS]
    return msgs.tolist(), notes, None
