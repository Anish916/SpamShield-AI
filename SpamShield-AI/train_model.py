"""
train_model.py - trains the spam detection models and saves the results.

Run from the project folder:   python train_model.py

Steps
1. Load and clean the dataset
2. Split the RAW messages 70:30 (stratified, random_state=42)
3. Build pipelines: TF-IDF -> classifier (TF-IDF is fitted on training data only)
4. Train Logistic Regression (main) and Multinomial Naive Bayes (comparison)
5. Evaluate both on the held-out test set
6. Save the pipeline, metrics.json and chart images
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")                      # draw charts without opening a window
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

import utils

NAVY, TEAL, RED, GREEN = "#0B2545", "#13A89E", "#D64545", "#2E9E5B"


def make_pipeline(classifier):
    """TF-IDF (max 5000 words) followed by a classifier."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000)),
        ("clf", classifier),
    ])


def evaluate(pipeline, X_test, y_test):
    """Return a dictionary of metrics measured on the test set."""
    y_pred = pipeline.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=[1], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "spam_precision": float(precision[0]),
        "spam_recall": float(recall[0]),
        "spam_f1": float(f1[0]),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["ham", "spam"], output_dict=True, zero_division=0),
        "classification_report_text": classification_report(
            y_test, y_pred, target_names=["ham", "spam"], zero_division=0),
    }


def save_charts(info, results):
    """Save the dataset distribution chart and confusion matrix images."""
    utils.ASSETS_DIR.mkdir(exist_ok=True)

    # Dataset distribution (after cleaning)
    fig, ax = plt.subplots(figsize=(5, 3.4), dpi=200)
    bars = ax.bar(["Ham", "Spam"], [info["cleaned_ham"], info["cleaned_spam"]],
                  color=[GREEN, RED], width=0.55)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 40, int(b.get_height()),
                ha="center", fontweight="bold", color=NAVY)
    ax.set_ylabel("Number of messages")
    ax.set_title("Dataset Distribution (after cleaning)", color=NAVY, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(utils.ASSETS_DIR / "dataset_distribution.png")
    plt.close(fig)

    # Confusion matrices
    for key, name in [("logistic_regression", "Logistic Regression"),
                      ("naive_bayes", "Multinomial Naive Bayes")]:
        cm = np.array(results[key]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=200)
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["Ham", "Spam"])
        ax.set_yticks([0, 1], ["Ham", "Spam"])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
        ax.set_title(f"Confusion Matrix - {name}", color=NAVY, fontweight="bold", fontsize=10)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16, fontweight="bold",
                        color="white" if cm[i, j] > cm.max() / 2 else NAVY)
        fig.tight_layout()
        fig.savefig(utils.ASSETS_DIR / f"confusion_matrix_{key}.png")
        plt.close(fig)


def main():
    # 1. Load and clean
    df, info = utils.load_and_clean_data()
    print(f"Original rows: {info['original_rows']}  ->  Cleaned rows: {info['cleaned_rows']}")

    # 2. Split RAW text first (before TF-IDF) to avoid data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=0.30, random_state=42, stratify=df["label"])
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")

    # 3. Small tuning of Logistic Regression using ONLY the training data.
    #    5-fold cross-validation picks C and class_weight by spam F1-score.
    #    The test set is not used here at all.
    search = GridSearchCV(
        make_pipeline(LogisticRegression(max_iter=1000)),
        param_grid={"clf__C": [1, 10, 100], "clf__class_weight": [None, "balanced"]},
        scoring="f1", cv=StratifiedKFold(5, shuffle=True, random_state=42))
    search.fit(X_train, y_train)
    best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    print("Best Logistic Regression settings (from training CV):", best_params,
          f"CV F1={search.best_score_:.4f}")
    cv_table = [{"C": p["clf__C"], "class_weight": str(p["clf__class_weight"]),
                 "cv_spam_f1": float(m)}
                for p, m in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])]

    # 4. Train the final models on the full training set
    lr_pipeline = make_pipeline(LogisticRegression(max_iter=1000, **best_params))
    nb_pipeline = make_pipeline(MultinomialNB())     # default settings
    lr_pipeline.fit(X_train, y_train)
    nb_pipeline.fit(X_train, y_train)

    # 5. Evaluate on the untouched test set
    results = {
        "logistic_regression": evaluate(lr_pipeline, X_test, y_test),
        "naive_bayes": evaluate(nb_pipeline, X_test, y_test),
    }
    majority_baseline = float(max((y_test == 0).mean(), (y_test == 1).mean()))

    metrics = {
        "dataset": info,
        "split": {"train_size": int(len(X_train)), "test_size": int(len(X_test)),
                  "train_spam": int(y_train.sum()), "test_spam": int(y_test.sum()),
                  "test_ratio": 0.30, "random_state": 42, "stratified": True},
        "majority_baseline_accuracy": majority_baseline,
        "tfidf_max_features": 5000,
        "tuning": {"method": "5-fold CV on training data only", "scoring": "spam F1",
                   "best_params": {k: (None if v is None else v) for k, v in best_params.items()},
                   "cv_results": cv_table},
        "results": results,
    }

    # 6. Save everything
    utils.MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(lr_pipeline, utils.MODEL_PATH)
    joblib.dump(nb_pipeline, utils.NB_MODEL_PATH)
    with open(utils.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    save_charts(info, results)

    for name, r in results.items():
        print(f"\n{name}: accuracy={r['accuracy']:.4f} precision={r['spam_precision']:.4f} "
              f"recall={r['spam_recall']:.4f} f1={r['spam_f1']:.4f}")
        print(r["classification_report_text"])
        print("confusion matrix [[TN, FP], [FN, TP]]:", r["confusion_matrix"])
    print(f"\nMajority-class baseline accuracy: {majority_baseline:.4f}")
    print("Saved:", utils.MODEL_PATH)


if __name__ == "__main__":
    main()
