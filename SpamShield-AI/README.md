# SpamShield AI - Intelligent SMS Detection System

B.Tech CSE, Semester V | Foundation of AI & ML (CSE3001P) | D Y Patil International University, Akurdi, Pune | 2026-27
Guide: Ms. Akanksha Shewale

A Streamlit web app that classifies an SMS as **Spam** or **Ham** using **TF-IDF + Logistic Regression**
(Multinomial Naive Bayes is trained for comparison). Everything runs offline and is free.

## Results (measured on the held-out 30% test set, 1548 messages)

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|---|
| Logistic Regression (main) | 98.77% | 96.28% | 93.78% | 95.01% |
| Multinomial Naive Bayes | 95.74% | 100.00% | 65.80% | 79.37% |

Majority-class baseline accuracy: 87.53%. Dataset: 5,572 messages (4,825 ham, 747 spam); 414 duplicates removed
-> 5,158 messages (4,516 ham, 642 spam). These numbers are NOT the old notebook's 95.99%; that notebook fitted
TF-IDF before splitting (data leakage) and kept duplicates.

## Run on Windows (VS Code)

1. Extract the ZIP and open the `SpamShield-AI` folder in VS Code (File > Open Folder).
2. Open the terminal: Terminal > New Terminal (PowerShell).
3. Check Python (3.11, 3.12 or 3.13): `python --version`
4. Create a virtual environment: `python -m venv .venv`
5. Activate it: `.\.venv\Scripts\Activate.ps1`
   - If PowerShell blocks it, run once: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and activate again,
     or use Command Prompt (cmd) and run `.venv\Scripts\activate.bat`.
6. Install: `python -m pip install -r requirements.txt`
7. Run: `python -m streamlit run app.py`
8. Open http://localhost:8501 (it usually opens by itself).
9. Click **Spam 1** then **Analyze Message** (expect Spam). Click **Ham 1** then **Analyze Message** (expect Ham).

The trained model is already included, so no retraining is needed. To retrain: `python train_model.py`
To run tests: `python -m pytest -q`

## Troubleshooting

- `python is not recognized`: reinstall Python from python.org and tick "Add Python to PATH", then reopen VS Code.
- `No module named streamlit` (or similar): the virtual environment is not active, or step 6 was skipped.
- Model version mismatch or missing model file: the app retrains automatically from `data/spam.csv` on first start
  (takes a few seconds). You can also run `python train_model.py`.
- Port already in use: `python -m streamlit run app.py --server.port 8502`

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit screens only (Scanner, Batch, Analytics, History, About) |
| `train_model.py` | Cleans data, splits, trains both models, evaluates, saves model + metrics + charts |
| `predictor.py` | Loads the pipeline, predicts, probabilities, top words, batch CSV reading |
| `utils.py` | Paths, data cleaning, input validation, warning-sign rules, CSV formula protection |
| `models/spam_pipeline.joblib` | Saved Logistic Regression pipeline (TF-IDF + classifier in one file) |
| `models/naive_bayes_pipeline.joblib` | Saved Naive Bayes pipeline (comparison) |
| `models/metrics.json` | All evaluation results shown in the dashboard |
| `data/spam.csv` | SMS Spam Collection dataset |
| `data/sample_messages.csv` | Sample CSV template for batch analysis |
| `assets/` | Charts (and `screenshots/` captured from the running app in a headless browser) |
| `tests/test_predictor.py` | 14 automated tests |
| `VIVA_GUIDE.md` | Viva preparation |

## Credits and academic integrity

- Based on the group's existing project: https://github.com/URBANHUNTER107/ML-Projects/tree/main/SpamSMSDetection
- Dataset: SMS Spam Collection (Almeida and Hidalgo, UCI Machine Learning Repository).
- This version was developed with AI assistance (Claude). Please review the university's academic integrity
  rules and the report's declaration before signing.

## Privacy

Messages typed in the app are kept only in the browser session history. Nothing is written to disk or sent online.
Predictions are probabilities, not guarantees.
