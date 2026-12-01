# VIVA GUIDE - SpamShield AI

Read this once fully, then run the app and the code yourself. Understanding beats memorising.

## 1. Introductions

**30 seconds:** "Our project is SpamShield AI. It is a web app that reads an SMS and tells whether it is Spam or Ham.
We trained a Logistic Regression model on 5,158 cleaned SMS messages using TF-IDF to turn text into numbers.
On a separate test set it reaches 98.77% accuracy with 96% spam precision and 94% recall. The app is built in Streamlit."

**2 minutes:** Spam SMS wastes time and can cause fraud. We take the public SMS Spam Collection (5,572 messages). We clean it
(remove 414 duplicates), split it 70:30, convert text to TF-IDF numbers, and train Logistic Regression. We also train Naive
Bayes to compare. We evaluate only on the 30% test data the model never saw. The trained pipeline is saved with Joblib. The
Streamlit app loads it and shows the prediction, spam probability, important words, and simple rule-based warning signs. It
also has batch CSV analysis, a metrics dashboard and a session history. Limitations: old English dataset, weak on Hinglish.

## 2. Architecture (say it in this order)

SMS text -> `app.py` (UI) -> `predictor.py` -> saved pipeline (TF-IDF -> Logistic Regression) -> probabilities -> result screen.
Training is separate: `spam.csv` -> `train_model.py` (clean, split, train, evaluate) -> `spam_pipeline.joblib` + `metrics.json`.

## 3. Folder walkthrough (what to open in VS Code)

1. `train_model.py` - show `main()`: load, split, fit, evaluate, save.
2. `utils.py` - show `load_and_clean_data()` and `sanitize_for_csv()`.
3. `predictor.py` - show `predict_message()` and `top_spam_words()`.
4. `app.py` - show the Analyze button block (calls `predictor.predict_message`).
5. `models/metrics.json` - proof that dashboard numbers are real.
6. `tests/test_predictor.py` - run `python -m pytest -q` (14 tests pass).

## 4. Concepts in simple words

- **Supervised learning:** learning from examples that already have correct labels (ham/spam).
- **Binary classification:** only two possible answers: Ham (0) or Spam (1).
- **NLP:** making computers work with human language. Here: turning SMS text into numbers.
- **TF-IDF:** Term Frequency x Inverse Document Frequency. A word scores high if it is frequent in this SMS but rare across
  all SMS. "prize" in "claim your prize now" scores high; "the" scores low.
- **Logistic Regression:** gives each word a weight, adds them up, and squashes the total into a probability (0 to 1) with
  the sigmoid function. Positive weight = spam-like word.
- **Naive Bayes:** uses word counts and Bayes' theorem; assumes words are independent ("naive"). Fast, good baseline.
- **Train-test split:** train on 70% (3,610), test on 30% (1,548). `stratify` keeps the spam ratio equal in both. `random_state=42`
  makes it repeatable.
- **Data leakage:** test information leaking into training. The old notebook fitted TF-IDF on ALL data before splitting, so the
  vectorizer had "seen" the test words. We fit TF-IDF inside a Pipeline on training data only. We also removed duplicate
  messages so the same SMS cannot be in both train and test.
- **Overfitting:** model memorises training data and fails on new data. We detect it by testing on unseen data.
- **Class imbalance:** only ~12% of messages are spam, so "always Ham" already gets 87.53% accuracy. Accuracy alone misleads.
- **Accuracy:** correct predictions / all predictions.
- **Precision (spam):** of messages we called spam, how many really were. High precision = few genuine SMS blocked.
- **Recall (spam):** of all real spam, how many we caught. High recall = little spam gets through.
- **F1-score:** balance of precision and recall.
- **Confusion matrix (our Logistic Regression):** TN=1348 (ham kept), FP=7 (genuine SMS wrongly marked spam, e.g. a friend's
  message), FN=12 (spam missed), TP=181 (spam caught).
- **Model serialization:** saving the trained model to a file (Joblib) so the app loads it without retraining. We save the whole
  Pipeline (TF-IDF + classifier) in one file so they can never mismatch.
- **How Streamlit connects:** `app.py` loads the pipeline once with `@st.cache_resource`, then calls `predict_message()` when
  the button is clicked.

## 5. Our actual results (do not exaggerate)

| | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|---|
| Logistic Regression | 98.77% | 96.28% | 93.78% | 95.01% |
| Naive Bayes | 95.74% | 100% | 65.80% | 79.37% |

Why Logistic Regression is the main model: much higher recall (catches more spam) and F1. Naive Bayes never blocked a
genuine message (precision 100%) but missed 66 spam messages.

Tuning honesty: with default settings Logistic Regression had only 71.5% spam recall. We then chose `C=10` and
`class_weight="balanced"` using 5-fold cross-validation on the TRAINING data only, not the test data. Say this clearly.

Known weaknesses seen in our tests: a legitimate-looking OTP message ("123456 is your OTP for login. Do not share this
code with anyone.") was predicted Spam (56%), and a Hinglish prize scam ("Aapne 10 lakh ka inaam jeeta hai...") was predicted
Ham. This shows the dataset limitation: it is old English SMS.

## 6. Code explained line by line

**train_model.py (main parts)**
```python
df, info = utils.load_and_clean_data()          # read CSV, keep 2 columns, remove duplicates, map ham/spam to 0/1
X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.30, random_state=42, stratify=df["label"])
# split RAW text first (before TF-IDF) -> no leakage; 30% for testing; same split every run; same spam ratio in both parts
make_pipeline(LogisticRegression(...))          # Pipeline = TfidfVectorizer(max_features=5000) then classifier
lr_pipeline.fit(X_train, y_train)               # TF-IDF learns vocabulary from training text only, then model learns weights
y_pred = pipeline.predict(X_test)               # test set is used ONLY here, for evaluation
joblib.dump(lr_pipeline, utils.MODEL_PATH)      # save one file containing both steps
```
**predictor.py**
```python
probs = pipeline.predict_proba([text])[0]       # [ham_prob, spam_prob]
spam_index = list(pipeline.classes_).index(1)   # find the column for class 1 (spam) instead of assuming
label = "Spam" if spam_prob >= 0.5 else "Ham"   # decision comes from the model's probability
contributions = row.toarray()[0] * clf.coef_[0] # TF-IDF value x word weight = how much each word pushed toward spam
```
**utils.py**: `sanitize_for_csv()` adds `'` before text starting with `= + - @` so Excel cannot run it as a formula
(CSV injection). `find_warning_signs()` uses simple keyword rules; it is only a hint, NOT the ML decision.

## 7. Likely viva questions (short answers)

1. **What is your project?** A spam SMS detector using TF-IDF and Logistic Regression with a Streamlit interface.
2. **Why Logistic Regression for a classification task?** Despite the name it is a classifier; it outputs a probability for two classes and is simple, fast and explainable.
3. **What is the dataset?** SMS Spam Collection: 5,572 messages, 4,825 ham and 747 spam.
4. **How did you clean the data?** Kept 2 columns, checked missing/empty, mapped labels, removed 414 duplicates -> 5,158 rows.
5. **Why remove duplicates?** An identical SMS in train and test would inflate the test score.
6. **Why latin-1 encoding?** The CSV is not UTF-8; latin-1 reads it without errors.
7. **What is TF-IDF?** A score that is high for words frequent in one message but rare overall.
8. **Why not just count words?** Counts over-reward common words like "the"; TF-IDF down-weights them.
9. **What does max_features=5000 mean?** Keep only the 5,000 most useful words as features.
10. **Why split 70:30?** To test on data the model never saw; 70% trains, 30% evaluates.
11. **What does stratify do?** Keeps the same spam percentage in both train and test.
12. **What was the data leakage in the old notebook?** TF-IDF was fitted on all data before the split.
13. **How did you fix it?** Split raw text first and fit TF-IDF inside a Pipeline on training data only.
14. **Why a Pipeline?** Keeps preprocessing and model together and consistent; prevents mismatched files.
15. **What is the sigmoid function?** Converts any number to a value between 0 and 1, used as probability.
16. **Why not trust accuracy alone?** 87.5% of messages are ham, so "always Ham" scores 87.5% while catching no spam.
17. **Precision vs recall?** Precision = how many flagged were truly spam; recall = how much spam was caught.
18. **Which matters more here?** Both. Low precision blocks genuine SMS; low recall lets spam through. F1 balances them.
19. **What is a false positive here?** A genuine SMS (for example from a friend) marked as Spam.
20. **What is a false negative here?** A spam SMS that the model calls Ham.
21. **Why add Naive Bayes?** As a standard text-classification baseline to compare against.
22. **Which is better and why?** Logistic Regression: recall 93.8% vs 65.8%, F1 95.0% vs 79.4%.
23. **Did you tune on the test set?** No. Tuning used 5-fold cross-validation on training data only.
24. **What is overfitting?** Memorising training data and failing on new data; we check using the unseen test set.
25. **What is Joblib / serialization?** Saving the trained pipeline to a file and loading it later.
26. **Why is the old vectorizer file unusable?** It was saved without being fitted (no vocabulary), so it cannot transform text.
27. **Are the rule-based warning signs the model's reasoning?** No. They are separate simple keyword hints. The model's own evidence is the word-contribution table.
28. **How is the probability computed?** `predict_proba` from Logistic Regression; spam probability is the column for class 1.
29. **Limitations?** Old English dataset, weak on Hinglish/regional languages, can miss new scam styles, some false alarms (like OTP messages).
30. **Future improvements?** Newer Indian multilingual data, better models, link safety checks, regular retraining.
31. **How do you protect CSV downloads?** Cells starting with `= + - @` get a leading `'` so spreadsheets do not run them.
32. **Is user data stored?** No. History lives only in the browser session.

## 8. Five-minute demo script

1. (30 s) Show folder in VS Code; mention app / train / predictor / utils split.
2. (30 s) Terminal: `python -m streamlit run app.py`.
3. (60 s) Scanner: click **Spam 1** > Analyze; point at probability bar, word table, warning signs. Then **Ham 1** > Analyze.
4. (45 s) Type your own message; also try an empty box to show validation.
5. (45 s) Batch tab: download sample CSV, upload it, show counts and download results.
6. (60 s) Analytics tab: dataset sizes, baseline, LR vs NB table, confusion matrix; explain FP and FN.
7. (30 s) History tab; open `train_model.py` and show the split-then-fit lines; mention `python -m pytest -q`.
