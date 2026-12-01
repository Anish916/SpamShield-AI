"""
app.py - Streamlit user interface for SpamShield AI.

Run with:  python -m streamlit run app.py
All prediction logic lives in predictor.py and utils.py. This file only
draws the screens.
"""
from datetime import datetime

import pandas as pd
import streamlit as st

import predictor
import utils

st.set_page_config(page_title="SpamShield AI", page_icon="🛡️", layout="wide")

# ------------------------------------------------------------------ styling
NAVY, TEAL, RED, GREEN = "#0B2545", "#13A89E", "#D64545", "#2E9E5B"
st.markdown(f"""
<style>
.block-container {{ padding-top: 1.5rem; max-width: 1150px; }}
h1, h2, h3 {{ color: {NAVY}; }}
.hero {{ background: linear-gradient(120deg, {NAVY}, #134074 60%, {TEAL});
         padding: 1.6rem 2rem; border-radius: 14px; color: white; margin-bottom: 1rem; }}
.hero h1 {{ color: white; margin: 0; font-size: 2rem; }}
.hero p {{ margin: .3rem 0 0 0; opacity: .9; }}
.card {{ background: #F7F9FC; border: 1px solid #E1E7EF; border-radius: 12px; padding: 1rem 1.2rem; }}
.result-spam {{ background: #FDECEC; border-left: 8px solid {RED}; border-radius: 10px; padding: 1rem 1.2rem; }}
.result-ham  {{ background: #E8F6EE; border-left: 8px solid {GREEN}; border-radius: 10px; padding: 1rem 1.2rem; }}
.result-spam h2 {{ color: {RED}; margin: 0; }}
.result-ham h2 {{ color: {GREEN}; margin: 0; }}
.bar-wrap {{ background: #E1E7EF; border-radius: 8px; height: 16px; overflow: hidden; margin: .4rem 0 .2rem 0; }}
.bar-fill {{ height: 100%; }}
.small {{ color: #5B6B82; font-size: .85rem; }}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🛡️ SpamShield AI</h1>
  <p>Intelligent SMS Detection System | TF-IDF + Logistic Regression</p>
</div>
""", unsafe_allow_html=True)


# ------------------------------------------------------------ cached loading
@st.cache_resource
def get_pipeline():
    return predictor.load_pipeline()


@st.cache_data
def get_metrics():
    return predictor.load_metrics()


pipeline = get_pipeline()
metrics = get_metrics()

# Session state: history of predictions (kept only while the browser tab is open)
if "history" not in st.session_state:
    st.session_state.history = []
if "sms_text" not in st.session_state:
    st.session_state.sms_text = ""

EXAMPLES = {
    "Spam 1": "Congratulations! You have won a ₹50,000 lottery. Click here to claim your prize now!",
    "Spam 2": "URGENT! Your account is blocked. Verify now at http://secure-pay-update.xyz to avoid closure.",
    "Ham 1": "Hey, are we meeting at the library at 5 PM?",
    "Ham 2": "123456 is your OTP for login. Do not share it with anyone.",
}


def set_example(text):
    st.session_state.sms_text = text


def clear_text():
    st.session_state.sms_text = ""


def probability_bar(spam_prob):
    pct = spam_prob * 100
    color = RED if spam_prob >= 0.5 else GREEN
    st.markdown(f"""
    <div class="small">Spam probability: <b>{pct:.1f}%</b></div>
    <div class="bar-wrap"><div class="bar-fill" style="width:{pct:.1f}%; background:{color};"></div></div>
    """, unsafe_allow_html=True)


tab_scan, tab_batch, tab_dash, tab_hist, tab_about = st.tabs(
    ["🔍 SMS Scanner", "📂 Batch Analysis", "📊 Model Analytics", "🕘 History", "ℹ️ About"])

# ===================================================== A + B: SMS Scanner
with tab_scan:
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Check an SMS message")
        st.caption("Try an example or paste your own message:")
        ex_cols = st.columns(len(EXAMPLES))
        for col, (name, text) in zip(ex_cols, EXAMPLES.items()):
            col.button(name, on_click=set_example, args=(text,), width="stretch")

        message = st.text_area("SMS text", key="sms_text", height=160,
                               placeholder="Paste the SMS message here...",
                               label_visibility="collapsed")
        st.caption(f"Characters: {len(message)} / {utils.MAX_MESSAGE_CHARS}")
        b1, b2 = st.columns([2, 1])
        analyze = b1.button("Analyze Message", type="primary", width="stretch")
        b2.button("Clear", on_click=clear_text, width="stretch")

    with right:
        st.subheader("Result")
        if analyze:
            valid, error = utils.validate_message(message)
            if not valid:
                st.warning(error)
            else:
                result = predictor.predict_message(pipeline, message)
                st.session_state.history.insert(0, {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Message": message[:120],
                    "Prediction": result["label"],
                    "Spam probability": round(result["spam_probability"], 4),
                })
                st.session_state.history = st.session_state.history[:50]

                css = "result-spam" if result["label"] == "Spam" else "result-ham"
                icon = "🚨" if result["label"] == "Spam" else "✅"
                st.markdown(f'<div class="{css}"><h2>{icon} {result["label"].upper()}</h2>'
                            f'<span class="small">Prediction made by the trained ML model</span></div>',
                            unsafe_allow_html=True)
                probability_bar(result["spam_probability"])
                m1, m2 = st.columns(2)
                m1.metric("Spam probability", f"{result['spam_probability']*100:.1f}%")
                m2.metric("Ham probability", f"{result['ham_probability']*100:.1f}%")
                st.caption("This probability is the model's estimate. It is not a guarantee "
                           "that a message is safe or fraudulent.")

                # ---- Section B: explanations
                st.markdown("##### Why did the model decide this?")
                words = predictor.top_spam_words(pipeline, message)
                if words:
                    st.write("Words that pushed the Logistic Regression score toward **spam** "
                             "(TF-IDF value × model coefficient):")
                    st.dataframe(pd.DataFrame(words, columns=["Word", "Contribution"]).round(3),
                                 hide_index=True, width="stretch")
                else:
                    st.write("No words in this message pushed the score toward spam.")

                st.markdown("##### Simple warning signs (rule-based, separate from the ML model)")
                signs = utils.find_warning_signs(message)
                if signs:
                    for s in signs:
                        # Matched text is shown as plain text, so links are not clickable.
                        st.write(f"⚠️ **{s['sign']}**: " + ", ".join(f"`{m}`" for m in s["matched"]))
                else:
                    st.write("No common warning signs were found by the simple rules.")

                if utils.looks_like_otp(message):
                    st.info("This looks like an OTP message. Real OTP messages are normal, but "
                            "never share the code with anyone, even if they say they are from your bank.")

                st.markdown("##### Safety advice")
                if result["label"] == "Spam":
                    st.write("- Do not click any link or reply to this message.\n"
                             "- Never share OTP, PIN, card or bank details.\n"
                             "- Block the sender and report it to your telecom provider (for India, forward to 1909).")
                else:
                    st.write("- The model found no strong spam pattern, but stay careful.\n"
                             "- If a message asks for money or personal details, verify the sender another way.")
        else:
            st.info("Enter a message and click **Analyze Message**.")

# ===================================================== C: Batch analysis
with tab_batch:
    st.subheader("Batch SMS analysis")
    st.write("Upload a CSV file with a column named **message**. "
             f"Limits: {utils.MAX_UPLOAD_MB} MB and {utils.MAX_BATCH_ROWS} messages.")
    sample_csv = open(utils.SAMPLE_PATH, "rb").read()
    st.download_button("Download sample CSV template", sample_csv, "sample_messages.csv", "text/csv")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        messages, notes, error = predictor.read_batch_csv(uploaded)
        if error:
            st.error(error)
        else:
            for n in notes:
                st.warning(n)
            out = predictor.predict_batch(pipeline, messages)
            n_spam = int((out["prediction"] == "Spam").sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Total messages", len(out))
            c2.metric("Spam", n_spam)
            c3.metric("Ham", len(out) - n_spam)
            st.bar_chart(pd.DataFrame({"Count": [len(out) - n_spam, n_spam]},
                                      index=["Ham", "Spam"]), color=TEAL, height=260)
            st.dataframe(out, hide_index=True, width="stretch")
            safe_csv = utils.sanitize_dataframe(out).to_csv(index=False).encode("utf-8")
            st.download_button("Download results (CSV)", safe_csv, "spamshield_results.csv", "text/csv")

# ===================================================== D: Model analytics
with tab_dash:
    st.subheader("Model analytics")
    st.caption("All numbers below were measured by train_model.py on the held-out test set.")
    ds, sp = metrics["dataset"], metrics["split"]
    lr, nb = metrics["results"]["logistic_regression"], metrics["results"]["naive_bayes"]

    c = st.columns(4)
    c[0].metric("Original messages", ds["original_rows"])
    c[1].metric("After cleaning", ds["cleaned_rows"], f"-{ds['original_rows']-ds['cleaned_rows']} duplicates")
    c[2].metric("Training set (70%)", sp["train_size"])
    c[3].metric("Testing set (30%)", sp["test_size"])

    d1, d2 = st.columns(2)
    with d1:
        st.image(str(utils.ASSETS_DIR / "dataset_distribution.png"))
    with d2:
        st.markdown(f"**Cleaned data:** {ds['cleaned_ham']} ham and {ds['cleaned_spam']} spam messages.")
        st.markdown(f"**Majority-class baseline accuracy:** {metrics['majority_baseline_accuracy']*100:.2f}%")
        st.write("A model that always says 'Ham' already gets this accuracy, so accuracy alone is not "
                 "enough. We also check precision, recall and F1-score for the spam class.")

    st.markdown("#### Logistic Regression (main model) vs Multinomial Naive Bayes")
    comp = pd.DataFrame({
        "Metric": ["Accuracy", "Spam precision", "Spam recall", "Spam F1-score"],
        "Logistic Regression": [lr["accuracy"], lr["spam_precision"], lr["spam_recall"], lr["spam_f1"]],
        "Naive Bayes": [nb["accuracy"], nb["spam_precision"], nb["spam_recall"], nb["spam_f1"]],
    })
    st.dataframe(comp.style.format({"Logistic Regression": "{:.4f}", "Naive Bayes": "{:.4f}"}),
                 hide_index=True, width="stretch")
    best = metrics["tuning"]["best_params"]
    st.caption(f"Logistic Regression settings chosen by 5-fold cross-validation on the training data only: "
               f"C={best['C']}, class_weight={best['class_weight']}. Naive Bayes uses default settings.")

    m1, m2 = st.columns(2)
    m1.image(str(utils.ASSETS_DIR / "confusion_matrix_logistic_regression.png"))
    m2.image(str(utils.ASSETS_DIR / "confusion_matrix_naive_bayes.png"))
    (tn, fp), (fn, tp) = lr["confusion_matrix"]
    st.write(f"**Logistic Regression:** TN={tn} (ham correctly kept), FP={fp} (ham wrongly marked spam), "
             f"FN={fn} (spam missed), TP={tp} (spam caught).")
    with st.expander("Classification report (Logistic Regression)"):
        st.code(lr["classification_report_text"])
    with st.expander("What do these metrics mean?"):
        st.markdown("""
- **Accuracy:** share of all messages classified correctly.
- **Precision (spam):** of the messages marked spam, how many really were spam.
- **Recall (spam):** of all real spam messages, how many we caught.
- **F1-score:** balance of precision and recall.
- **False positive:** a genuine message marked as spam (the user may miss it).
- **False negative:** a spam message that gets through.
""")

# ===================================================== E: History
with tab_hist:
    st.subheader("Prediction history (this session only)")
    st.caption("Messages are kept only in this browser session and are not saved to disk.")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True, width="stretch")
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No predictions yet. Analyze a message in the SMS Scanner tab.")

# ===================================================== F: About
with tab_about:
    st.subheader("About the project")
    st.markdown("""
**Problem:** Spam SMS messages waste time and can lead to fraud. This project classifies an SMS as
**Spam** (unwanted, misleading or possibly fraudulent) or **Ham** (normal message).

**Objectives:** build a supervised ML classifier, evaluate it honestly, and present it in a simple web app.

**Technology stack:** Python, Pandas, NumPy, Scikit-learn, Joblib, Matplotlib, Streamlit.

**How TF-IDF works:** it turns text into numbers. A word gets a high score if it appears often in one
message but rarely in other messages. In "claim your free prize now", the words *claim* and *prize* get
high scores because they are rare in normal messages, while very common words get low scores.

**How Logistic Regression works:** it gives each word a weight. Spam-like words get positive weights and
normal words get negative weights. The weighted sum is converted into a probability between 0 and 1.

**Why Naive Bayes is included:** it is a fast, popular text classifier, so we use it to compare with Logistic Regression.

**Architecture:** SMS text → saved pipeline (TF-IDF → Logistic Regression) → probability → result screen.
The model is trained once by `train_model.py` and loaded by the app.

**Limitations:**
- Trained on an old English SMS dataset, so new scam styles may be missed.
- Hinglish and regional-language messages are not well supported.
- Short or unusual messages can be misclassified; recall on spam is below 100%.

**Future improvements:** a larger and newer Indian SMS dataset, multilingual support, and checking links with a safe-browsing service.
""")
    st.markdown("**University:** D Y Patil International University, Akurdi, Pune  \n"
                "**School:** School of Computer Science Engineering and Applications  \n"
                "**Course:** B.Tech. CSE, Semester V | **Subject:** Foundation of Artificial Intelligence & Machine Learning (CSE3001P)  \n"
                "**Academic Year:** 2026-27 | **Project Guide:** Ms. Akanksha Shewale")
    st.markdown("**Group members:**")
    st.table(pd.DataFrame({"Sr. No.": [1, 2, 3, 4],
                           "Name": ["[Student 1 Name]", "[Student 2 Name]", "[Student 3 Name]", "[Student 4 Name]"],
                           "PRN": ["[Student 1 PRN]", "[Student 2 PRN]", "[Student 3 PRN]", "[Student 4 PRN]"]}))
