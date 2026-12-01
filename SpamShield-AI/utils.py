"""
utils.py - small helper functions used by the training script and the app.

Contents
1. Paths (relative to the project folder, so it works on any computer)
2. Data loading and cleaning
3. Input validation for SMS text
4. Rule-based warning signs (NOT the ML decision)
5. CSV formula-injection protection for downloads
"""
from pathlib import Path
import re

import pandas as pd

# ---------------------------------------------------------------- 1. Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "spam.csv"
SAMPLE_PATH = BASE_DIR / "data" / "sample_messages.csv"
MODEL_PATH = BASE_DIR / "models" / "spam_pipeline.joblib"
NB_MODEL_PATH = BASE_DIR / "models" / "naive_bayes_pipeline.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
ASSETS_DIR = BASE_DIR / "assets"

MAX_MESSAGE_CHARS = 1000      # SMS are short; longer text is rejected
MAX_UPLOAD_MB = 2             # batch CSV size limit
MAX_BATCH_ROWS = 5000         # batch CSV row limit


# ------------------------------------------- 2. Data loading and cleaning
def load_and_clean_data(path=DATA_PATH):
    """Load spam.csv and return (clean_df, info).

    clean_df has two columns: message (text) and label (0 = ham, 1 = spam).
    info is a dictionary with the sizes before and after cleaning.
    """
    # The file is not UTF-8, so we use latin-1 encoding.
    raw = pd.read_csv(path, encoding="latin-1")

    # Keep only the first two columns (v1 = label, v2 = message).
    # The other three columns ("Unnamed: 2..4") are almost empty.
    df = raw.iloc[:, :2].copy()
    df.columns = ["label", "message"]

    info = {"original_rows": int(len(df))}
    info["original_ham"] = int((df["label"].str.strip().str.lower() == "ham").sum())
    info["original_spam"] = int((df["label"].str.strip().str.lower() == "spam").sum())

    # Remove missing values and empty / whitespace-only messages.
    df = df.dropna(subset=["label", "message"])
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["message"] != ""]

    # Make labels consistent and map ham -> 0, spam -> 1.
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])]
    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    # Remove duplicate messages. If the same text were present in both the
    # training and testing sets, the test score would be too optimistic.
    info["duplicates_removed"] = int(df["message"].duplicated().sum())
    df = df.drop_duplicates(subset="message", keep="first").reset_index(drop=True)

    info["cleaned_rows"] = int(len(df))
    info["cleaned_ham"] = int((df["label"] == 0).sum())
    info["cleaned_spam"] = int((df["label"] == 1).sum())
    return df, info


# --------------------------------------------------- 3. Input validation
def validate_message(text):
    """Return (is_valid, error_message) for one SMS typed by the user."""
    if text is None or not str(text).strip():
        return False, "Please enter an SMS message. The box is empty."
    if len(text) > MAX_MESSAGE_CHARS:
        return False, (f"The message has {len(text)} characters. "
                       f"Please keep it under {MAX_MESSAGE_CHARS} characters.")
    return True, ""


# ------------------------------------------ 4. Rule-based warning signs
# These simple keyword rules only show WARNING SIGNS to the user.
# The final Spam / Ham decision always comes from the trained ML model.
WARNING_RULES = {
    "Lottery or prize offer": ["won", "winner", "prize", "lottery", "reward",
                               "congratulations", "claim", "free gift", "jackpot"],
    "Urgent request": ["urgent", "immediately", "hurry", "act now", "last chance",
                       "expires", "before midnight", "within 24 hours", "today only"],
    "Asks for personal or financial details": ["bank details", "account number", "pin",
                                              "password", "cvv", "card number",
                                              "aadhaar", "pan card", "verify your account"],
    "Promotional language": ["offer", "discount", "free", "cash", "buy now",
                             "sale", "limited time", "bonus", "exclusive"],
}
LINK_PATTERN = re.compile(r"(https?://|www\.|\b[a-z0-9-]+\.(com|in|net|org|xyz|top|club|info|ly)\b)",
                          re.IGNORECASE)
OTP_PATTERN = re.compile(r"\b(otp|one[- ]time password|verification code)\b", re.IGNORECASE)


def find_warning_signs(text):
    """Return a list of simple warning signs found in the message."""
    lower = text.lower()
    signs = []
    for sign, words in WARNING_RULES.items():
        found = [w for w in words if re.search(r"\b" + re.escape(w) + r"\b", lower)]
        if found:
            signs.append({"sign": sign, "matched": found})
    if LINK_PATTERN.search(text):
        signs.append({"sign": "Contains a link or web address",
                      "matched": [m.group(0) for m in LINK_PATTERN.finditer(text)][:3]})
    return signs


def looks_like_otp(text):
    """True if the text looks like an OTP / verification message."""
    return bool(OTP_PATTERN.search(text))


# --------------------------------- 5. CSV formula-injection protection
def sanitize_for_csv(value):
    """Stop Excel / Sheets from running a cell as a formula.

    A text cell starting with = + - @ (or a tab / carriage return) can be
    treated as a formula by spreadsheet programs. We add a single quote
    in front so it is shown as plain text.
    """
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def sanitize_dataframe(df):
    """Apply sanitize_for_csv to every text cell of a DataFrame copy."""
    safe = df.copy()
    for col in safe.columns:
        if safe[col].dtype == object or str(safe[col].dtype).startswith("str"):
            safe[col] = safe[col].map(sanitize_for_csv)
    return safe
