"""Tests for SpamShield AI. Run from the project folder:  python -m pytest -q"""
import io
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predictor
import utils


@pytest.fixture(scope="module")
def pipeline():
    return joblib.load(utils.MODEL_PATH)


def test_dataset_loading_and_cleaning():
    df, info = utils.load_and_clean_data()
    assert info["original_rows"] == 5572
    assert info["original_ham"] == 4825 and info["original_spam"] == 747
    assert list(df.columns) == ["label", "message"]
    assert df["message"].is_unique
    assert set(df["label"].unique()) == {0, 1}
    assert info["cleaned_rows"] == len(df)


def test_pipeline_has_fitted_vectorizer(pipeline):
    assert hasattr(pipeline.named_steps["tfidf"], "idf_")
    assert list(pipeline.classes_) == [0, 1]


def test_spam_prediction(pipeline):
    r = predictor.predict_message(pipeline, "Congratulations! You have won a ₹50,000 lottery. Click here to claim your prize now!")
    assert r["label"] == "Spam"


def test_ham_prediction(pipeline):
    r = predictor.predict_message(pipeline, "Hey, are we meeting at the library at 5 PM?")
    assert r["label"] == "Ham"


def test_probabilities_add_up(pipeline):
    r = predictor.predict_message(pipeline, "Free entry in a weekly competition, text WIN now")
    assert 0 <= r["spam_probability"] <= 1
    assert r["spam_probability"] + r["ham_probability"] == pytest.approx(1.0)


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
def test_empty_input_rejected(text):
    assert utils.validate_message(text)[0] is False


def test_long_text_rejected_and_unicode_ok(pipeline):
    assert utils.validate_message("a" * (utils.MAX_MESSAGE_CHARS + 1))[0] is False
    r = predictor.predict_message(pipeline, "आपने ₹10,000 जीते हैं 🎉 click now")
    assert r["label"] in ("Spam", "Ham")


def test_batch_prediction(pipeline):
    out = predictor.predict_batch(pipeline, ["Win a free prize now!!!", "See you at 5 pm"])
    assert list(out.columns) == ["message", "prediction", "spam_probability", "ham_probability"]
    assert len(out) == 2


def _upload(text):
    f = io.BytesIO(text.encode("utf-8"))
    f.size = len(text)
    return f


def test_batch_csv_valid_and_invalid():
    msgs, notes, err = predictor.read_batch_csv(_upload("id,message\n1,hello\n2,\n3,win prize\n"))
    assert err is None and len(msgs) == 2 and notes
    assert predictor.read_batch_csv(_upload("text\nhello\n"))[2] is not None   # missing column
    assert predictor.read_batch_csv(_upload("message\n\n\n"))[2] is not None   # all empty
    assert predictor.read_batch_csv(_upload(""))[2] is not None                # empty file


def test_csv_formula_injection_protection():
    df = pd.DataFrame({"message": ["=HYPERLINK(\"http://x\")", "+1+1", "-2", "@SUM(A1)", "normal"]})
    safe = utils.sanitize_dataframe(df)
    assert all(v.startswith("'") for v in safe["message"][:4])
    assert safe["message"][4] == "normal"


def test_metrics_available():
    with open(utils.METRICS_PATH, encoding="utf-8") as f:
        m = json.load(f)
    lr = m["results"]["logistic_regression"]
    assert 0 < lr["accuracy"] <= 1
    assert m["split"]["train_size"] + m["split"]["test_size"] == m["dataset"]["cleaned_rows"]


def test_app_starts():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    assert not at.exception
