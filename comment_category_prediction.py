from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CATEGORICAL_COLUMNS = ["race", "religion", "gender"]
REQUIRED_FEATURES = [
    "comment", "created_date", "upvote", "downvote", "emoticon_1",
    "emoticon_2", "emoticon_3", *CATEGORICAL_COLUMNS, "disability",
]


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create the structured features used by the final notebook model."""
    frame = frame.copy()
    for column in REQUIRED_FEATURES:
        if column not in frame.columns:
            raise ValueError(f"Required input column is missing: {column}")

    comment = frame["comment"].fillna("").astype(str)
    comment = comment.str.replace(r"https?://\S+|www\.\S+", "url", regex=True)
    frame["comment"] = comment.str.replace(r"\s+", " ", regex=True).str.strip()

    dates = pd.to_datetime(frame["created_date"], errors="coerce", utc=True)
    frame["hour"] = dates.dt.hour
    frame["day_of_week"] = dates.dt.dayofweek
    frame["month"] = dates.dt.month
    frame["is_weekend"] = dates.dt.dayofweek.isin([5, 6]).astype(float)
    frame["comment_length"] = frame["comment"].str.len()
    frame["word_count"] = frame["comment"].str.split().str.len()
    frame["exclamation_count"] = frame["comment"].str.count("!")
    frame["question_count"] = frame["comment"].str.count(r"\?")
    frame["capital_ratio"] = frame["comment"].map(
        lambda value: sum(char.isupper() for char in value) / (len(value) + 1)
    )

    for column in ["upvote", "downvote", "emoticon_1", "emoticon_2", "emoticon_3"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["total_votes"] = frame["upvote"] + frame["downvote"]
    frame["total_emoticons"] = frame[["emoticon_1", "emoticon_2", "emoticon_3"]].sum(axis=1, min_count=1)
    frame["disability"] = frame["disability"].map(
        lambda value: 1 if str(value).strip().lower() in {"1", "true", "yes"} else (0 if pd.notna(value) else np.nan)
    )
    for column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].fillna("unknown").astype(str)
    return frame.drop(columns=["created_date"])


def build_model(numeric_columns: list[str]) -> Pipeline:
    word_tfidf = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), max_features=23000,
        min_df=3, max_df=0.9, sublinear_tf=True, stop_words="english",
    )
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=15000,
    )
    text_features = FeatureUnion([("word", word_tfidf), ("char", char_tfidf)])

    preprocessing = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
            ]), numeric_columns),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ("text", text_features, "comment"),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", LogisticRegression(
            max_iter=400, class_weight="balanced", C=1, random_state=42,
        )),
    ])


def find_sample_file(directory: Path) -> Path | None:
    for name in ("sample_submission.csv", "Sample.csv", "sample.csv"):
        candidate = directory / name
        if candidate.exists():
            return candidate
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("train.csv"), help="Training CSV")
    parser.add_argument("--test", type=Path, default=Path("test.csv"), help="Test CSV")
    parser.add_argument("--sample", type=Path, help="Optional sample submission CSV")
    parser.add_argument("--output", type=Path, default=Path("submission.csv"), help="Output CSV")
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    if "label" not in train.columns:
        raise ValueError(f"{args.train} must contain a 'label' target column")

    labels = train["label"]
    train_features = engineer_features(train.drop(columns=["label"]))
    test_features = engineer_features(test)
    numeric_columns = [
        column for column in train_features.columns
        if column not in CATEGORICAL_COLUMNS + ["comment"]
        and pd.api.types.is_numeric_dtype(train_features[column])
    ]

    model = build_model(numeric_columns)
    model.fit(train_features, labels)
    predictions = model.predict(test_features)

    sample_path = args.sample
    if sample_path is None:
        sample_path = find_sample_file(args.test.parent)
    if sample_path is not None:
        sample = pd.read_csv(sample_path)
        if "ID" in sample.columns:
            submission = pd.DataFrame({"ID": sample["ID"], "label": predictions})
        elif "id" in sample.columns:
            submission = pd.DataFrame({"id": sample["id"], "label": predictions})
        else:
            submission = pd.DataFrame({"label": predictions})
    elif "ID" in test.columns:
        submission = pd.DataFrame({"ID": test["ID"], "label": predictions})
    elif "id" in test.columns:
        submission = pd.DataFrame({"id": test["id"], "label": predictions})
    else:
        submission = pd.DataFrame({"label": predictions})

    if len(submission) != len(test):
        raise ValueError("Submission template row count does not match test.csv")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"Wrote {len(submission):,} predictions to {args.output}")


if __name__ == "__main__":
    main()
