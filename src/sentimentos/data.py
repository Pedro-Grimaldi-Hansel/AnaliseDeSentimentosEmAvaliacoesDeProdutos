"""Limpeza sem usar rotulos de teste para ajustar os modelos."""
from __future__ import annotations

import html
import re
import unicodedata

import pandas as pd
from sklearn.model_selection import train_test_split

from .common import ROOT, config, digest, file_digest, write_json


def clean_text(value) -> str:
    if not isinstance(value, str):
        return ""
    text = unicodedata.normalize("NFKC", html.unescape(value))
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", " EMAIL ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def make_splits(frame: pd.DataFrame, settings: dict):
    sample, _ = train_test_split(frame, train_size=settings["sample_size"],
                                 stratify=frame["label"], random_state=settings["seed"])
    trainval, test = train_test_split(sample, test_size=settings["test_size"],
                                     stratify=sample["label"], random_state=settings["seed"])
    train, validation = train_test_split(trainval, test_size=settings["validation_size"],
                                         stratify=trainval["label"], random_state=settings["seed"])
    return {"train": train, "validation": validation, "test": test}


def prepare():
    settings = config()
    source = ROOT / "data/raw/B2W-Reviews01.csv"
    raw = pd.read_csv(source, sep=",", low_memory=False)
    stats = {"raw_rows": len(raw), "raw_columns": len(raw.columns),
             "raw_rating_counts": raw["overall_rating"].value_counts().sort_index().to_dict(),
             "source_sha256": file_digest(source), "seed": settings["seed"],
             "max_text_chars": settings["max_text_chars"]}
    data = raw[["review_text", "overall_rating"]].copy()
    data["source_row"] = data.index
    data["clean_full_text"] = data["review_text"].map(clean_text)
    stats["empty_text_rows"] = int(data["clean_full_text"].eq("").sum())
    data = data[data["clean_full_text"].ne("")].copy()
    valid = data["overall_rating"].isin([1, 2, 4, 5])
    stats["neutral_or_invalid_rating_rows"] = int((~valid).sum())
    data = data[valid].copy()
    data["label"] = data["overall_rating"].ge(4).astype(int)
    data["text"] = data["clean_full_text"].str.slice(0, settings["max_text_chars"])
    # A chave usa exatamente a entrada vista pelos modelos, inclusive apos o corte.
    data["text_hash"] = data["text"].map(digest)
    conflicts = data.groupby("text_hash")["label"].nunique()
    conflicts = set(conflicts[conflicts.gt(1)].index)
    stats["conflicting_text_groups"] = len(conflicts)
    stats["conflicting_rows_removed"] = int(data["text_hash"].isin(conflicts).sum())
    data = data[~data["text_hash"].isin(conflicts)].copy()
    stats["duplicate_rows_removed"] = int(data.duplicated("text_hash").sum())
    data = data.drop_duplicates("text_hash").copy()
    data["sample_id"] = data["source_row"].map(lambda x: f"b2w-{x:06d}")
    stats["eligible_rows"] = len(data)
    stats["eligible_class_counts"] = {str(k): int(v) for k, v in data["label"].value_counts().items()}
    stats["truncated_eligible_rows"] = int(data["clean_full_text"].str.len().gt(settings["max_text_chars"]).sum())
    selected = ["sample_id", "source_row", "text", "label", "overall_rating", "text_hash"]
    splits = make_splits(data[selected], settings)
    destination = ROOT / "data/processed"
    destination.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame = frame.reset_index(drop=True)
        frame.to_csv(destination / f"{name}.csv", index=False, encoding="utf-8")
        stats[name] = {"rows": len(frame), "class_counts": {str(k): int(v) for k, v in frame["label"].value_counts().items()},
                       "sha256": file_digest(destination / f"{name}.csv")}
        splits[name] = frame
    hashes = {name: set(df["text_hash"]) for name, df in splits.items()}
    assert not (hashes["train"] & hashes["test"] or hashes["train"] & hashes["validation"] or hashes["test"] & hashes["validation"])
    write_json(ROOT / "results/data_summary.json", stats)
    examples = pd.concat([splits["train"][splits["train"].label.eq(0)].head(1),
                          splits["train"][splits["train"].label.eq(1)].head(2)])
    write_json(ROOT / "results/dataset_examples.json", examples.to_dict("records"))
    print(f"Dados: {len(raw)} originais, {len(data)} elegiveis, " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()), flush=True)
    return stats


def load_splits():
    return {name: pd.read_csv(ROOT / f"data/processed/{name}.csv", keep_default_na=False)
            for name in ("train", "validation", "test")}
