"""Ingestion, schema validation and preparation."""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest

from hotel_mlops.config import LEAKY_COLUMNS, TARGET
from hotel_mlops.data import ingest, prepare
from hotel_mlops.data.schema import SchemaError, validate_prepared, validate_raw


class FakeResponse:
    def __init__(self, payload: bytes):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size: int):
        yield self.payload


def test_download_verifies_checksum(tmp_path, monkeypatch):
    payload = b"a,b\n1,2\n"
    sha = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: FakeResponse(payload))
    dest = ingest.download("https://x/y.csv", tmp_path / "raw" / "y.csv", sha)
    assert dest.read_bytes() == payload
    assert ingest.sha256_of(dest) == sha


def test_download_skips_when_file_already_matches(tmp_path, monkeypatch):
    dest = tmp_path / "y.csv"
    dest.write_bytes(b"cached")
    sha = hashlib.sha256(b"cached").hexdigest()

    def boom(*a, **k):
        raise AssertionError("network must not be used")

    monkeypatch.setattr(ingest.requests, "get", boom)
    assert ingest.download("https://x/y.csv", dest, sha) == dest


def test_download_rejects_wrong_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: FakeResponse(b"tampered"))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        ingest.download("https://x/y.csv", tmp_path / "y.csv", "0" * 64)
    assert not (tmp_path / "y.csv").exists()


def test_validate_raw_accepts_dataset(raw_df):
    validate_raw(raw_df)


def test_validate_raw_rejects_missing_column(raw_df):
    with pytest.raises(SchemaError, match="lead_time"):
        validate_raw(raw_df.drop(columns=["lead_time"]))


def test_validate_raw_rejects_non_binary_target(raw_df):
    bad = raw_df.copy()
    bad.loc[5, TARGET] = 3
    with pytest.raises(SchemaError, match="binary"):
        validate_raw(bad)


def test_validate_raw_rejects_text_in_numeric(raw_df):
    bad = raw_df.copy()
    bad["adr"] = bad["adr"].astype(str)
    with pytest.raises(SchemaError, match="numeric"):
        validate_raw(bad)


def test_validate_raw_rejects_empty(raw_df):
    with pytest.raises(SchemaError, match="empty"):
        validate_raw(raw_df.iloc[0:0])


def test_clean_removes_leakage_and_invalid_rows(raw_df):
    cleaned = prepare.clean(raw_df)
    assert not set(LEAKY_COLUMNS) & set(cleaned.columns)
    assert len(cleaned) == len(raw_df) - 2  # zero guests + absurd ADR
    assert cleaned["children"].isna().sum() == 0
    assert cleaned["country"].isna().sum() == 0
    assert "Undefined" not in set(cleaned["meal"])
    validate_prepared(cleaned)


def test_validate_prepared_rejects_negative_counts(raw_df):
    cleaned = prepare.clean(raw_df)
    cleaned.loc[3, "lead_time"] = -1
    with pytest.raises(SchemaError, match="Negative"):
        validate_prepared(cleaned)


def test_validate_prepared_rejects_missing_values(raw_df):
    cleaned = prepare.clean(raw_df)
    cleaned.loc[3, "hotel"] = None
    with pytest.raises(SchemaError, match="missing"):
        validate_prepared(cleaned)


def test_temporal_split_respects_reference_end(raw_df):
    train, test, prod = prepare.temporal_split(prepare.clean(raw_df), "2016-12-31", 0.25, 1)
    cutoff = pd.Timestamp("2016-12-31")
    assert train["arrival_date"].max() <= cutoff
    assert test["arrival_date"].max() <= cutoff
    assert prod["arrival_date"].min() > cutoff
    assert prod["arrival_date"].is_monotonic_increasing
    # stratified: cancellation rates close between train and test
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.06


def test_run_writes_outputs(project):
    out = project / "data" / "processed"
    for name in ("train", "test", "production"):
        assert (out / f"{name}.parquet").exists()
    stats = pd.read_json(out / "stats.json", typ="series")
    assert (
        stats["clean_rows"] == stats["train_rows"] + stats["test_rows"] + stats["production_rows"]
    )
