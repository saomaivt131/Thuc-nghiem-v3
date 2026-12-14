"""Read the locked BML Train/Dev handoff and fit DL preprocessing on Train only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["Pass", "Distinction", "Fail", "Withdrawn"]
KEYS = ["code_module", "code_presentation", "id_student"]
EXPECTED_ROWS = {"train": 11806, "dev": 6509}
EXPECTED_PERIODS = {"train": {"2013B", "2013J"}, "dev": {"2014B"}}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_pair(root: Path, feature: str):
    """Verify manifest hashes and the data contract before exposing model columns."""
    if feature not in {"F0", "F1", "F2"}:
        raise ValueError(f"Unknown feature set: {feature}")
    config_path = root / "config" / "feature_sets.json"
    manifest = pd.read_csv(root / "metadata" / "data_manifest.csv", dtype=str).set_index("file")
    if sha256(config_path) != manifest.loc["config/feature_sets.json", "sha256"]:
        raise ValueError("Feature config hash differs from data manifest")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    spec = config["feature_sets"][feature]
    columns = spec["numeric"] + spec["binary"] + spec["categorical"]
    if len(columns) != len(set(columns)) or set(columns) & set(config["forbidden_columns"]):
        raise ValueError("Duplicated or forbidden model column")
    frames = {}
    hashes = {"config": sha256(config_path)}
    for split in ("train", "dev"):
        relative = f"data/{feature}_{split}.csv"
        path = root / relative
        digest = sha256(path)
        if digest != manifest.loc[relative, "sha256"]:
            raise ValueError(f"Data hash differs from manifest: {relative}")
        frame = pd.read_csv(path, encoding="utf-8-sig")
        if len(frame) != EXPECTED_ROWS[split]:
            raise ValueError(f"Wrong row count: {relative}")
        if set(frame["code_presentation"]) != EXPECTED_PERIODS[split]:
            raise ValueError(f"Wrong presentation split: {relative}")
        if not frame["dataset_split"].eq(split.capitalize()).all():
            raise ValueError(f"Wrong split labels: {relative}")
        if set(frame.columns) != set(columns) | {"code_presentation", "id_student", "pa2_label", "dataset_split", "imd_band_missing"}:
            raise ValueError(f"Wrong schema: {relative}")
        if frame.duplicated(KEYS).any() or set(frame["pa2_label"]) != set(LABELS):
            raise ValueError(f"Duplicate key or missing class: {relative}")
        frames[split] = frame
        hashes[split] = digest
    return frames["train"], frames["dev"], spec, hashes


def load_train_only(root: Path, feature: str):
    """Read and verify one Train CSV without opening Dev or Test."""
    if feature not in {"F0", "F1", "F2"}:
        raise ValueError(f"Unknown feature set: {feature}")
    config_path = root / "config" / "feature_sets.json"
    manifest = pd.read_csv(root / "metadata" / "data_manifest.csv", dtype=str).set_index("file")
    if sha256(config_path) != manifest.loc["config/feature_sets.json", "sha256"]:
        raise ValueError("Feature config hash differs from data manifest")
    spec = json.loads(config_path.read_text(encoding="utf-8"))["feature_sets"][feature]
    relative = f"data/{feature}_train.csv"
    path = root / relative
    digest = sha256(path)
    if digest != manifest.loc[relative, "sha256"]:
        raise ValueError("Train hash differs from data manifest")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    columns = spec["numeric"] + spec["binary"] + spec["categorical"]
    metadata = {"code_presentation", "id_student", "pa2_label", "dataset_split", "imd_band_missing"}
    if len(frame) != EXPECTED_ROWS["train"] or set(frame["code_presentation"]) != EXPECTED_PERIODS["train"]:
        raise ValueError("Unexpected Train cohort")
    if set(frame.columns) != set(columns) | metadata or frame.duplicated(KEYS).any():
        raise ValueError("Unexpected Train schema or duplicated enrollment")
    if not frame["dataset_split"].eq("Train").all() or set(frame["pa2_label"]) != set(LABELS):
        raise ValueError("Unexpected Train split or labels")
    return frame, spec, {"config": sha256(config_path), "train": digest}


def encode_labels(frame: pd.DataFrame) -> np.ndarray:
    values = pd.Categorical(frame["pa2_label"], categories=LABELS).codes
    if (values < 0).any():
        raise ValueError("Unknown target label")
    return values.astype(np.int64)


class TabularPreprocessor:
    """Train-only median/mode, numeric scaling, and missing/unknown category IDs."""

    def __init__(self, spec: dict):
        self.numeric = list(spec["numeric"])
        self.binary = list(spec["binary"])
        self.categorical = list(spec["categorical"])
        self._params = None

    def fit(self, train: pd.DataFrame):
        params = {"numeric": {}, "binary": {}, "categorical": {}, "indicators": []}
        for col in self.numeric:
            raw = train[col]
            values = pd.to_numeric(raw, errors="coerce")
            if (raw.notna() & values.isna()).any() or values.notna().sum() == 0:
                raise ValueError(f"Invalid or all-missing numeric column: {col}")
            median = float(values.median())
            filled = values.fillna(median).to_numpy(dtype=np.float64)
            mean = float(filled.mean())
            std = float(filled.std())
            params["numeric"][col] = {"median": median, "mean": mean, "std": std if std > 1e-8 else 1.0}
            if values.isna().any():
                params["indicators"].append(col)
        for col in self.binary:
            raw = train[col]
            values = pd.to_numeric(raw, errors="coerce")
            if (raw.notna() & values.isna()).any() or values.notna().sum() == 0:
                raise ValueError(f"Invalid or all-missing binary column: {col}")
            if not set(values.dropna().unique()).issubset({0, 1}):
                raise ValueError(f"Binary column outside 0/1: {col}")
            params["binary"][col] = int(values.mode().iloc[0])
            if values.isna().any():
                params["indicators"].append(col)
        for col in self.categorical:
            levels = sorted(train[col].dropna().astype(str).unique().tolist())
            if not levels:
                raise ValueError(f"All-missing categorical column: {col}")
            params["categorical"][col] = {level: i + 2 for i, level in enumerate(levels)}
        self._params = params
        return self

    @property
    def cardinalities(self) -> list[int]:
        self._check_fit()
        return [len(self._params["categorical"][col]) + 2 for col in self.categorical]

    @property
    def numeric_width(self) -> int:
        self._check_fit()
        return len(self.numeric) + len(self.binary) + len(self._params["indicators"])

    def _check_fit(self):
        if self._params is None:
            raise RuntimeError("Preprocessor has not been fit")

    def transform(self, frame: pd.DataFrame):
        self._check_fit()
        nums = []
        for col in self.numeric:
            info = self._params["numeric"][col]
            raw = pd.to_numeric(frame[col], errors="coerce")
            if (frame[col].notna() & raw.isna()).any():
                raise ValueError(f"Invalid numeric value: {col}")
            nums.append(((raw.fillna(info["median"]) - info["mean"]) / info["std"]).to_numpy(dtype=np.float32))
        for col in self.binary:
            raw = pd.to_numeric(frame[col], errors="coerce")
            if (frame[col].notna() & raw.isna()).any() or not set(raw.dropna().unique()).issubset({0, 1}):
                raise ValueError(f"Invalid binary value: {col}")
            nums.append(raw.fillna(self._params["binary"][col]).to_numpy(dtype=np.float32))
        for col in self._params["indicators"]:
            nums.append(frame[col].isna().to_numpy(dtype=np.float32))
        x_num = np.column_stack(nums).astype(np.float32) if nums else np.empty((len(frame), 0), dtype=np.float32)
        cat = []
        unknown = 0
        for col in self.categorical:
            mapping = self._params["categorical"][col]
            values = frame[col].map(lambda x: 0 if pd.isna(x) else mapping.get(str(x), 1)).to_numpy(dtype=np.int64)
            unknown += int((values == 1).sum())
            cat.append(values)
        x_cat = np.column_stack(cat).astype(np.int64) if cat else np.empty((len(frame), 0), dtype=np.int64)
        if not np.isfinite(x_num).all():
            raise ValueError("Non-finite numerical input")
        if any((x_cat[:, i] >= size).any() for i, size in enumerate(self.cardinalities)):
            raise ValueError("Categorical ID out of range")
        return x_num, x_cat, unknown

    def metadata(self):
        self._check_fit()
        return {"numeric_columns": self.numeric, "binary_columns": self.binary,
                "categorical_columns": self.categorical, "numeric_width": self.numeric_width,
                "cardinalities": self.cardinalities, "indicator_columns": self._params["indicators"]}
