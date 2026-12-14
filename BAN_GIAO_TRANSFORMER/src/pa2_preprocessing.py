"""Common PA2 preprocessing for Baseline/ML. Fit a fresh pipeline at each stage."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "feature_sets.json"
MISSING_TOKENS = {"", "?", "na", "n/a", "nan", "null", "none", "<na>"}
UNKNOWN_LEVEL = "Unknown"
FEATURE_TYPES = ("numeric", "binary", "categorical")


def load_config(path=None):
    with Path(path or CONFIG_PATH).open(encoding="utf-8") as handle:
        return json.load(handle)


def input_columns(spec):
    return [column for kind in FEATURE_TYPES for column in spec[kind]]


def check_no_forbidden(columns, config):
    forbidden = {column.casefold() for column in config["forbidden_columns"]}
    patterns = [re.compile(pattern, re.IGNORECASE) for pattern in config["forbidden_patterns"]]
    invalid = [c for c in columns if c.casefold() in forbidden or any(p.search(c) for p in patterns)]
    if invalid:
        raise ValueError(f"Forbidden model input columns: {invalid}")


def resolve_feature_set(name, columns=None, config=None):
    config = load_config() if config is None else config
    spec = config["feature_sets"][name]
    selected = input_columns(spec)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError(f"Empty or duplicate feature columns in {name}")
    if spec.get("prefix_groups"):
        raise ValueError("The approved features must be explicitly listed")
    check_no_forbidden(selected, config)
    if columns is not None and (missing := set(selected) - set(columns)):
        raise ValueError(f"Missing {name} columns: {sorted(missing)}")
    return spec


def normalize_missing_tokens(series):
    text = series.astype("string").str.strip()
    return text.mask(text.str.casefold().isin(MISSING_TOKENS), pd.NA)


def normalize_frame(frame, kind):
    normalized = frame.apply(normalize_missing_tokens)
    if kind == "categorical":
        if normalized.eq(UNKNOWN_LEVEL).any().any():
            raise ValueError(f"{UNKNOWN_LEVEL!r} is reserved for missing categories")
        return normalized.astype(object).where(normalized.notna(), np.nan)
    numbers = normalized.apply(pd.to_numeric, errors="raise").astype("float64")
    if np.isinf(numbers.to_numpy()).any():
        raise ValueError("Infinite numeric value")
    if kind == "binary" and (numbers.notna() & ~numbers.isin([0, 1])).any().any():
        raise ValueError("Binary features must contain only 0, 1 or a missing value")
    return numbers


class RequireObservedColumns(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Stop before imputation when a fit column has no observed values."""

    def fit(self, X, y=None):
        empty = X.columns[X.isna().all()].tolist()
        if empty:
            raise ValueError(f"All values are missing in the fit data: {empty}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return X


def make_preprocessor(feature_set, columns=None, model_family="linear", config=None):
    """Return the same explicitly selected inputs for linear and tree models."""
    if model_family not in {"linear", "tree"}:
        raise ValueError("model_family must be 'linear' or 'tree'")
    spec = resolve_feature_set(feature_set, columns, config)
    transformers = []
    for kind in FEATURE_TYPES:
        if not spec[kind]:
            continue
        steps = [
            ("normalize", FunctionTransformer(normalize_frame, kw_args={"kind": kind},
                                              feature_names_out="one-to-one")),
            ("observed", RequireObservedColumns()),
        ]
        if kind == "categorical":
            steps.extend([
                ("impute", SimpleImputer(strategy="constant", fill_value=UNKNOWN_LEVEL)),
                ("onehot", OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False,
                                        dtype=np.float64)),
            ])
        else:
            strategy = "median" if kind == "numeric" else "most_frequent"
            steps.append(("impute", SimpleImputer(strategy=strategy, add_indicator=True)))
            if kind == "numeric" and model_family == "linear":
                steps.append(("scale", StandardScaler()))
        transformers.append((kind, Pipeline(steps), spec[kind]))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0,
                             verbose_feature_names_out=False)


def make_model_pipeline(feature_set, estimator, columns=None, model_family="linear", config=None):
    """Attach a caller-provided estimator. Always fit a new pipeline for Train+Dev."""
    preprocessor = make_preprocessor(feature_set, columns, model_family, config)
    return Pipeline([("pre", preprocessor), ("model", estimator)])


def split_xy(frame, feature_set, config=None):
    """Select X and y from an explicit file/frame, including Dev without Test."""
    config = load_config() if config is None else config
    if frame.empty:
        raise ValueError("Input data has no rows")
    spec = resolve_feature_set(feature_set, frame.columns, config)
    y = frame[config["label_column"]]
    if not y.isin(config["labels"]).all():
        raise ValueError("Unexpected or missing label")
    return frame[input_columns(spec)], y


def training_xy(frame, feature_set, fit_stage="hpo", config=None):
    """Check the intended fit periods and return (X, y, fit_metadata)."""
    config = load_config() if config is None else config
    stages = {"hpo": {"Train"}, "final": {"Train", "Dev"}}
    if fit_stage not in stages:
        raise ValueError("fit_stage must be 'hpo' or 'final'")
    by_period = config["split_map"]
    expected = {period for period, split in by_period.items() if split in stages[fit_stage]}
    period = frame["code_presentation"]
    if set(period) != expected or not period.map(by_period).eq(frame[config["split_column"]]).all():
        raise ValueError(f"Unexpected fit periods or splits for {fit_stage}; expected {sorted(expected)}")
    X, y = split_xy(frame, feature_set, config)
    return X, y, {"fit_stage": fit_stage, "fit_rows": len(X)}
