"""Data contracts, fitted SMOTENC input and reporting for the V2 handoff."""
from __future__ import annotations
import hashlib
import json
import platform
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_fscore_support, recall_score)
from pa2_preprocessing import normalize_frame

FEATURES = ('F0', 'F1', 'F2_base', 'F2_gomcum', 'F2_phanvi', 'F2_gomcum_phanvi')
CONDITIONS = ('S0', 'S1', 'S2')
LABELS = ['Pass', 'Distinction', 'Fail', 'Withdrawn']
KEYS = ['code_module', 'code_presentation', 'id_student']
PERIODS = {'train': {'2013B', '2013J'}, 'dev': {'2014B'}, 'test': {'2014J'}}
COUNTS = {'train': 11806, 'dev': 6509, 'test': 9213}

def sha(path):
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix.lower() in {'.py', '.json', '.ps1', '.md', '.txt'}:
        raw = raw.replace(b'\r\n', b'\n')
    return hashlib.sha256(raw).hexdigest()

def matches_hash(path, expected):
    """Existing data manifests may hash LF or CRLF; accept only newline changes."""
    path = Path(path)
    raw = path.read_bytes()
    candidates = [raw]
    if path.suffix.lower() in {'.py', '.json', '.ps1', '.md', '.txt'}:
        lf = raw.replace(b'\r\n', b'\n')
        candidates += [lf, lf.replace(b'\n', b'\r\n')]
    return any(hashlib.sha256(value).hexdigest() == expected for value in candidates)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')
    temporary.replace(path)

def environment():
    result = {'python': platform.python_version()}
    for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'imbalanced-learn', 'optuna', 'torch', 'joblib'):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            pass
    return result

def check_environment(root):
    import sys
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError('Use Python 3.13 for the locked handoff environment')
    expected = read_json(Path(root)/'config/environment.json')
    actual = environment()
    wrong = {}
    for name, wanted in expected['packages'].items():
        found = actual.get(name)
        if name == 'torch' and found is not None:
            found = found.split('+')[0]
        if found != wanted:
            wrong[name] = {'expected':wanted,'actual':found}
    if wrong:
        raise RuntimeError(f'Environment mismatch; install requirements and locked torch: {wrong}')
    return actual

def load_data(root, feature, split):
    root = Path(root)
    if feature not in FEATURES or split not in PERIODS:
        raise ValueError((feature, split))
    manifest = pd.read_csv(root/'metadata/data_manifest.csv', dtype=str).set_index('file')
    for relative in ('config/feature_sets.json', f'data/{feature}_{split}.csv'):
        if relative not in manifest.index or not matches_hash(root/relative, manifest.at[relative, 'sha256']):
            raise ValueError(f'Input manifest mismatch: {root/relative}')
    config = read_json(root/'config/feature_sets.json')
    frame = pd.read_csv(root/'data'/f'{feature}_{split}.csv', encoding='utf-8-sig')
    spec = config['feature_sets'][feature]
    columns = [c for kind in ('numeric', 'binary', 'categorical') for c in spec[kind]]
    expected = set(columns) | set(KEYS) | {'pa2_label', 'dataset_split', 'imd_band_missing'}
    if (len(frame) != COUNTS[split] or set(frame.columns) != expected
            or set(frame.code_presentation) != PERIODS[split]
            or not frame.dataset_split.eq(split.capitalize()).all()
            or frame.duplicated(KEYS).any() or frame[KEYS].isna().any().any()
            or not frame.pa2_label.isin(LABELS).all()):
        raise ValueError(f'Invalid shape, schema, keys, labels or periods: {feature}/{split}')
    return frame, spec, sha(root/'data'/f'{feature}_{split}.csv')

class SmotencInput(TransformerMixin, BaseEstimator):
    """Inherited V1 normalization/imputation before SMOTENC; binary fields categorical."""
    def __init__(self, spec):
        self.spec = spec

    def fit(self, X, y=None):
        self.fill_values_ = {}
        for kind in ('numeric', 'binary', 'categorical'):
            frame = normalize_frame(X[self.spec[kind]], kind)
            for c in frame:
                if frame[c].isna().all():
                    raise ValueError(f'All-missing fit column: {c}')
                if kind == 'numeric':
                    fill = frame[c].median()
                elif kind == 'binary':
                    fill = frame[c].mode().iloc[0]
                else:
                    fill = 'MissingSMOTENC'
                    if frame[c].eq(fill).any():
                        raise ValueError(f'Reserved missing level: {c}')
                self.fill_values_[c] = fill
        return self

    def transform(self, X):
        result = X.copy()
        for kind in ('numeric', 'binary', 'categorical'):
            frame = normalize_frame(X[self.spec[kind]], kind)
            for c in frame:
                result[c] = frame[c].fillna(self.fill_values_[c])
        return result

def resample_frame(frame, spec):
    from imblearn.over_sampling import SMOTENC
    cols = [c for k in ('numeric', 'binary', 'categorical') for c in spec[k]]
    fill = SmotencInput(spec).fit(frame[cols])
    sampler = SMOTENC(categorical_features=spec['binary'] + spec['categorical'],
                      sampling_strategy='auto', k_neighbors=5, random_state=42)
    x, y = sampler.fit_resample(fill.transform(frame[cols]), frame.pa2_label)
    sampled = pd.DataFrame(x, columns=cols).reset_index(drop=True)
    sampled['pa2_label'] = np.asarray(y)
    counts = {str(k): int(v) for k, v in sampled.pa2_label.value_counts().items()}
    return sampled, fill, counts

def metrics(y, pred):
    p, r, f, support = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    result = {'macro_f1': float(f.mean()), 'macro_recall': float(r.mean()),
              'macro_precision': float(p.mean()), 'accuracy': float(accuracy_score(y, pred)),
              'mcc': float(matthews_corrcoef(y, pred))}
    for i, label in enumerate(LABELS):
        result.update({f'precision_{label}': float(p[i]), f'recall_{label}': float(r[i]),
                       f'f1_{label}': float(f[i]), f'support_{label}': int(support[i])})
    result['risk_recall_mean'] = (result['recall_Fail'] + result['recall_Withdrawn']) / 2
    return result

def save_scores(folder, stage, frame, pred, probabilities=None, decision=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    score = metrics(frame.pa2_label, pred)
    write_json(folder/f'{stage}_metrics.json', score)
    output = frame[KEYS+['pa2_label']].rename(columns={'pa2_label': 'y_true'}).copy()
    output['y_pred'] = pred
    if probabilities is not None:
        for i, label in enumerate(LABELS):
            output[f'p_{label}'] = probabilities[:, i]
    if decision is not None:
        for i, label in enumerate(LABELS):
            output[f'decision_{label}'] = decision[:, i]
    output.to_csv(folder/f'{stage}_predictions.csv', index=False)
    pd.DataFrame(confusion_matrix(frame.pa2_label, pred, labels=LABELS),
                 index=LABELS, columns=LABELS).to_csv(folder/'confusion_matrix.csv')
    print(json.dumps({'stage': stage, **score}, ensure_ascii=False), flush=True)
    return score
