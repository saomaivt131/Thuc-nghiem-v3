"""V1 model definitions and training rules with the V2 S2 adapter."""
from __future__ import annotations
import random
from pathlib import Path
import numpy as np
import pandas as pd
from common import LABELS, SmotencInput, metrics, resample_frame

def fit_ml(name, params, condition, feature, config, fit):
    from imblearn.pipeline import Pipeline
    from imblearn.over_sampling import SMOTENC
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.svm import LinearSVC
    from pa2_preprocessing import make_preprocessor
    common = {'class_weight': 'balanced' if condition == 'S1' else None, 'random_state': 42}
    if name == 'LR':
        model = LogisticRegression(C=params['C'], solver='lbfgs', max_iter=10000, tol=1e-4, **common)
    elif name == 'DT':
        model = DecisionTreeClassifier(criterion='gini', splitter='best', **params, **common)
    elif name == 'LSVC':
        model = LinearSVC(C=params['C'], penalty='l2', loss='squared_hinge', dual=False,
                          max_iter=20000, tol=1e-4, **common)
    elif name == 'LGBM':
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(boosting_type='gbdt', objective='multiclass', num_class=4,
                               n_jobs=1, deterministic=True, force_col_wise=True, verbosity=-1,
                               **params, **common)
    else:
        raise ValueError(name)
    spec = config['feature_sets'][feature]
    steps = []
    if condition == 'S2':
        steps = [('smotenc_input', SmotencInput(spec)),
                 ('smotenc', SMOTENC(categorical_features=spec['binary']+spec['categorical'],
                                    sampling_strategy='auto', k_neighbors=5, random_state=42))]
    steps += [('pre', make_preprocessor(feature, model_family='linear' if name in ('LR', 'LSVC') else 'tree',
                                        config=config)), ('model', model)]
    pipeline = Pipeline(steps)
    cols = [c for k in ('numeric', 'binary', 'categorical') for c in spec[k]]
    pipeline.fit(fit[cols], fit.pa2_label)
    counts = fit.pa2_label.value_counts().to_dict()
    if condition == 'S2':
        counts = {label: int(max(counts.values())) for label in counts}
    return {'kind': 'sklearn', 'pipeline': pipeline, 'columns': cols, 'resampled_counts': counts}

def predict_ml(item, frame):
    pipe = item['pipeline']
    x = frame[item['columns']]
    pred = pipe.predict(x)
    order = [list(pipe.classes_).index(label) for label in LABELS]
    probs = pipe.predict_proba(x)[:, order] if hasattr(pipe, 'predict_proba') else None
    decision = pipe.decision_function(x)[:, order] if hasattr(pipe, 'decision_function') else None
    return pred, probs, decision

def seed_torch():
    import torch
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)

def make_network(name, params, prep, device):
    if name == 'ANN-LSTM':
        from ann_models import ModelAdapter
        return ModelAdapter(prep.numeric_width, prep.cardinalities, params).to(device)
    from tabm_models import ModelAdapter
    args = {k: v for k, v in params.items() if k not in ('learning_rate', 'weight_decay')}
    return ModelAdapter('TabM', prep.numeric_width, prep.cardinalities, {**args, 'arch_type': 'tabm'}).to(device)

def encode(frame):
    return pd.Categorical(frame.pa2_label, categories=LABELS).codes.astype(np.int64)

def dl_arrays(name, frame, prep, sequence_scale):
    nums, cats, _ = prep.transform(frame)
    if name == 'ANN-LSTM':
        weeks = frame[[f'clicks_week_{i}' for i in range(1, 5)]].to_numpy(dtype=np.float32)
        if (weeks < 0).any() or not np.isfinite(weeks).all():
            raise ValueError('Invalid weekly counts')
        return (np.log1p(weeks)[:, :, None] / sequence_scale, nums, cats)
    return (nums, cats)

def predict_network(model, arrays, device, batch=256):
    import torch
    from torch.utils.data import TensorDataset, DataLoader
    model.eval()
    chunks = []
    with torch.no_grad():
        for parts in DataLoader(TensorDataset(*(torch.from_numpy(a) for a in arrays)), batch_size=batch):
            logits = model(*(p.to(device) for p in parts))
            probs = model.probabilities(logits)
            if not torch.isfinite(probs).all():
                raise ValueError('Non-finite probabilities')
            chunks.append(probs.cpu().numpy())
    return np.concatenate(chunks)

def fit_dl(name, params, condition, spec, fit, dev, stop, *, device='auto', epochs=None, smoke=False):
    import torch
    from torch.utils.data import TensorDataset, DataLoader
    from legacy_data import TabularPreprocessor
    seed_torch()
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    full_spec = {k: list(spec[k]) for k in ('numeric', 'binary', 'categorical')}
    fill = None
    counts = fit.pa2_label.value_counts().to_dict()
    if condition == 'S2':
        fit, fill, counts = resample_frame(fit, full_spec)
    static_spec = {k: [c for c in full_spec[k] if name != 'ANN-LSTM' or c not in
                       [f'clicks_week_{i}' for i in range(1, 5)]] for k in full_spec}
    prep = TabularPreprocessor(static_spec).fit(fit)
    scale = 1.0
    if name == 'ANN-LSTM':
        scale = float(np.log1p(fit[[f'clicks_week_{i}' for i in range(1, 5)]].to_numpy(dtype=np.float32)).std()) or 1.0
    arrays = dl_arrays(name, fit, prep, scale)
    targets = torch.from_numpy(encode(fit))
    model = make_network(name, params, prep, device)
    weights = None
    if condition == 'S1':
        counts_tensor = torch.bincount(targets, minlength=4).float()
        weights = (len(targets)/(4 * counts_tensor)).to(device)
    optimizer_class = torch.optim.Adam if name == 'ANN-LSTM' else torch.optim.AdamW
    optimizer = optimizer_class(model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])
    batch = int(params['batch_size']) if name == 'ANN-LSTM' else 256
    loader = DataLoader(TensorDataset(*(torch.from_numpy(a) for a in arrays), targets),
                        batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(42), num_workers=0)
    dev_arrays = None
    if dev is not None:
        dev_view = fill.transform(dev) if fill is not None else dev
        dev_arrays = dl_arrays(name, dev_view, prep, scale)
    maximum = (2 if smoke else stop['max_epochs']) if epochs is None else epochs
    best = None
    history = []
    for epoch in range(1, maximum+1):
        model.train()
        total, seen = 0.0, 0
        for parts in loader:
            *x, target = [p.to(device) for p in parts]
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model(*x), target, weights)
            if not torch.isfinite(loss):
                raise ValueError(f'Non-finite loss: epoch {epoch}')
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError(f'Non-finite gradient: epoch {epoch}')
            if name == 'ANN-LSTM':
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(target)
            seen += len(target)
        row = {'epoch': epoch, 'train_loss': total/seen}
        if dev_arrays is not None:
            probabilities = predict_network(model, dev_arrays, device)
            score = metrics(dev.pa2_label, np.asarray(LABELS)[probabilities.argmax(1)])
            row.update(score)
            improved = (best is None or score['macro_f1'] > best['score']['macro_f1']+1e-12 or
                        (abs(score['macro_f1']-best['score']['macro_f1']) <= 1e-12 and
                         score['risk_recall_mean'] > best['score']['risk_recall_mean']+1e-12))
            if improved:
                best = {'epoch': epoch, 'score': score,
                        'state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        history.append(row)
        print(f'{name} epoch={epoch}/{maximum} loss={row["train_loss"]:.6f}' +
              (f' dev_macro_f1={row["macro_f1"]:.6f}' if dev_arrays is not None else ''), flush=True)
        if dev_arrays is not None and epoch >= stop['min_epochs'] and epoch-best['epoch'] >= stop['patience_epochs']:
            break
    if dev_arrays is None:
        best = {'epoch': maximum, 'state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    return {'kind': 'torch', 'name': name, 'params': params, 'prep': prep, 'fill': fill,
            'sequence_scale': scale, 'state': best['state'], 'best_epoch': best['epoch'],
            'history': history, 'resampled_counts': counts}

def predict_dl(item, frame, device='auto'):
    import torch
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = make_network(item['name'], item['params'], item['prep'], device)
    model.load_state_dict(item['state'])
    if item['fill'] is not None:
        frame = item['fill'].transform(frame)
    arrays = dl_arrays(item['name'], frame, item['prep'], item['sequence_scale'])
    probs = predict_network(model, arrays, device)
    return np.asarray(LABELS)[probs.argmax(1)], probs, None
