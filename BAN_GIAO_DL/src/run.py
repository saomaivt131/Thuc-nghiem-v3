"""Run independent V2 cells: HPO on Train/Dev, lock, then refit and Test."""
from __future__ import annotations
import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from itertools import product
import json
from pathlib import Path
import sys
import time
import traceback
import joblib
import numpy as np
import optuna
import pandas as pd
from optuna.trial import TrialState
from common import (FEATURES, CONDITIONS, LABELS, KEYS, environment, load_data, metrics,
                    read_json, save_scores, sha, write_json)
from engines import fit_ml, predict_ml

ROOT = Path(__file__).resolve().parents[1]
DL = {'TabM', 'ANN-LSTM'}

class Tee:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file
    def write(self, value):
        self.stream.write(value)
        self.file.write(value)
        self.flush()
        return len(value)
    def flush(self):
        self.stream.flush()
        self.file.flush()

@contextmanager
def cell_logging(folder):
    folder.mkdir(parents=True, exist_ok=True)
    guard = folder/'RUNNING.lock'
    with guard.open('x', encoding='utf-8') as f:
        import os
        f.write(f'pid={os.getpid()}\n')
    try:
        with (folder/'run.log').open('a', encoding='utf-8') as log:
            with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                yield
    finally:
        guard.unlink()

def identity(data_root, feature, smoke):
    locked_sources = read_json(ROOT/'config/source_hashes.json')
    for relative, expected in locked_sources.items():
        if sha(ROOT/relative) != expected:
            raise ValueError(f'Source hash mismatch: {relative}')
    return {'code': {str(p.relative_to(ROOT)): sha(p) for directory in ('src', 'config')
                     for p in sorted((ROOT/directory).rglob('*')) if p.suffix in ('.py', '.json')},
            'config': sha(data_root/'config/feature_sets.json'),
            'train': sha(data_root/'data'/f'{feature}_train.csv'),
            'dev': sha(data_root/'data'/f'{feature}_dev.csv'),
            'environment': environment(), 'smoke': smoke}

def suggest(trial, space):
    result = {}
    for key, spec in space.items():
        kind = spec['type']
        if kind == 'choice':
            result[key] = trial.suggest_categorical(key, spec['values'])
        elif kind == 'int':
            result[key] = trial.suggest_int(key, spec['low'], spec['high'], step=spec.get('step', 1))
        else:
            result[key] = trial.suggest_float(key, spec['low'], spec['high'], log=kind == 'log_float')
    return result

def small(frame):
    # Unequal counts deliberately exercise actual SMOTENC synthesis in smoke mode.
    return pd.concat([frame.loc[frame.pa2_label.eq(label)].head(count)
                      for label, count in zip(LABELS, (12, 16, 20, 24))], ignore_index=True)

def load_pair(root, feature, smoke):
    train, spec, _ = load_data(root, feature, 'train')
    dev, _, _ = load_data(root, feature, 'dev')
    return (small(train), small(dev), spec) if smoke else (train, dev, spec)

def fit(name, params, condition, feature, config, spec, frame, dev, args, epochs=None):
    if name in DL:
        from engines import fit_dl
        stopping = read_json(ROOT/'config'/f'early_stopping_{name}.json')
        return fit_dl(name, params, condition, spec, frame, dev, stopping,
                      device=args.device, epochs=epochs, smoke=args.smoke)
    return fit_ml(name, params, condition, feature, config, frame)

def predict(item, frame, args):
    if item['kind'] == 'torch':
        from engines import predict_dl
        return predict_dl(item, frame, args.device)
    return predict_ml(item, frame)

def persist_model(folder, item):
    joblib.dump(item, folder/'pipeline.joblib')
    if item['kind'] == 'torch':
        import torch
        torch.save(item['state'], folder/'checkpoint.pt')
        joblib.dump({'preprocessor': item['prep'], 'smotenc_input': item['fill'],
                     'sequence_scale': item['sequence_scale']}, folder/'preprocessor.joblib')
        pd.DataFrame(item['history']).to_csv(folder/'training_history.csv', index=False)
    else:
        joblib.dump(item['pipeline'].named_steps['pre'], folder/'preprocessor.joblib')

def dev_cell(name, feature, condition, args, exp):
    folder = args.output/'dev'/name/feature/condition
    with cell_logging(folder):
        current = identity(args.train_dev, feature, args.smoke)
        if (folder/'identity.json').exists() and read_json(folder/'identity.json') != current:
            raise ValueError(f'Data/code/environment changed; use a fresh --output: {folder}')
        write_json(folder/'identity.json', current)
        if (folder/'selection_lock.json').exists():
            verify_lock(folder, current)
            print(f'Already locked: {name}/{feature}/{condition}', flush=True)
            return
        train, dev, spec = load_pair(args.train_dev, feature, args.smoke)
        config = read_json(args.train_dev/'config/feature_sets.json')
        search = read_json(ROOT/'config/search_spaces.json')[name]
        if (folder/'sampler_state.pkl').exists():
            sampler = joblib.load(folder/'sampler_state.pkl')
        else:
            if (folder/'study.sqlite').exists():
                raise RuntimeError('Sampler state missing: use a fresh output for reproducible resume')
            sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=10)
        study = optuna.create_study(study_name=f'{name}-{feature}-{condition}',
                                    storage=f'sqlite:///{(folder/"study.sqlite").resolve().as_posix()}',
                                    sampler=sampler, direction='maximize', load_if_exists=True)
        for stale in study.get_trials(states=(TrialState.RUNNING,)):
            study.tell(stale.number, state=TrialState.FAIL)
        first = read_json(ROOT/'config/first_trials.json')
        if not study.trials and name in first:
            study.enqueue_trial(first[name])
        joblib.dump(study.sampler, folder/'sampler_state.pkl')
        target = 1 if args.smoke else exp['trial_budget_complete']
        cap = 2 if args.smoke else exp['trial_attempt_cap']
        artifacts = folder/'trial_checkpoints'
        artifacts.mkdir(exist_ok=True)

        def objective(trial):
            params = suggest(trial, search)
            print(f'HPO {name}/{feature}/{condition} trial={trial.number} params={params}', flush=True)
            started = time.perf_counter()
            item = fit(name, params, condition, feature, config, spec, train, dev, args)
            pred, probs, decision = predict(item, dev, args)
            score = metrics(dev.pa2_label, pred)
            trial.set_user_attr('metrics', score)
            trial.set_user_attr('params_full', params)
            trial.set_user_attr('best_epoch', item.get('best_epoch'))
            trial.set_user_attr('seconds', time.perf_counter()-started)
            joblib.dump(item, artifacts/f'{trial.number}.joblib')
            print(json.dumps({'trial': trial.number, **score}), flush=True)
            return score['macro_f1']

        def callback(study, trial):
            joblib.dump(study.sampler, folder/'sampler_state.pkl')
            study.trials_dataframe().to_csv(folder/'trials.csv', index=False)

        while len(study.get_trials(states=(TrialState.COMPLETE,))) < target:
            attempted = len([t for t in study.trials if t.state != TrialState.WAITING])
            if attempted >= cap:
                raise RuntimeError(f'Attempt cap reached before {target} completed trials: {folder}')
            study.optimize(objective, n_trials=1, callbacks=[callback],
                           catch=(ValueError, FloatingPointError, RuntimeError))
        completed = study.get_trials(states=(TrialState.COMPLETE,))
        maximum = max(t.value for t in completed)
        tied = [t for t in completed if t.value >= maximum-exp['tie_threshold_macro_f1']]
        winner = min(tied, key=lambda t: (-t.user_attrs['metrics']['risk_recall_mean'], t.number))
        params = winner.user_attrs['params_full']
        item = joblib.load(artifacts/f'{winner.number}.joblib')
        persist_model(folder, item)
        pred, probs, decision = predict(item, dev, args)
        score = save_scores(folder, 'dev', dev, pred, probs, decision)
        best = {'model': name, 'feature': feature, 'condition': condition, 'seed': 42,
                'params': params, 'trial_number': winner.number, 'best_epoch': item.get('best_epoch'),
                'n_complete': len(completed), 'n_attempted': len(study.trials), 'smoke': args.smoke,
                'metrics': score, 'identity': current}
        write_json(folder/'best_params.json', best)
        write_json(folder/'run_metadata.json', {'fit_rows': len(train), 'evaluation_rows': len(dev),
                   'resampled_counts': item['resampled_counts'], 'environment': environment()})
        write_json(folder/'selection_lock.json', {
            'identity': current,
            'files': {p: sha(folder/p) for p in ('best_params.json', 'dev_predictions.csv',
                      'dev_metrics.json', 'pipeline.joblib')}, 'trial_budget': target})

def verify_lock(folder, current):
    lock = read_json(folder/'selection_lock.json')
    if lock['identity'] != current or any(sha(folder/f) != h for f, h in lock['files'].items()):
        raise ValueError(f'Dev lock mismatch: {folder}')
    return read_json(folder/'best_params.json')

def final_cell(name, feature, condition, args, exp):
    source = args.output/'dev'/name/feature/condition
    # Validate completed HPO before opening the Test file.
    current = identity(args.train_dev, feature, args.smoke)
    best = verify_lock(source, current)
    if best['smoke'] != args.smoke or best['n_complete'] != (1 if args.smoke else exp['trial_budget_complete']):
        raise ValueError('Incomplete or incompatible HPO lock')
    folder = args.output/'test'/name/feature/condition/'42'
    with cell_logging(folder):
        final_identity = {'dev_lock': sha(source/'selection_lock.json'),
                          'manifest': sha(args.retrain_test/'metadata/data_manifest.csv'),
                          'identity': current}
        if (folder/'completion.json').exists():
            saved = read_json(folder/'completion.json')
            if saved['identity'] != final_identity or any(sha(folder/f) != h for f,h in saved['files'].items()):
                raise ValueError('Final output identity/hash mismatch')
            print(f'Already completed: {name}/{feature}/{condition}', flush=True)
            return
        train, spec, _ = load_data(args.retrain_test, feature, 'train')
        dev, _, _ = load_data(args.retrain_test, feature, 'dev')
        for split, frame in (('train', train), ('dev', dev)):
            other, _, _ = load_data(args.train_dev, feature, split)
            original_cols = [c for c in frame if not c.startswith('vle_cluster_distance_') and
                             c != 'module_active_rate_last_7d_percentile']
            pd.testing.assert_frame_equal(frame[original_cols], other[original_cols])
        if args.smoke:
            train, dev = small(train), small(dev)
        fit_frame = pd.concat([train, dev], ignore_index=True)
        config = read_json(args.retrain_test/'config/feature_sets.json')
        if config != read_json(args.train_dev/'config/feature_sets.json'):
            raise ValueError('Feature configuration differs between stages')
        print(f'RETRAIN {name}/{feature}/{condition}: fit_rows={len(fit_frame)}, params={best["params"]}', flush=True)
        item = fit(name, best['params'], condition, feature, config, spec, fit_frame, None, args,
                   epochs=best['best_epoch'])
        persist_model(folder, item)
        test, _, test_hash = load_data(args.retrain_test, feature, 'test')
        if args.smoke:
            test = small(test)
        pred, probs, decision = predict(item, test, args)
        save_scores(folder, 'test', test, pred, probs, decision)
        write_json(folder/'best_params.json', best)
        write_json(folder/'run_metadata.json', {'model': name, 'feature': feature, 'condition': condition,
                   'seed': 42, 'fit_rows': len(fit_frame), 'test_rows': len(test), 'test_sha256': test_hash,
                   'best_params_sha256': sha(source/'best_params.json'), 'epochs': item.get('best_epoch'),
                   'resampled_counts': item['resampled_counts'], 'environment': environment()})
        write_json(folder/'completion.json', {'identity': final_identity,
                   'files': {f: sha(folder/f) for f in ('test_metrics.json', 'test_predictions.csv', 'pipeline.joblib')}})

def summaries(output):
    for stage in ('dev', 'test'):
        rows = []
        root = output/stage
        if not root.exists():
            continue
        for p in root.rglob(f'{stage}_metrics.json'):
            if not ((p.parent/'selection_lock.json').exists() if stage == 'dev' else (p.parent/'completion.json').exists()):
                continue
            parts = p.relative_to(root).parts
            rows.append({'model': parts[0], 'feature': parts[1], 'condition': parts[2], 'seed': 42, **read_json(p)})
        if rows:
            table = pd.DataFrame(rows).sort_values(['model', 'feature', 'condition'])
            table.to_csv(output/f'summary_{stage}.csv', index=False)
            print(table[['model', 'feature', 'condition', 'macro_f1', 'accuracy', 'risk_recall_mean']].to_string(index=False), flush=True)

def main():
    exp = read_json(ROOT/'config/experiment.json')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('dev', 'final', 'all'), default='all')
    parser.add_argument('--model', choices=exp['models'])
    parser.add_argument('--feature', choices=FEATURES)
    parser.add_argument('--condition', choices=CONDITIONS)
    parser.add_argument('--train-dev', type=Path, default=ROOT.parent/'BAN_GIAO_DATA_TRAIN_DEV')
    parser.add_argument('--retrain-test', type=Path, default=ROOT.parent/'BAN_GIAO_DATA_RETRAIN_TEST')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--smoke', action='store_true', help='72 imbalanced rows/split, 1 trial, 2 DL epochs; separate outputs')
    args = parser.parse_args()
    args.train_dev = args.train_dev.resolve()
    args.retrain_test = args.retrain_test.resolve()
    args.output = (args.output or ROOT/('results_smoke' if args.smoke else 'results')).resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    marker = args.output/'mode.json'
    mode = {'smoke': args.smoke}
    if marker.exists() and read_json(marker) != mode:
        raise ValueError('Cannot mix smoke and official outputs')
    write_json(marker, mode)
    cells = list(product([args.model] if args.model else exp['models'],
                         [args.feature] if args.feature else FEATURES,
                         [args.condition] if args.condition else CONDITIONS))
    # Complete all requested Dev locks before any final Test evaluation.
    for stage in (('dev', 'final') if args.stage == 'all' else (args.stage,)):
        for name, feature, condition in cells:
            try:
                (dev_cell if stage == 'dev' else final_cell)(name, feature, condition, args, exp)
            finally:
                summaries(args.output)

if __name__ == '__main__':
    main()
