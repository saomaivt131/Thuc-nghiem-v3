"""Check handoff data, result completeness and replay saved predictions."""
from pathlib import Path
import argparse
import json
import sys
import joblib
import numpy as np
import pandas as pd
from common import FEATURES, CONDITIONS, LABELS, KEYS, load_data, read_json, metrics, sha

ROOT = Path(__file__).resolve().parents[1]

def check_data(root, splits):
    for split in splits:
        baseline = None
        for feature in FEATURES:
            frame, spec, digest = load_data(root, feature, split)
            keys = frame[KEYS+['pa2_label', 'dataset_split']]
            if baseline is None:
                baseline = keys
            pd.testing.assert_frame_equal(keys, baseline)
            print(f'PASS {feature}/{split}: {len(frame)} rows, {len(frame.columns)} columns')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-dev', type=Path, default=ROOT.parent/'BAN_GIAO_DATA_TRAIN_DEV')
    p.add_argument('--retrain-test', type=Path, default=ROOT.parent/'BAN_GIAO_DATA_RETRAIN_TEST')
    p.add_argument('--results', type=Path)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--require-complete', action='store_true')
    p.add_argument('--device', default='auto', choices=('cpu','cuda','auto'))
    args = p.parse_args()
    check_data(args.train_dev, ('train', 'dev'))
    if list((args.train_dev/'data').glob('*test*')):
        raise ValueError('Train/Dev handoff contains Test CSV')
    check_data(args.retrain_test, ('train','dev','test'))
    if args.results is None:
        return
    from run import predict, small, identity, verify_lock
    exp = read_json(ROOT/'config/experiment.json')
    count = 0
    for stage in ('dev', 'test'):
        for name in exp['models']:
            for feature in FEATURES:
                for condition in CONDITIONS:
                    folder = args.results/stage/name/feature/condition
                    if stage == 'test':
                        folder = folder/'42'
                    marker = folder/('selection_lock.json' if stage == 'dev' else 'completion.json')
                    if not marker.exists():
                        if args.require_complete:
                            raise ValueError(f'Missing cell: {folder}')
                        continue
                    if stage == 'dev':
                        verify_lock(folder, identity(args.train_dev, feature, args.smoke))
                    else:
                        locked = read_json(marker)
                        if any(sha(folder/f) != h for f,h in locked['files'].items()):
                            raise ValueError(f'Final file hash mismatch: {folder}')
                    data_root = args.train_dev if stage == 'dev' else args.retrain_test
                    frame, _, _ = load_data(data_root, feature, stage)
                    if args.smoke:
                        frame = small(frame)
                    saved = pd.read_csv(folder/f'{stage}_predictions.csv')
                    pd.testing.assert_frame_equal(saved[KEYS+['y_true']].rename(columns={'y_true':'pa2_label'}),
                                                  frame[KEYS+['pa2_label']])
                    scores = metrics(saved.y_true, saved.y_pred)
                    for key, value in read_json(folder/f'{stage}_metrics.json').items():
                        if abs(scores[key]-value) > 1e-10:
                            raise ValueError(f'Metric differs: {key} in {folder}')
                    item = joblib.load(folder/'pipeline.joblib')
                    pred, probs, decision = predict(item, frame, args)
                    if not np.array_equal(pred, saved.y_pred.to_numpy()):
                        raise ValueError(f'Replay differs: {folder}')
                    if probs is not None and not np.allclose(probs, saved[[f'p_{l}' for l in LABELS]], atol=1e-6):
                        raise ValueError(f'Probability replay differs: {folder}')
                    count += 1
                    print(f'PASS replay {stage}/{name}/{feature}/{condition}')
    print(f'PASS {count} completed result cells')

if __name__ == '__main__':
    main()
