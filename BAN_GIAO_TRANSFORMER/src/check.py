"""Validate data contracts, source locks, all-cell results and model replay."""
from __future__ import annotations
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from common import FEATURES,CONDITIONS,KEYS,LABELS,load_data,metrics,read_json,sha,write_json,matches_hash,check_environment
from models import MODELS
from engine import predict
from experiment import identity,verify_lock,small

ROOT=Path(__file__).resolve().parents[1]

def check_manifest(root):
    table=pd.read_csv(root/'metadata/data_manifest.csv',dtype=str)
    if table.file.duplicated().any():
        raise ValueError('Duplicate manifest entries')
    for row in table.itertuples():
        path=root/row.file
        if not path.is_file() or not matches_hash(path,row.sha256):
            raise ValueError(f'Manifest mismatch: {path}')
    return len(table)

def check_data(train_dev,final):
    check_environment(ROOT)
    config=read_json(train_dev/'config/feature_sets.json')
    if config!=read_json(final/'config/feature_sets.json'):
        raise ValueError('Feature configurations differ between stages')
    if config['version']!='DS317-dataset-v2.1.0' or config['cutoff_day_inclusive']!=27 or tuple(config['feature_sets'])!=FEATURES or config['labels']!=LABELS:
        raise ValueError('Wrong dataset version, cutoff, features or labels')
    if list((train_dev/'data').glob('*_test.csv')):
        raise ValueError('Train/Dev handoff contains Test')
    counts={'hpo_manifest_entries':check_manifest(train_dev),'final_manifest_entries':check_manifest(final)}
    for stage,root,splits in [('hpo',train_dev,('train','dev')),('final',final,('train','dev','test'))]:
        for split in splits:
            reference=None
            for feature in FEATURES:
                frame,spec,_=load_data(root,feature,split)
                signature=frame[KEYS+['pa2_label','dataset_split']]
                if reference is None:
                    reference=signature
                pd.testing.assert_frame_equal(signature,reference)
                columns=[c for k in ('numeric','binary','categorical') for c in spec[k]]
                if len(columns)!=len(set(columns)):
                    raise ValueError('Duplicate model inputs')
                if stage=='final' and split!='test':
                    other,_,_=load_data(train_dev,feature,split)
                    inherited=[c for c in frame if not c.startswith('vle_cluster_distance_') and c!='module_active_rate_last_7d_percentile']
                    pd.testing.assert_frame_equal(frame[inherited],other[inherited])
    for relative,expected in read_json(ROOT/'config/source_lock.json')['sha256'].items():
        if sha(ROOT/relative)!=expected:
            raise ValueError(f'Source lock mismatch: {relative}')
    print('PASS 30 data CSVs, stage inheritance, enrollment keys and source locks')
    return counts

def validate_results(args):
    results=args.results.resolve()
    protocol=read_json(results/'protocol.json')
    if protocol['smoke']!=args.smoke:
        raise ValueError('Wrong result mode')
    expected_trials=2 if args.smoke else 30
    counts={}
    for stage,marker,root in [('dev','selection_lock.json',args.train_dev),('test','completion.json',args.retrain_test)]:
        completed=0
        for model in MODELS:
            for feature in FEATURES:
                for condition in CONDITIONS:
                    folder=results/stage/model/feature/condition
                    if stage=='test':
                        folder=folder/'42'
                    if not (folder/marker).exists():
                        if args.require_complete:
                            raise ValueError(f'Missing {stage} cell: {folder}')
                        continue
                    dev_folder=results/'dev'/model/feature/condition
                    best=read_json(dev_folder/'best_params.json')
                    current={**identity(args.train_dev,feature),'smoke':args.smoke,
                             'device_requested':best['identity']['device_requested']}
                    verify_lock(dev_folder,current)
                    if best.get('smoke')!=args.smoke or best['n_complete']!=expected_trials:
                        raise ValueError(f'Incomplete HPO: {dev_folder}')
                    if read_json(dev_folder/'selection_lock.json')['trial_budget']!=expected_trials:
                        raise ValueError('Wrong trial budget in lock')
                    lock=read_json(folder/marker)
                    if any(sha(folder/f)!=h for f,h in lock['files'].items()):
                        raise ValueError(f'Result hash mismatch: {folder}')
                    if stage=='test':
                        expected_identity={'dev_lock':sha(dev_folder/'selection_lock.json'),
                            'manifest':sha(args.retrain_test/'metadata/data_manifest.csv'),'identity':current}
                        if lock['identity']!=expected_identity:
                            raise ValueError(f'Test lineage differs from Dev/data: {folder}')
                    frame,_,_=load_data(root,feature,stage)
                    if args.smoke:
                        frame=small(frame)
                    saved=pd.read_csv(folder/f'{stage}_predictions.csv')
                    signature=saved[KEYS+['y_true']].rename(columns={'y_true':'pa2_label'})
                    pd.testing.assert_frame_equal(signature,frame[KEYS+['pa2_label']])
                    if not saved.y_pred.isin(LABELS).all():
                        raise ValueError('Invalid predicted labels')
                    actual=metrics(saved.y_true,saved.y_pred)
                    recorded=read_json(folder/f'{stage}_metrics.json')
                    if set(actual)!=set(recorded) or any(abs(actual[k]-recorded[k])>1e-10 for k in actual):
                        raise ValueError(f'Metrics mismatch: {folder}')
                    from sklearn.metrics import confusion_matrix
                    confusion=pd.read_csv(folder/'confusion_matrix.csv',index_col=0)
                    if list(confusion.index)!=LABELS or list(confusion.columns)!=LABELS or not np.array_equal(confusion.to_numpy(),confusion_matrix(saved.y_true,saved.y_pred,labels=LABELS)):
                        raise ValueError(f'Confusion matrix differs: {folder}')
                    item=joblib.load(folder/'pipeline.joblib')
                    if item['params']!=best['params'] or item['best_epoch']!=best['best_epoch']:
                        raise ValueError('Checkpoint does not match winning parameters/epoch')
                    pred,probs=predict(item,frame,args.device)
                    saved_probs=saved[[f'p_{label}' for label in LABELS]].to_numpy()
                    if not np.array_equal(pred,saved.y_pred.to_numpy()) or not np.allclose(probs,saved_probs,atol=1e-5,rtol=1e-5):
                        raise ValueError(f'Checkpoint replay differs: {folder}')
                    if not np.isfinite(saved_probs).all() or (saved_probs<0).any() or (saved_probs>1).any() or not np.allclose(saved_probs.sum(1),1,atol=1e-5):
                        raise ValueError('Invalid saved probabilities')
                    completed+=1
                    print(f'PASS replay {stage}/{model}/{feature}/{condition}',flush=True)
        counts[stage]=completed
        print(f'PASS {stage}: {completed}/36 cells')
    return counts

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-dev',type=Path,default=ROOT.parent/'BAN_GIAO_DATA_TRAIN_DEV')
    parser.add_argument('--retrain-test',type=Path,default=ROOT.parent/'BAN_GIAO_DATA_RETRAIN_TEST')
    parser.add_argument('--report',type=Path)
    parser.add_argument('--results',type=Path)
    parser.add_argument('--require-complete',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    args=parser.parse_args()
    args.train_dev=args.train_dev.resolve();args.retrain_test=args.retrain_test.resolve()
    if args.require_complete and args.results is None:
        parser.error('--require-complete needs --results')
    report={'data':check_data(args.train_dev,args.retrain_test)}
    if args.results is not None:
        report['results']=validate_results(args)
    if args.report:
        write_json(args.report,report)

if __name__=='__main__':
    main()
