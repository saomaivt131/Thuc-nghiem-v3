"""Ensure a self-consistent prediction CSV with wrong enrollment order is rejected."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import shutil
import sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from common import read_json,write_json,sha
from check import validate_results

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--train-dev',type=Path,required=True)
    p.add_argument('--retrain-test',type=Path,required=True)
    args=p.parse_args()
    if args.work.exists():
        raise FileExistsError(args.work)
    args.work.mkdir(parents=True)
    shutil.copy2(args.results/'protocol.json',args.work/'protocol.json')
    relative=Path('dev/FT-Transformer/F0/S0')
    shutil.copytree(args.results/relative,args.work/relative,ignore=shutil.ignore_patterns('trial_checkpoints'))
    folder=args.work/relative
    frame=pd.read_csv(folder/'dev_predictions.csv')
    # Same labels, scores, probabilities and row count, but wrong enrollment order.
    frame.iloc[::-1].to_csv(folder/'dev_predictions.csv',index=False)
    lock=read_json(folder/'selection_lock.json')
    lock['files']['dev_predictions.csv']=sha(folder/'dev_predictions.csv')
    write_json(folder/'selection_lock.json',lock)
    options=SimpleNamespace(results=args.work,smoke=True,require_complete=False,
                            train_dev=args.train_dev,retrain_test=args.retrain_test,device='cpu')
    try:
        validate_results(options)
    except AssertionError:
        print('PASS: reordered enrollment predictions rejected despite consistent metric/hash')
    else:
        raise AssertionError('Validator failed to reject wrong enrollment alignment')

if __name__=='__main__':
    main()
