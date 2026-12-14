"""Technical pilot on full real Train/Dev; never opens Test or selects official params."""
from pathlib import Path
import argparse
import sys
import joblib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from common import load_data,read_json,save_scores,write_json,check_environment
from engine import fit,predict

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-dev',type=Path,default=ROOT.parent/'BAN_GIAO_DATA_TRAIN_DEV')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda','auto'),default='auto')
    args=p.parse_args()
    check_environment(ROOT)
    train,spec,_=load_data(args.train_dev,'F2_gomcum_phanvi','train')
    dev,_,_=load_data(args.train_dev,'F2_gomcum_phanvi','dev')
    params={
        'FT-Transformer':{'n_blocks':3,'d_block':192,'attention_dropout':0.2,'ffn_dropout':0.1,
                         'residual_dropout':0.0,'batch_size':128,'learning_rate':1e-4,'weight_decay':1e-5},
        'T2G-Former':{'n_layers':3,'d_token':192,'attention_dropout':0.2,'ffn_dropout':0.1,
                     'batch_size':128,'learning_rate':1e-4,'column_learning_rate':0.01,'weight_decay':1e-5}}
    report={}
    for name,parameters in params.items():
        folder=args.output/name
        folder.mkdir(parents=True,exist_ok=True)
        item=fit(name,parameters,'S2',spec,train,dev,{'max_epochs':1,'min_epochs':1,'patience_epochs':1},device=args.device)
        if len(set(item['resampled_counts'].values()))!=1 or sum(item['resampled_counts'].values())<=len(train):
            raise AssertionError('SMOTENC did not actually balance full Train')
        joblib.dump(item,folder/'pipeline.joblib')
        pred,probs=predict(item,dev,args.device)
        loaded=joblib.load(folder/'pipeline.joblib')
        replay,replay_probs=predict(loaded,dev,args.device)
        assert np.array_equal(pred,replay) and np.allclose(probs,replay_probs,atol=1e-6)
        score=save_scores(folder,'dev',dev,pred,probs)
        report[name]={'train_rows':len(train),'dev_rows':len(dev),'condition':'S2',
                      'feature':'F2_gomcum_phanvi','epochs':1,'resampled_counts':item['resampled_counts'],
                      'checkpoint_replay':True,'metrics':score}
    write_json(args.output/'report.json',report)
    print('PASS full Train/Dev S2 pilot and checkpoint replay for both models')

if __name__=='__main__':
    main()
