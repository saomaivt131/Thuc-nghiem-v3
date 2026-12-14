"""Build portable 6F data packages, preserving V1 values and stage-specific transforms."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(HERE))
import build_features as f34
import build_features_f5 as f5
from f5_variant_features import EngagementClusterDistances, ModuleActivityPercentile
from sklearn.pipeline import Pipeline

VLE = ['days_since_last_vle','active_rate_last_7d','active_rate_change_7d',
       'max_gap_between_active_days','log_click_change_w4_w3','practice_active_rate_last14',
       'practice_active_rate_change_7d','days_since_last_forum','new_site_share_last7']
ASSESS = ['days_since_latest_required_due','oldest_unsubmitted_due_age','vle_change_around_due','recent_vle_x_no_due']
VARIANTS = {'F2_gomcum':'cluster','F2_phanvi':'percentile','F2_gomcum_phanvi':'both'}
SPLITS = {'train':{'2013B','2013J'},'dev':{'2014B'},'test':{'2014J'}}
ROWS = {'train':11806,'dev':6509,'test':9213}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def strings(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False,encoding='utf-8-sig')

def verify_source(root, relative):
    manifest = strings(root/'metadata/data_manifest.csv').set_index('file')
    actual=sha(root/relative)
    if not manifest.index.is_unique or manifest.at[relative,'sha256'] != actual:
        raise ValueError(f'Source hash mismatch: {root/relative}')
    return actual

def config_v2(source):
    result=json.loads(json.dumps(source))
    result['version']='DS317-dataset-v2.1.0'
    result['feature_sets']={}
    for name,ancestor,added in [('F0','F0',VLE),('F1','F1',VLE+ASSESS),('F2_base','F2',VLE+ASSESS)]:
        spec=json.loads(json.dumps(source['feature_sets'][ancestor]))
        spec['numeric']+=added
        spec['feature_set_legacy']=ancestor
        result['feature_sets'][name]=spec
    for name,mode in VARIANTS.items():
        spec=json.loads(json.dumps(result['feature_sets']['F2_base']))
        if mode in ('cluster','both'):
            spec['numeric'] += [f'vle_cluster_distance_{i}' for i in range(3)]
        if mode in ('percentile','both'):
            spec['numeric'] += ['module_active_rate_last_7d_percentile']
        result['feature_sets'][name]=spec
    return result

def write_metadata(root, v1_final, config, exports):
    """Keep the V1 dictionary and document every new model input explicitly."""
    dictionary=strings(v1_final/'metadata/data_dictionary.csv')
    all_names=list(config['feature_sets'])
    for i,row in dictionary.iterrows():
        c=row['column']
        members=[name for name,spec in config['feature_sets'].items()
                 if c in [x for k in ('numeric','binary','categorical') for x in spec[k]]]
        dictionary.at[i,'feature_sets']='|'.join(members if members else all_names)
    descriptions={
        'days_since_last_vle':('27 - last positive-click day','No observed VLE day'),
        'active_rate_last_7d':('Active days in days 21-27 / registered days in that window','Not applicable in fixed cohort'),
        'active_rate_change_7d':('Week4 active-day rate - week3 active-day rate','Registered after day 14'),
        'max_gap_between_active_days':('Largest consecutive active-day difference minus 1','Fewer than 2 active days'),
        'log_click_change_w4_w3':('log1p(clicks_week_4) - log1p(clicks_week_3)','Registered after day 14'),
        'practice_active_rate_last14':('Days with quiz/externalquiz / registered days in days 14-27','Not applicable in fixed cohort'),
        'practice_active_rate_change_7d':('Practice-day rate week4 - week3','Registered after day 14'),
        'days_since_last_forum':('27 - last positive forumng-click day','No observed forum click'),
        'new_site_share_last7':('Unique week4 sites first seen in week4 / unique week4 sites','No site clicked in week4'),
        'days_since_latest_required_due':('27 - latest required due date at cutoff','No required due assessment'),
        'oldest_unsubmitted_due_age':('27 - oldest required due date with no submission by cutoff','No outstanding required due assessment'),
        'vle_change_around_due':('Active-day rate after latest due - before due; up to 7 days each, excluding due day','No due or fewer than 3 observed days on either side'),
        'recent_vle_x_no_due':('active_rate_last_7d if no required due assessment, else 0','Not applicable'),
        'module_active_rate_last_7d_percentile':('(count below x + 0.5*count equal x) / module reference size; pooled fallback','Missing active_rate_last_7d'),
    }
    for i in range(3):
        descriptions[f'vle_cluster_distance_{i}']=(f'Euclidean distance to centroid {i}; median, StandardScaler, KMeans(k=3,n_init=20,seed=42)','None after fit imputation')
    added=[]
    for c,(description,missing) in descriptions.items():
        members=[name for name,spec in config['feature_sets'].items() if c in spec['numeric']]
        added.append({'column':c,'model_input':True,'logical_type':'numeric',
            'feature_sets':'|'.join(members),'description_vi':description,'unit':'see formula',
            'domain':'see formula','source':'VLE/assessment cutoff features; inherited experimental builders',
            'availability':'Observed through day27; learned statistics fit on stage-specific real fit rows',
            'zero_meaning':'A valid observed numeric value; not a missing-value marker',
            'missing_or_special':missing})
    pd.concat([dictionary,pd.DataFrame(added)],ignore_index=True).to_csv(root/'metadata/data_dictionary.csv',index=False,encoding='utf-8-sig')
    keys=[]
    coverage=[]
    for split in exports:
        frame=pd.read_csv(root/'data'/f'F2_base_{split}.csv',encoding='utf-8-sig')
        keys.append(frame[f34.KEYS+['pa2_label','dataset_split']])
        for c in VLE+ASSESS:
            coverage.append({'split':split,'feature':c,'rows':len(frame),'nonmissing':int(frame[c].notna().sum()),
                             'coverage_pct':100*frame[c].notna().mean()})
    joined=pd.concat(keys,ignore_index=True)
    if joined.duplicated(f34.KEYS).any():
        raise ValueError('Duplicate enrollment keys across splits')
    joined.to_csv(root/'metadata/split_manifest.csv',index=False)
    pd.DataFrame(coverage).to_csv(root/'metadata/feature_coverage.csv',index=False)
    joined.groupby(['dataset_split','code_presentation','pa2_label']).size().rename('rows').reset_index().to_csv(
        root/'metadata/label_distribution.csv',index=False)

def build(v1_train_dev, v1_final, feature_branch, output):
    sources={}
    for relative in ('config/feature_sets.json','src/pa2_preprocessing.py'):
        sources['v1/'+relative]=verify_source(v1_final,relative)
        if verify_source(v1_train_dev,relative)!=sources['v1/'+relative]:
            raise ValueError(f'V1 packages differ: {relative}')
    config=config_v2(json.loads((v1_final/'config/feature_sets.json').read_text(encoding='utf-8')))
    frames={}
    for split,periods in SPLITS.items():
        inherited={}
        for name in ('F0','F1','F2'):
            relative=f'data/{name}_{split}.csv'
            sources['v1/'+relative]=verify_source(v1_final,relative)
            if split!='test' and verify_source(v1_train_dev,relative)!=sources['v1/'+relative]:
                raise ValueError(f'V1 handoffs differ: {relative}')
            frame=strings(v1_final/relative)
            if len(frame)!=ROWS[split] or set(frame.code_presentation)!=periods or not frame.dataset_split.eq(split.capitalize()).all() or frame.duplicated(f34.KEYS).any():
                raise ValueError(f'Invalid V1 split: {relative}')
            inherited[name]=frame
        for a,b in [('F0','F1'),('F1','F2')]:
            pd.testing.assert_frame_equal(inherited[a],inherited[b][inherited[a].columns])
        relative=f'data/F5_{split}.csv'
        sources['branch/'+relative]=verify_source(feature_branch,relative)
        extension=strings(feature_branch/relative)
        pd.testing.assert_frame_equal(inherited['F2'],extension[inherited['F2'].columns])
        frames[split]={}
        for name,ancestor,added in [('F0','F0',VLE),('F1','F1',VLE+ASSESS),('F2_base','F2',VLE+ASSESS)]:
            frame=pd.concat([inherited[ancestor],extension[added]],axis=1)
            pd.testing.assert_frame_equal(frame[inherited[ancestor].columns],inherited[ancestor])
            frames[split][name]=frame
    for stage,folder,fit_splits,exports in [
        ('hpo','BAN_GIAO_DATA_TRAIN_DEV',('train',),('train','dev')),
        ('final','BAN_GIAO_DATA_RETRAIN_TEST',('train','dev'),('train','dev','test'))]:
        root=output/folder
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f'Output must be empty: {root}')
        for part in ('data','config','src','metadata','pipelines'):
            (root/part).mkdir(parents=True,exist_ok=True)
        (root/'config/feature_sets.json').write_text(json.dumps(config,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        for module in ('pa2_preprocessing.py','f5_variant_features.py'):
            origin = v1_final/'src'/module if module=='pa2_preprocessing.py' else HERE/module
            shutil.copy2(origin,root/'src'/module)
        manifest=[]
        def save(frame,name,split):
            path=root/'data'/f'{name}_{split}.csv'
            frame.to_csv(path,index=False,encoding='utf-8-sig')
            saved=strings(path)
            base=frames[split]['F2_base'] if name in VARIANTS else frames[split][name]
            pd.testing.assert_frame_equal(saved[base.columns],base)
            manifest.append({'file':f'data/{name}_{split}.csv','split':split.capitalize(),
                             'rows':len(frame),'columns':len(frame.columns),'sha256':sha(path),
                             'fit_splits':'+'.join(fit_splits),'cutoff_day_inclusive':27})
        for split in exports:
            for name,frame in frames[split].items():
                save(frame,name,split)
        numeric_frames={s:pd.read_csv(v1_final/'data'/f'F2_{s}.csv',encoding='utf-8-sig') for s in ()}
        numeric_frames={s:frames[s]['F2_base'].apply(lambda c: pd.to_numeric(c.replace('',float('nan')),errors='coerce')
                       if c.name in config['feature_sets']['F2_base']['numeric'] else c) for s in SPLITS}
        fit_frame=pd.concat([numeric_frames[s] for s in fit_splits],ignore_index=True)
        for name,mode in VARIANTS.items():
            steps=[]
            if mode in ('cluster','both'):
                steps.append(('cluster',EngagementClusterDistances(random_state=42)))
            if mode in ('percentile','both'):
                steps.append(('percentile',ModuleActivityPercentile()))
            transformer=Pipeline(steps).fit(fit_frame)
            joblib.dump(transformer,root/'pipelines'/f'{name}.joblib')
            for split in exports:
                augmented=transformer.transform(numeric_frames[split])
                added=[c for c in augmented if c not in frames[split]['F2_base']]
                frame=pd.concat([frames[split]['F2_base'],augmented[added]],axis=1)
                save(frame,name,split)
        for relative in ['config/feature_sets.json',*(f'src/{n}' for n in ('pa2_preprocessing.py','f5_variant_features.py')),
                         *(f'pipelines/{n}.joblib' for n in VARIANTS)]:
            manifest.append({'file':relative,'sha256':sha(root/relative)})
        pd.DataFrame(manifest).to_csv(root/'metadata/data_manifest.csv',index=False)
        (root/'metadata/provenance.json').write_text(json.dumps({'version':'dataset-v2','stage':stage,
            'fit_splits':fit_splits,'sources':sources,'inherited_values_match_v1':True,
            'environment':{'pandas':pd.__version__,'sklearn':__import__('sklearn').__version__}},indent=2)+'\n',encoding='utf-8')
        write_metadata(root,v1_final,config,exports)
        readme=PARENT/folder/'README.md'
        if readme.exists() and readme.resolve() != (root/'README.md').resolve():
            shutil.copy2(readme,root/'README.md')
        print(f'PASS {folder}: {6*len(exports)} CSV, fit={fit_splits}',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v1-train-dev',type=Path,required=True)
    p.add_argument('--v1-retrain-test',type=Path,required=True)
    p.add_argument('--feature-branch',type=Path,help='Optional existing FEATURES_F5/outputs; omitted: rebuild from raw')
    p.add_argument('--raw',type=Path,help='OULAD folder with studentVle.csv, vle.csv, assessments.csv, studentAssessment.csv')
    p.add_argument('--output',type=Path,default=PARENT)
    args=p.parse_args()
    if args.feature_branch:
        build(args.v1_train_dev,args.v1_retrain_test,args.feature_branch,args.output)
    else:
        if args.raw is None:
            p.error('--raw is required when --feature-branch is omitted')
        with tempfile.TemporaryDirectory(prefix='ds317-build-') as temporary:
            temporary=Path(temporary)
            f34.BASE=args.v1_retrain_test
            f34.RAW=args.raw
            f34.build(temporary/'F3_F4',400000)
            f5.F4_DATA=temporary/'F3_F4'
            f5.RAW=args.raw
            f5.build(temporary/'F5',400000)
            build(args.v1_train_dev,args.v1_retrain_test,temporary/'F5',args.output)

if __name__=='__main__':
    main()
