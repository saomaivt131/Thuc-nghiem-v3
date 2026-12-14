"""Compare vendored source ASTs and optimizer groups with pinned author implementations."""
from pathlib import Path
import ast
import sys
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from models import build_model,make_optimizer
from common import read_json,sha,check_environment

def main():
    check_environment(ROOT)
    pairs=[('vendor/ft/rtdl_revisiting_models.py','references/rtdl-revisiting-models/package/rtdl_revisiting_models.py'),
           ('vendor/t2g/t2g_former.py','references/t2g-former/bin/t2g_former.py')]
    for left,right in pairs:
        assert ast.dump(ast.parse((ROOT/left).read_text(encoding='utf-8')))==ast.dump(ast.parse((ROOT/right).read_text(encoding='utf-8')))
        print('PASS author source AST:',left)
    for relative,expected in read_json(ROOT/'config/source_lock.json')['sha256'].items():
        assert sha(ROOT/relative)==expected
    for name in ('FT-Transformer','T2G-Former'):
        torch.manual_seed(42)
        model,architecture=build_model(name,10,[3,4])
        optimizer=make_optimizer(name,model,{'learning_rate':1e-4,'column_learning_rate':0.01,'weight_decay':1e-5})
        grouped=[id(p) for group in optimizer.param_groups for p in group['params']]
        assert len(grouped)==len(set(grouped)) and set(grouped)=={id(p) for p in model.parameters()}
        if name=='T2G-Former':
            for parameter_name,parameter in model.named_parameters():
                group=next(g for g in optimizer.param_groups if any(p is parameter for p in g['params']))
                column=any(s in parameter_name for s in ('.col_head','.col_tail'))
                no_decay=column or any(s in parameter_name for s in ('tokenizer','.norm','.bias'))
                assert group['weight_decay']==(0 if no_decay else 1e-5)
                assert group['lr']==(0.01 if column else 1e-4)
        model.eval()
        with torch.no_grad():
            logits=model(torch.randn(5,10),torch.stack([torch.randint(0,3,(5,)),torch.randint(0,4,(5,))],1))
        assert logits.shape==(5,4) and torch.isfinite(logits).all()
        print('PASS optimizer partition and four-class forward:',name)

if __name__=='__main__':
    main()
