"""Local Git clone and CRLF/LF checks; optionally replay the completed smoke suite."""
from pathlib import Path
import argparse
import hashlib
import os
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from common import sha,matches_hash,read_json

def run(command):
    result=subprocess.run(command,text=True,encoding='utf-8',errors='replace',capture_output=True)
    if result.returncode:
        raise RuntimeError(f'{command}\n{result.stdout}\n{result.stderr}')
    return result.stdout

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True,help='New empty directory for local Git fixtures')
    p.add_argument('--train-dev',type=Path,required=True)
    p.add_argument('--retrain-test',type=Path,required=True)
    p.add_argument('--smoke-results',type=Path)
    args=p.parse_args()
    args.work=args.work.resolve()
    if args.work.exists():
        raise FileExistsError(args.work)
    args.work.mkdir(parents=True)
    source=args.work/'source'
    shutil.copytree(ROOT,source,ignore=shutil.ignore_patterns('.git','.venv','__pycache__','results*'))
    run(['git','-C',str(source),'init','-b','main'])
    run(['git','-C',str(source),'-c','core.autocrlf=true','add','.'])
    run(['git','-C',str(source),'-c','user.name=Local verification','-c','user.email=verification@example.invalid',
         'commit','-m','Local clone verification fixture'])
    for name,setting in [('clone_lf','false'),('clone_windows','true')]:
        clone=args.work/name
        run(['git','-c',f'core.autocrlf={setting}','clone',str(source),str(clone)])
        for directory in ('src','config'):
            for original in (ROOT/directory).rglob('*'):
                if original.suffix in ('.py','.json'):
                    assert sha(original)==sha(clone/original.relative_to(ROOT))
        for relative,expected in read_json(clone/'config/source_lock.json')['sha256'].items():
            assert sha(clone/relative)==expected
        # Deliberate CRLF conversion is tolerated; code changes are rejected.
        original=clone/'vendor/t2g/t2g_former.py'
        raw=original.read_bytes().replace(b'\r\n',b'\n')
        crlf=args.work/(name+'_crlf.py')
        crlf.write_bytes(raw.replace(b'\n',b'\r\n'))
        assert sha(original)==sha(crlf)
        expected_crlf=hashlib.sha256(crlf.read_bytes()).hexdigest()
        assert matches_hash(original,expected_crlf)
        crlf.write_bytes(crlf.read_bytes()+b'\n# changed code\n')
        assert not matches_hash(crlf,hashlib.sha256(raw).hexdigest())
        print('PASS clone and newline integrity:',name,flush=True)
        if name=='clone_windows' and args.smoke_results is not None:
            command=[sys.executable,'-X','utf8','-B',str(clone/'src/check.py'),
                     '--train-dev',str(args.train_dev.resolve()),'--retrain-test',str(args.retrain_test.resolve()),
                     '--results',str(args.smoke_results.resolve()),'--smoke','--require-complete','--device','cpu']
            output=run(command)
            (args.work/'replay.log').write_text(output,encoding='utf-8')
            print(output[-400:],flush=True)
    print('PASS local Git clone fixtures')

if __name__=='__main__':
    main()
