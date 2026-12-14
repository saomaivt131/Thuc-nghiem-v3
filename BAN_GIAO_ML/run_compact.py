"""Compact console for the unchanged, fully logged experiment runner."""
from __future__ import annotations
import argparse
from collections import deque
import csv
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent

def update_best(output, cell, record, cache):
    """Report the highest completed Macro-F1, including trials from a resumed study."""
    if cell not in cache:
        candidates = []
        _, name, feature, condition = cell
        path = output/'dev'/name/feature/condition/'trials.csv'
        if path.exists():
            with path.open(encoding='utf-8-sig', newline='') as handle:
                for row in csv.DictReader(handle):
                    if row.get('state') == 'COMPLETE' and row.get('value'):
                        candidates.append((float(row['value']), int(row['number'])))
        cache[cell] = min(candidates, key=lambda x: (-x[0], x[1])) if candidates else None
    candidate = (float(record['macro_f1']), int(record['trial']))
    previous = cache[cell]
    if previous is None or (-candidate[0], candidate[1]) < (-previous[0], previous[1]):
        cache[cell] = candidate
    return cache[cell]

def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--stage', default='all')
    parser.add_argument('--model')
    parser.add_argument('--feature')
    parser.add_argument('--condition')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    opts, _ = parser.parse_known_args()
    command = [sys.executable, '-X', 'utf8', '-u', '-B', str(ROOT/'src/run.py'), *sys.argv[1:]]
    if '--help' in sys.argv or '-h' in sys.argv:
        return subprocess.call(command)
    config = json.loads((ROOT/'config/experiment.json').read_text(encoding='utf-8'))
    total = ((1 if opts.model else len(config['models'])) *
             (1 if opts.feature else len(config['features'])) *
             (1 if opts.condition else len(config['conditions'])))
    output = (opts.output or ROOT/('results_smoke' if opts.smoke else 'results')).resolve()
    logs = output/'terminal_logs'
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs/f'run_{time.time_ns()}.log'
    print(f'\n{"SMOKE" if opts.smoke else "EXPERIMENT"} | {opts.model or ", ".join(config["models"])} | {total} cells/stage', flush=True)
    if opts.smoke:
        print('72 rows/split | 1 trial/cell | at most 2 DL epochs | technical check only', flush=True)
    print(f'Output: {output}\n', flush=True)
    kwargs = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == 'win32' else {}
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding='utf-8', errors='replace', bufsize=1, **kwargs)
    tail = deque(maxlen=35)
    current = None
    best_by_cell = {}
    seen = {'DEV': set(), 'TEST': set()}
    rows = {'dev': [], 'test': []}

    def select(stage, name, feature, condition):
        nonlocal current
        key = (name, feature, condition)
        if current != (stage, *key):
            seen[stage].add(key)
            current = (stage, *key)
            print(f'[{stage} {len(seen[stage]):02d}/{total:02d}] {name} | {feature} | {condition}', flush=True)

    try:
        with log_path.open('w', encoding='utf-8') as log:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                tail.append(line.rstrip())
                stripped = line.strip()
                m = re.match(r'HPO ([^/]+)/([^/]+)/([^ ]+) trial=(\d+) ', stripped)
                if m:
                    select('DEV', m[1], m[2], m[3])
                    continue
                m = re.match(r'RETRAIN ([^/]+)/([^/]+)/([^:]+): fit_rows=(\d+)', stripped)
                if m:
                    select('TEST', m[1], m[2], m[3])
                    print(f'  Fit {int(m[4]):,} rows using locked parameters', flush=True)
                    continue
                m = re.match(r'Already (locked|completed): ([^/]+)/([^/]+)/(.+)', stripped)
                if m:
                    select('DEV' if m[1]=='locked' else 'TEST', m[2], m[3], m[4])
                    print('  Done previously; verified and skipped', flush=True)
                    continue
                if re.match(r'.+ epoch=\d+/\d+ loss=', stripped):
                    # Epoch details are already written to the full terminal log.
                    continue
                if stripped.startswith('{'):
                    try:
                        record = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if 'macro_f1' not in record:
                        continue
                    values = f'F1={record["macro_f1"]:.4f} | Acc={record["accuracy"]:.4f} | RiskRecall={record["risk_recall_mean"]:.4f}'
                    if 'trial' in record:
                        best_value, best_number = update_best(output, current, record, best_by_cell)
                        print(f'  Trial {int(record["trial"]):02d} finished | {values} | '
                              f'Best: trial {best_number:02d}, F1={best_value:.4f}', flush=True)
                    elif record.get('stage') in rows:
                        stage = record['stage']
                        print(f'  {stage.upper()} saved | {values}\n', flush=True)
                        if current:
                            rows[stage].append((*current[1:], record['macro_f1'], record['accuracy'], record['risk_recall_mean']))
            result = proc.wait()
    except KeyboardInterrupt:
        try:
            proc.send_signal(signal.CTRL_BREAK_EVENT if sys.platform=='win32' else signal.SIGINT)
            proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            proc.terminate()
        print(f'Interrupted. Full log: {log_path}', flush=True)
        return 130
    if result:
        print('\nRun failed. Last output:', flush=True)
        print('\n'.join(tail), flush=True)
    else:
        for stage, values in rows.items():
            if values:
                print(f'\n{stage.upper()} SUMMARY')
                print(f'{"Model":<10} {"Feature":<23} {"S":<3} {"F1":>8} {"Acc":>8} {"RiskR":>8}')
                for name, feature, condition, f1, acc, risk in values:
                    print(f'{name:<10} {feature:<23} {condition:<3} {f1:>8.4f} {acc:>8.4f} {risk:>8.4f}')
        print('\nCompleted. Full metrics remain in summary CSV and per-cell JSON files.', flush=True)
    print(f'Full terminal log: {log_path}', flush=True)
    return result

if __name__ == '__main__':
    raise SystemExit(main())
