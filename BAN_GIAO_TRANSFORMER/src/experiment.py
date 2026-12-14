"""Formal Train/Dev HPO and locked Train+Dev/Test for both Transformers."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from itertools import product
import json
import os
from pathlib import Path
import sys
import time

import joblib
import optuna
from optuna.storages.journal import JournalStorage, JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState
import pandas as pd
import torch

from common import FEATURES, CONDITIONS, LABELS, environment, check_environment, load_data, metrics, read_json, save_scores, sha, write_json
from engine import fit, predict
from models import MODELS

ROOT = Path(__file__).resolve().parents[1]


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, value):
        self.terminal.write(value)
        self.log.write(value)
        self.flush()
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


@contextmanager
def cell_logging(folder):
    folder.mkdir(parents=True, exist_ok=True)
    guard = folder / "RUNNING.lock"
    with guard.open("x", encoding="utf-8") as stream:
        stream.write(f"pid={os.getpid()}\n")
    try:
        with (folder / "run.log").open("a", encoding="utf-8") as stream:
            with redirect_stdout(Tee(sys.stdout, stream)), redirect_stderr(Tee(sys.stderr, stream)):
                yield
    finally:
        guard.unlink()


def identity(root, feature):
    check_environment(ROOT)
    source = read_json(ROOT / "config/source_lock.json")["sha256"]
    for relative, expected in source.items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Official source hash mismatch: {relative}")
    return {
        "code": {path.relative_to(ROOT).as_posix(): sha(path)
                 for directory in ("src", "config")
                 for path in sorted((ROOT / directory).rglob("*")) if path.suffix in (".py", ".json")},
        "feature_config": sha(root / "config/feature_sets.json"),
        "train": sha(root / "data" / f"{feature}_train.csv"),
        "dev": sha(root / "data" / f"{feature}_dev.csv"),
        "environment": environment(),
    }


def suggest(trial, model):
    space = read_json(ROOT / "config/search_spaces.json")[model]
    result = {}
    for key, bounds in space.items():
        if key in ("learning_rate", "column_learning_rate", "weight_decay"):
            result[key] = trial.suggest_float(key, bounds[0], bounds[1], log=True)
        else:
            result[key] = trial.suggest_categorical(key, bounds)
    return result


def persist(folder, item):
    joblib.dump(item, folder / "pipeline.joblib")
    joblib.dump({"preprocessor": item["prep"], "smotenc_input": item["fill"]},
                folder / "preprocessor.joblib")
    torch.save(item["state"], folder / "checkpoint.pt")
    pd.DataFrame(item["history"]).to_csv(folder / "training_history.csv", index=False)


def verify_lock(folder, current):
    lock = read_json(folder / "selection_lock.json")
    if lock["identity"] != current or any(sha(folder / name) != digest for name, digest in lock["files"].items()):
        raise ValueError(f"Dev lock mismatch: {folder}")
    return read_json(folder / "best_params.json")


def small(frame):
    return pd.concat([frame.loc[frame.pa2_label.eq(label)].head(count)
                      for label,count in zip(LABELS,(12,16,20,24))],ignore_index=True)


def dev_cell(name, feature, condition, args, exp):
    folder = args.output / "dev" / name / feature / condition
    with cell_logging(folder):
        current = identity(args.train_dev, feature)
        current['smoke'] = args.smoke
        current['device_requested'] = args.device
        if (folder / "identity.json").exists() and read_json(folder / "identity.json") != current:
            raise ValueError(f"Data/code/environment changed; choose a fresh --output: {folder}")
        write_json(folder / "identity.json", current)
        if (folder / "selection_lock.json").exists():
            verify_lock(folder, current)
            print(f"Already locked: {name}/{feature}/{condition}", flush=True)
            return
        train, spec, _ = load_data(args.train_dev, feature, "train")
        dev, _, _ = load_data(args.train_dev, feature, "dev")
        if args.smoke:
            train, dev = small(train), small(dev)
        journal = folder / "study.journal"
        sampler_file = folder / "sampler_state.pkl"
        if sampler_file.exists():
            sampler = joblib.load(sampler_file)
        else:
            if journal.exists():
                raise RuntimeError(f"Sampler state missing; use a fresh output: {folder}")
            sampler = optuna.samplers.TPESampler(seed=exp["seed"], n_startup_trials=exp["tpe_startup_trials"])
        study = optuna.create_study(study_name=f"{name}-{feature}-{condition}",
                                    storage=JournalStorage(JournalFileBackend(
                                        str(journal), lock_obj=JournalFileOpenLock(str(journal)))),
                                    sampler=sampler, direction="maximize", load_if_exists=True)
        for stale in study.get_trials(states=(TrialState.RUNNING,)):
            study.tell(stale.number, state=TrialState.FAIL)
        if not study.trials:
            defaults = {"FT-Transformer": {"n_blocks": 3, "d_block": 192,
                        "attention_dropout": 0.2, "ffn_dropout": 0.1, "residual_dropout": 0.0,
                        "batch_size": 128, "learning_rate": 1e-4, "weight_decay": 1e-5},
                        "T2G-Former": {"n_layers": 3, "d_token": 192,
                        "attention_dropout": 0.2, "ffn_dropout": 0.1, "batch_size": 128,
                        "learning_rate": 1e-4, "column_learning_rate": 0.01, "weight_decay": 1e-5}}
            study.enqueue_trial(defaults[name])
        joblib.dump(study.sampler, sampler_file)
        artifacts = folder / "trial_checkpoints"
        artifacts.mkdir(exist_ok=True)

        def objective(trial):
            params = suggest(trial, name)
            print(f"HPO {name}/{feature}/{condition} trial={trial.number} params={params}", flush=True)
            started = time.perf_counter()
            item = fit(name, params, condition, spec, train, dev, exp, device=args.device)
            pred, probs = predict(item, dev, args.device)
            score = metrics(dev.pa2_label, pred)
            trial.set_user_attr("metrics", score)
            trial.set_user_attr("best_epoch", item["best_epoch"])
            trial.set_user_attr("seconds", time.perf_counter() - started)
            joblib.dump(item, artifacts / f"{trial.number}.joblib")
            print(json.dumps({"trial": trial.number, **score}), flush=True)
            return score["macro_f1"]

        def callback(study, trial):
            joblib.dump(study.sampler, sampler_file)
            study.trials_dataframe().to_csv(folder / "trials.csv", index=False)

        while len(study.get_trials(states=(TrialState.COMPLETE,))) < exp["trial_budget_complete"]:
            attempted = sum(t.state != TrialState.WAITING for t in study.trials)
            if attempted >= exp["trial_attempt_cap"]:
                raise RuntimeError(f"Attempt cap reached: {folder}")
            study.optimize(objective, n_trials=1, callbacks=[callback],
                           catch=(ValueError, FloatingPointError, RuntimeError))
        completed = study.get_trials(states=(TrialState.COMPLETE,))
        maximum = max(t.value for t in completed)
        near = [t for t in completed if t.value >= maximum - exp["tie_threshold_macro_f1"]]
        winner = min(near, key=lambda t: (-t.user_attrs["metrics"]["risk_recall_mean"], t.number))
        item = joblib.load(artifacts / f"{winner.number}.joblib")
        persist(folder, item)
        pred, probs = predict(item, dev, args.device)
        score = save_scores(folder, "dev", dev, pred, probs)
        best = {"model": name, "feature": feature, "condition": condition, "seed": exp["seed"],
                "params": winner.params, "trial_number": winner.number,
                "best_epoch": item["best_epoch"], "n_complete": len(completed),
                "n_attempted": len(study.trials), "metrics": score, "identity": current,
                "smoke": args.smoke}
        write_json(folder / "best_params.json", best)
        write_json(folder / "run_metadata.json", {"fit_rows": len(train), "dev_rows": len(dev),
                   "resampled_counts": item["resampled_counts"], "architecture": item["architecture"],
                   "environment": environment(), "device_requested":args.device})
        files = ("best_params.json", "dev_predictions.csv", "dev_metrics.json", "pipeline.joblib")
        write_json(folder / "selection_lock.json", {"identity": current,
                   "files": {name: sha(folder / name) for name in files},
                   "trial_budget": exp["trial_budget_complete"]})


def final_cell(name, feature, condition, args, exp):
    source = args.output / "dev" / name / feature / condition
    current = identity(args.train_dev, feature)
    current['smoke'] = args.smoke
    current['device_requested'] = args.device
    best = verify_lock(source, current)
    if best["n_complete"] != exp["trial_budget_complete"]:
        raise ValueError("Incomplete Dev HPO lock")
    if best.get('smoke') != args.smoke:
        raise ValueError('Cannot mix smoke and official HPO')
    folder = args.output / "test" / name / feature / condition / str(exp["seed"])
    with cell_logging(folder):
        final_identity = {"dev_lock": sha(source / "selection_lock.json"),
                          "manifest": sha(args.retrain_test / "metadata/data_manifest.csv"),
                          "identity": current}
        if (folder / "completion.json").exists():
            saved = read_json(folder / "completion.json")
            if saved["identity"] != final_identity or any(
                sha(folder / file) != digest for file, digest in saved["files"].items()
            ):
                raise ValueError(f"Final completion mismatch: {folder}")
            print(f"Already completed: {name}/{feature}/{condition}", flush=True)
            return
        train, spec, _ = load_data(args.retrain_test, feature, "train")
        dev, _, _ = load_data(args.retrain_test, feature, "dev")
        for split, frame in (("train", train), ("dev", dev)):
            original, _, _ = load_data(args.train_dev, feature, split)
            inherited = [column for column in frame if not column.startswith("vle_cluster_distance_")
                         and column != "module_active_rate_last_7d_percentile"]
            pd.testing.assert_frame_equal(frame[inherited], original[inherited])
        if read_json(args.train_dev / "config/feature_sets.json") != read_json(
            args.retrain_test / "config/feature_sets.json"
        ):
            raise ValueError("HPO and final feature configuration differ")
        fit_frame = pd.concat([train, dev], ignore_index=True)
        if args.smoke:
            fit_frame = pd.concat([small(train),small(dev)],ignore_index=True)
        print(f"RETRAIN {name}/{feature}/{condition}: fit_rows={len(fit_frame)}, params={best['params']}", flush=True)
        item = fit(name, best["params"], condition, spec, fit_frame, None, exp,
                   device=args.device, epochs=best["best_epoch"])
        persist(folder, item)
        test, _, test_hash = load_data(args.retrain_test, feature, "test")
        if args.smoke:
            test = small(test)
        pred, probs = predict(item, test, args.device)
        save_scores(folder, "test", test, pred, probs)
        write_json(folder / "best_params.json", best)
        write_json(folder / "run_metadata.json", {"model": name, "feature": feature,
                   "condition": condition, "seed": exp["seed"], "fit_rows": len(fit_frame),
                   "test_rows": len(test), "test_sha256": test_hash,
                   "best_params_sha256": sha(source / "best_params.json"),
                   "epochs": best["best_epoch"], "resampled_counts": item["resampled_counts"],
                   "architecture": item["architecture"], "environment": environment(),
                   "device_requested": args.device, "smoke": args.smoke})
        files = ("test_metrics.json", "test_predictions.csv", "pipeline.joblib")
        write_json(folder / "completion.json", {"identity": final_identity,
                   "files": {file: sha(folder / file) for file in files}})


def summaries(output):
    for stage in ("dev", "test"):
        rows = []
        root = output / stage
        if not root.exists():
            continue
        for path in root.rglob(f"{stage}_metrics.json"):
            marker = "selection_lock.json" if stage == "dev" else "completion.json"
            if not (path.parent / marker).exists():
                continue
            name, feature, condition = path.relative_to(root).parts[:3]
            rows.append({"model": name, "feature": feature, "condition": condition,
                         "seed": 42, **read_json(path)})
        if rows:
            table = pd.DataFrame(rows).sort_values(["model", "feature", "condition"])
            table.to_csv(output / f"summary_{stage}.csv", index=False)
            print(table[["model", "feature", "condition", "macro_f1", "accuracy",
                         "risk_recall_mean"]].to_string(index=False), flush=True)


def main():
    exp = read_json(ROOT / "config/training.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dev", "final", "all"), default="all")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--feature", choices=FEATURES)
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--train-dev", type=Path, default=ROOT.parent / "BAN_GIAO_DATA_TRAIN_DEV")
    parser.add_argument("--retrain-test", type=Path, default=ROOT.parent / "BAN_GIAO_DATA_RETRAIN_TEST")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument('--smoke',action='store_true',help='72 rows/split, 2 HPO trials, max 2 epochs; isolated results')
    args = parser.parse_args()
    args.output = args.output or ROOT/('results_smoke' if args.smoke else 'results')
    args.train_dev, args.retrain_test, args.output = (
        args.train_dev.resolve(), args.retrain_test.resolve(), args.output.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    marker = args.output / "protocol.json"
    if args.smoke:
        exp={**exp,'trial_budget_complete':2,'trial_attempt_cap':4,'max_epochs':2,
             'min_epochs':1,'patience_epochs':1}
    protocol = {"runner": "BAN_GIAO_TRANSFORMER v2", "training": exp, 'smoke':args.smoke}
    if marker.exists() and read_json(marker) != protocol:
        raise ValueError("Protocol changed; choose a fresh --output")
    write_json(marker, protocol)
    cells = list(product([args.model] if args.model else MODELS,
                         [args.feature] if args.feature else FEATURES,
                         [args.condition] if args.condition else CONDITIONS))
    for stage in (("dev", "final") if args.stage == "all" else (args.stage,)):
        for name, feature, condition in cells:
            try:
                (dev_cell if stage == "dev" else final_cell)(name, feature, condition, args, exp)
            finally:
                summaries(args.output)


if __name__ == "__main__":
    main()
