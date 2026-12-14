"""Train and replay the pinned Transformer architectures for formal experiments."""
from __future__ import annotations

import random

import numpy as np
import torch
from torch.nn import functional as F

from common import LABELS, metrics, resample_frame
from legacy_data import TabularPreprocessor
from models import build_model, make_optimizer


def device_name(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    return requested


def encode(frame):
    from pandas import Categorical
    result = Categorical(frame.pa2_label, categories=LABELS).codes.astype(np.int64)
    if (result < 0).any():
        raise ValueError("Unknown target label")
    return result


def probabilities(model, nums, cats, batch_size, device):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(nums), batch_size):
            x_num = torch.from_numpy(nums[start:start + batch_size]).to(device)
            x_cat = torch.from_numpy(cats[start:start + batch_size]).to(device)
            logits = model(x_num, x_cat)
            if logits.ndim != 2 or logits.shape[1] != 4 or not torch.isfinite(logits).all():
                raise ValueError("Invalid four-class logits")
            chunks.append(logits.softmax(1).cpu().numpy())
    return np.concatenate(chunks)


def fit(name, params, condition, spec, frame, dev, stop, *, device="auto", epochs=None):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    device = device_name(device)
    fill = None
    counts = {str(k): int(v) for k, v in frame.pa2_label.value_counts().items()}
    if condition == "S2":
        frame, fill, counts = resample_frame(frame, spec)
    prep = TabularPreprocessor(spec).fit(frame)
    train_num, train_cat, _ = prep.transform(frame)
    target = encode(frame)
    model, architecture = build_model(name, prep.numeric_width, prep.cardinalities, params=params)
    model = model.to(device)
    optimizer = make_optimizer(name, model, params)
    weights = None
    if condition == "S1":
        frequencies = np.bincount(target, minlength=4)
        if np.any(frequencies == 0):
            raise ValueError("S1 needs every class in the fit data")
        weights = torch.tensor(len(target)/(4 * frequencies), dtype=torch.float32, device=device)
    dev_num = dev_cat = None
    if dev is not None:
        dev_view = fill.transform(dev) if fill is not None else dev
        dev_num, dev_cat, _ = prep.transform(dev_view)
    batch_size = int(params["batch_size"])
    maximum = int(stop["max_epochs"] if epochs is None else epochs)
    if maximum < 1:
        raise ValueError("Training epochs must be positive")
    best = None
    history = []
    for epoch in range(1, maximum + 1):
        model.train()
        indices = np.random.permutation(len(target))
        loss_total = 0.0
        for start in range(0, len(indices), batch_size):
            idx = indices[start:start + batch_size]
            x_num = torch.from_numpy(train_num[idx]).to(device)
            x_cat = torch.from_numpy(train_cat[idx]).to(device)
            y = torch.from_numpy(target[idx]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_num, x_cat)
            if logits.ndim != 2 or logits.shape[1] != 4:
                raise ValueError("Invalid four-class logits")
            loss = F.cross_entropy(logits, y, weight=weights)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError("Non-finite training gradient")
            optimizer.step()
            loss_total += float(loss.detach().cpu()) * len(idx)
        row = {"epoch": epoch, "train_loss": loss_total / len(target)}
        if dev is not None:
            probs = probabilities(model, dev_num, dev_cat, batch_size, device)
            pred = np.asarray(LABELS)[probs.argmax(1)]
            score = metrics(dev.pa2_label, pred)
            row.update(score)
            improved = best is None or score["macro_f1"] > best["score"]["macro_f1"] + 1e-12 or (
                abs(score["macro_f1"] - best["score"]["macro_f1"]) <= 1e-12 and
                score["risk_recall_mean"] > best["score"]["risk_recall_mean"] + 1e-12)
            if improved:
                best = {"epoch": epoch, "score": score,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        history.append(row)
        print(f"{name} epoch={epoch}/{maximum} loss={row['train_loss']:.6f}" +
              (f" dev_macro_f1={row['macro_f1']:.6f}" if dev is not None else ""), flush=True)
        if dev is not None and epoch >= stop["min_epochs"] and epoch - best["epoch"] >= stop["patience_epochs"]:
            break
    if dev is None:
        best = {"epoch": maximum,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    return {"name": name, "params": params, "prep": prep, "fill": fill,
            "state": best["state"], "best_epoch": best["epoch"],
            "history": history, "resampled_counts": counts, "architecture": architecture}


def predict(item, frame, device="auto"):
    device = device_name(device)
    model, _ = build_model(item["name"], item["prep"].numeric_width,
                           item["prep"].cardinalities, params=item["params"])
    model.load_state_dict(item["state"])
    model = model.to(device)
    view = item["fill"].transform(frame) if item["fill"] is not None else frame
    nums, cats, _ = item["prep"].transform(view)
    probs = probabilities(model, nums, cats, int(item["params"]["batch_size"]), device)
    return np.asarray(LABELS)[probs.argmax(1)], probs
