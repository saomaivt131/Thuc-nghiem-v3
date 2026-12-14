"""Adapters around the pinned official FT-Transformer and T2G-Former sources."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "ft"))
from rtdl_revisiting_models import FTTransformer  # noqa: E402

T2G_SOURCE = ROOT / "vendor" / "t2g" / "t2g_former.py"
spec = importlib.util.spec_from_file_location("official_t2g_former", T2G_SOURCE)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load T2G-Former source: {T2G_SOURCE}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
T2GFormer = module.T2GFormer

MODELS = ("FT-Transformer", "T2G-Former")


def build_model(name: str, numeric_width: int, cardinalities: list[int], *, smoke: bool = False,
                params: dict | None = None):
    params = params or {}
    if name == "FT-Transformer":
        architecture = FTTransformer.get_default_kwargs()
        architecture.update({key: params[key] for key in (
            "n_blocks", "d_block", "attention_dropout", "ffn_dropout", "residual_dropout")
            if key in params})
        architecture.pop("_is_default", None)
        model = FTTransformer(n_cont_features=numeric_width, cat_cardinalities=cardinalities,
                              d_out=4, **architecture)
        return model, {**architecture, "source": "rtdl_revisiting_models==0.0.2"}
    if name == "T2G-Former":
        # Author default stack; widths and dropout are HPO parameters for DS317.
        config = {"d_token": 192, "n_layers": 3, "n_heads": 8, "d_ffn_factor": 4 / 3,
                  "attention_dropout": 0.2, "ffn_dropout": 0.1}
        config.update({key: params[key] for key in config if key in params})
        model = T2GFormer(
            d_numerical=numeric_width, categories=cardinalities, token_bias=True,
            n_layers=config["n_layers"], d_token=config["d_token"], n_heads=config["n_heads"],
            d_ffn_factor=config["d_ffn_factor"], attention_dropout=config["attention_dropout"],
            ffn_dropout=config["ffn_dropout"], residual_dropout=0.0, activation="reglu",
            prenormalization=True, initialization="kaiming", kv_compression=None,
            kv_compression_sharing=None, sym_weight=True, sym_topology=False, nsi=True,
            d_out=4,
        )
        return model, config
    raise ValueError(f"Unknown Transformer: {name}")


def make_optimizer(name: str, model: torch.nn.Module, params: dict | None = None):
    params = params or {}
    learning_rate = float(params.get("learning_rate", 1e-4))
    weight_decay = float(params.get("weight_decay", 1e-5))
    if name == "FT-Transformer":
        return torch.optim.AdamW(model.make_parameter_groups(), lr=learning_rate, weight_decay=weight_decay)
    # Match the three optimizer groups in upstream/run_t2g.py.
    with_decay, column_embeddings, without_decay = [], [], []
    for parameter_name, parameter in model.named_parameters():
        if ".col_head" in parameter_name or ".col_tail" in parameter_name:
            column_embeddings.append(parameter)
        elif any(part in parameter_name for part in ("tokenizer", ".norm", ".bias")):
            without_decay.append(parameter)
        else:
            with_decay.append(parameter)
    return torch.optim.AdamW([
        {"params": with_decay},
        {"params": column_embeddings, "lr": float(params.get("column_learning_rate", 0.01)), "weight_decay": 0.0},
        {"params": without_decay, "weight_decay": 0.0},
    ], lr=learning_rate, weight_decay=weight_decay)
