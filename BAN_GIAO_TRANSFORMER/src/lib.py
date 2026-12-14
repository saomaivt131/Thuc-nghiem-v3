"""Minimal activation adapter for the author's unchanged T2GFormer source.

These functions match upstream/lib/deep.py. Importing the full upstream `lib`
also imports its old benchmark data stack, which is not needed for DS317.
"""

import torch
import torch.nn.functional as F


def reglu(x):
    a, b = x.chunk(2, dim=-1)
    return a * F.relu(b)


def geglu(x):
    a, b = x.chunk(2, dim=-1)
    return a * F.gelu(b)


def tanglu(x):
    a, b = x.chunk(2, dim=-1)
    return a * torch.tanh(b)


def get_activation_fn(name):
    return {"reglu": reglu, "geglu": geglu, "tanglu": tanglu, "sigmoid": torch.sigmoid}.get(
        name, getattr(F, name, None)
    )


def get_nonglu_activation_fn(name):
    return F.relu if name == "reglu" else F.gelu if name == "geglu" else get_activation_fn(name)
