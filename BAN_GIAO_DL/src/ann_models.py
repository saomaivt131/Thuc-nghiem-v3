"""Paper-aligned layer stack on DS317: LSTM(200, recurrent dropout .2,
return_sequences=True) -> Dropout(.5) -> Dense(100, ReLU) -> Dense(4).
The final timestep is selected because DS317 has one day-28 label per enrollment.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class RecurrentDropoutLSTM(nn.Module):
    """Single-layer LSTM with four gate-specific recurrent masks held across time."""

    def __init__(self, input_width: int, hidden_width: int = 200, recurrent_dropout: float = 0.2):
        super().__init__()
        self.hidden_width = hidden_width
        self.recurrent_dropout = recurrent_dropout
        self.kernel = nn.Parameter(torch.empty(4 * hidden_width, input_width))
        self.recurrent_kernel = nn.Parameter(torch.empty(4 * hidden_width, hidden_width))
        self.bias = nn.Parameter(torch.zeros(4 * hidden_width))
        nn.init.xavier_uniform_(self.kernel)
        nn.init.orthogonal_(self.recurrent_kernel)
        with torch.no_grad():
            self.bias[hidden_width:2 * hidden_width].fill_(1.0)

    def forward(self, sequence):
        if sequence.ndim != 3 or sequence.shape[1] != 4:
            raise ValueError("Expected four ordered weekly timesteps")
        batch = sequence.shape[0]
        hidden = sequence.new_zeros(batch, self.hidden_width)
        cell = sequence.new_zeros(batch, self.hidden_width)
        if self.training and self.recurrent_dropout:
            keep = 1.0 - self.recurrent_dropout
            masks = (torch.rand(4, batch, self.hidden_width, device=sequence.device) < keep).to(sequence.dtype) / keep
        else:
            masks = sequence.new_ones(4, batch, self.hidden_width)
        rec_parts = self.recurrent_kernel.chunk(4, dim=0)
        states = []
        for step in range(sequence.shape[1]):
            from_input = F.linear(sequence[:, step, :], self.kernel, self.bias)
            from_hidden = torch.cat([F.linear(hidden * masks[gate], rec_parts[gate])
                                     for gate in range(4)], dim=1)
            i, f, g, o = (from_input + from_hidden).chunk(4, dim=1)
            cell = torch.sigmoid(f) * cell + torch.sigmoid(i) * torch.tanh(g)
            hidden = torch.sigmoid(o) * torch.tanh(cell)
            states.append(hidden)
        return torch.stack(states, dim=1)


class ModelAdapter(nn.Module):
    def __init__(self, numeric_width: int, cardinalities: list[int], params: dict):
        super().__init__()
        if int(params["lstm_hidden"]) != 200 or float(params["dropout"]) != 0.5:
            raise ValueError("Paper-aligned LSTM width/dropout must remain fixed")
        self.cardinalities = list(cardinalities)
        self.lstm = RecurrentDropoutLSTM(1 + numeric_width + sum(cardinalities), 200, 0.2)
        self.dropout = nn.Dropout(0.5)
        self.dense = nn.Linear(200, 100)
        self.output = nn.Linear(100, 4)

    def forward(self, sequence, numeric, categorical):
        if sequence.ndim != 3 or sequence.shape[1:] != (4, 1):
            raise ValueError("Expected sequence [batch,4,1]")
        parts = [numeric]
        parts.extend(F.one_hot(categorical[:, i], size).float()
                     for i, size in enumerate(self.cardinalities))
        static = torch.cat(parts, dim=1)
        repeated_static = static.unsqueeze(1).expand(-1, 4, -1)
        four_week_input = torch.cat((sequence, repeated_static), dim=2)
        full_sequence = self.lstm(four_week_input)
        logits_at_each_step = self.output(F.relu(self.dense(self.dropout(full_sequence))))
        return logits_at_each_step[:, -1, :]

    @staticmethod
    def probabilities(logits):
        return torch.softmax(logits, dim=1)

    @staticmethod
    def loss(logits, target, weights):
        return F.cross_entropy(logits, target, weight=weights)


def class_weights(target, condition, device):
    if condition == "S0":
        return None
    if condition != "S1":
        raise ValueError(condition)
    counts = torch.bincount(target, minlength=4).float()
    if (counts == 0).any():
        raise ValueError("Missing class in fit set")
    return (len(target) / (4 * counts)).to(device)
