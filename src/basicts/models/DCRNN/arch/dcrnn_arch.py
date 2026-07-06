import math
import os
import pickle
from typing import List

import numpy as np
import torch
from torch import nn

from basicts.utils.adjacent_matrix_norm import calculate_transition_matrix

from ..config.dcrnn_config import DCRNNConfig


class DiffusionGraphConv(nn.Module):
    """Diffusion graph convolution used inside DCGRU gates."""

    def __init__(self, input_size: int, output_size: int, max_diffusion_step: int, num_supports: int):
        super().__init__()
        self.max_diffusion_step = max_diffusion_step
        self.num_matrices = 1 + num_supports * max_diffusion_step
        self.project = nn.Linear(input_size * self.num_matrices, output_size)

    @staticmethod
    def _diffuse(x: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nm,bmc->bnc", support, x)

    def forward(self, x: torch.Tensor, supports: List[torch.Tensor]) -> torch.Tensor:
        out = [x]
        for support in supports:
            x1 = self._diffuse(x, support)
            out.append(x1)
            x_prev, x_curr = x, x1
            for _ in range(2, self.max_diffusion_step + 1):
                x_next = 2 * self._diffuse(x_curr, support) - x_prev
                out.append(x_next)
                x_prev, x_curr = x_curr, x_next
        return self.project(torch.cat(out, dim=-1))


class DCGRUCell(nn.Module):
    """GRU cell whose dense projections are replaced by diffusion graph convolutions."""

    def __init__(self, input_size: int, hidden_size: int, max_diffusion_step: int, num_supports: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.gate = DiffusionGraphConv(input_size + hidden_size, 2 * hidden_size, max_diffusion_step, num_supports)
        self.update = DiffusionGraphConv(input_size + hidden_size, hidden_size, max_diffusion_step, num_supports)

    def forward(self, x: torch.Tensor, state: torch.Tensor, supports: List[torch.Tensor]) -> torch.Tensor:
        gate_input = torch.cat([x, state], dim=-1)
        reset_gate, update_gate = torch.sigmoid(self.gate(gate_input, supports)).chunk(2, dim=-1)
        candidate_input = torch.cat([x, reset_gate * state], dim=-1)
        candidate = torch.tanh(self.update(candidate_input, supports))
        return update_gate * state + (1.0 - update_gate) * candidate


class DCRNN(nn.Module):
    """
    Diffusion Convolutional Recurrent Neural Network.

    Paper: Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting
    Link: https://arxiv.org/abs/1707.01926
    """

    def __init__(self, config: DCRNNConfig):
        super().__init__()
        self.input_len = config.input_len
        self.output_len = config.output_len
        self.num_nodes = config.num_nodes
        self.feature_dim = config.feature_dim
        self.output_dim = config.output_dim
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_layers
        self.cl_decay_steps = config.cl_decay_steps
        self.use_curriculum_learning = config.use_curriculum_learning

        supports = self._build_supports(config)
        for i, support in enumerate(supports):
            self.register_buffer(f"support_{i}", support)
        self.num_supports = len(supports)

        self.encoder_cells = nn.ModuleList()
        self.decoder_cells = nn.ModuleList()
        for layer_idx in range(self.num_layers):
            encoder_input_dim = self.feature_dim if layer_idx == 0 else self.hidden_size
            decoder_input_dim = self.output_dim if layer_idx == 0 else self.hidden_size
            self.encoder_cells.append(
                DCGRUCell(encoder_input_dim, self.hidden_size, config.max_diffusion_step, self.num_supports)
            )
            self.decoder_cells.append(
                DCGRUCell(decoder_input_dim, self.hidden_size, config.max_diffusion_step, self.num_supports)
            )
        self.projection = nn.Linear(self.hidden_size, self.output_dim)

    def _build_supports(self, config: DCRNNConfig) -> List[torch.Tensor]:
        adj_mx = self._load_adj(config.adj_mx_path, config.num_nodes)
        if config.filter_type == "identity":
            supports = [np.eye(config.num_nodes, dtype=np.float32)]
        elif config.filter_type == "random_walk":
            supports = [np.asarray(calculate_transition_matrix(adj_mx), dtype=np.float32)]
        elif config.filter_type == "dual_random_walk":
            supports = [
                np.asarray(calculate_transition_matrix(adj_mx), dtype=np.float32),
                np.asarray(calculate_transition_matrix(adj_mx.T), dtype=np.float32),
            ]
        else:
            raise ValueError(f"Unsupported filter_type: {config.filter_type}")
        return [torch.tensor(support, dtype=torch.float32) for support in supports]

    @staticmethod
    def _load_adj(adj_mx_path: str, num_nodes: int) -> np.ndarray:
        if adj_mx_path is None:
            return np.eye(num_nodes, dtype=np.float32)
        if not os.path.exists(adj_mx_path):
            raise FileNotFoundError(f"Adjacency matrix file not found: {adj_mx_path}")
        with open(adj_mx_path, "rb") as f:
            adj_obj = pickle.load(f)
        if isinstance(adj_obj, tuple):
            adj_mx = adj_obj[-1]
        else:
            adj_mx = adj_obj
        if hasattr(adj_mx, "todense"):
            adj_mx = adj_mx.todense()
        adj_mx = np.asarray(adj_mx, dtype=np.float32)
        if adj_mx.shape != (num_nodes, num_nodes):
            raise ValueError(f"Adjacency shape {adj_mx.shape} does not match num_nodes={num_nodes}.")
        return adj_mx

    @property
    def supports(self) -> List[torch.Tensor]:
        return [getattr(self, f"support_{i}") for i in range(self.num_supports)]

    def _compute_sampling_threshold(self, batches_seen: int) -> float:
        return self.cl_decay_steps / (self.cl_decay_steps + math.exp(batches_seen / self.cl_decay_steps))

    def _prepare_inputs(self, inputs: torch.Tensor) -> tuple:
        squeeze_output = inputs.dim() == 3
        if squeeze_output:
            inputs = inputs.unsqueeze(-1)
        if inputs.size(-1) != self.feature_dim:
            raise ValueError(f"Expected feature_dim={self.feature_dim}, got {inputs.size(-1)}.")
        return inputs, squeeze_output

    def _prepare_targets(self, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() == 3:
            targets = targets.unsqueeze(-1)
        return targets[..., :self.output_dim]

    def _encoder(self, inputs: torch.Tensor) -> List[torch.Tensor]:
        batch_size = inputs.size(0)
        states = [
            inputs.new_zeros(batch_size, self.num_nodes, self.hidden_size)
            for _ in range(self.num_layers)
        ]
        for t in range(self.input_len):
            current = inputs[:, t]
            for layer_idx, cell in enumerate(self.encoder_cells):
                states[layer_idx] = cell(current, states[layer_idx], self.supports)
                current = states[layer_idx]
        return states

    def _decoder(self, states: List[torch.Tensor], targets: torch.Tensor = None, step: int = 0, train: bool = False) -> torch.Tensor:
        batch_size = states[0].size(0)
        decoder_input = states[0].new_zeros(batch_size, self.num_nodes, self.output_dim)
        outputs = []
        for t in range(self.output_len):
            current = decoder_input
            for layer_idx, cell in enumerate(self.decoder_cells):
                states[layer_idx] = cell(current, states[layer_idx], self.supports)
                current = states[layer_idx]
            decoder_output = self.projection(current)
            outputs.append(decoder_output)
            decoder_input = decoder_output
            if train and self.use_curriculum_learning and targets is not None:
                threshold = self._compute_sampling_threshold(step)
                if torch.rand((), device=decoder_output.device) < threshold:
                    decoder_input = targets[:, t]
        return torch.stack(outputs, dim=1)

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor = None,
        step: int = 0,
        train: bool = False,
    ) -> torch.Tensor:
        inputs, squeeze_output = self._prepare_inputs(inputs)
        targets = self._prepare_targets(targets) if targets is not None else None
        states = self._encoder(inputs)
        prediction = self._decoder(states, targets=targets, step=step, train=train)
        if squeeze_output and self.output_dim == 1:
            prediction = prediction.squeeze(-1)
        return prediction
