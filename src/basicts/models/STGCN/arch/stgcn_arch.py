import os
import pickle
from typing import List

import numpy as np
import torch
from torch import nn

from ..config.stgcn_config import STGCNConfig


class TemporalGatedConv(nn.Module):
    """Temporal gated convolution used by STGCN."""

    def __init__(self, input_size: int, output_size: int, kernel_size: int, dropout: float):
        super().__init__()
        if kernel_size < 1:
            raise ValueError("temporal_kernel_size must be positive.")
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(
            input_size,
            2 * output_size,
            kernel_size=(kernel_size, 1),
            padding=(kernel_size // 2, 0),
        )
        self.align = nn.Conv2d(input_size, output_size, kernel_size=(1, 1)) \
            if input_size != output_size else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.align(x)
        x = self.conv(x)
        if x.size(2) != residual.size(2):
            x = x[:, :, :residual.size(2)]
        value, gate = x.chunk(2, dim=1)
        return self.dropout((value + residual) * torch.sigmoid(gate))


class ChebGraphConv(nn.Module):
    """Chebyshev graph convolution over the node dimension."""

    def __init__(self, input_size: int, output_size: int, cheb_order: int):
        super().__init__()
        if cheb_order < 1:
            raise ValueError("cheb_order must be positive.")
        self.cheb_order = cheb_order
        self.project = nn.Linear(input_size * cheb_order, output_size)

    def forward(self, x: torch.Tensor, supports: torch.Tensor) -> torch.Tensor:
        x = torch.einsum("knm,bctm->btnkc", supports, x)
        batch_size, time_steps, num_nodes, cheb_order, channels = x.shape
        x = x.reshape(batch_size, time_steps, num_nodes, cheb_order * channels)
        x = self.project(x)
        return x.permute(0, 3, 1, 2).contiguous()


class STConvBlock(nn.Module):
    """Spatial-temporal convolution block."""

    def __init__(self, input_size: int, hidden_size: int, cheb_order: int, kernel_size: int, dropout: float):
        super().__init__()
        self.temporal_in = TemporalGatedConv(input_size, hidden_size, kernel_size, dropout)
        self.graph_conv = ChebGraphConv(hidden_size, hidden_size, cheb_order)
        self.activation = nn.ReLU()
        self.temporal_out = TemporalGatedConv(hidden_size, hidden_size, kernel_size, dropout)
        self.norm = nn.BatchNorm2d(hidden_size)

    def forward(self, x: torch.Tensor, supports: torch.Tensor) -> torch.Tensor:
        x = self.temporal_in(x)
        x = self.activation(self.graph_conv(x, supports))
        x = self.temporal_out(x)
        return self.norm(x)


class STGCN(nn.Module):
    """
    Spatio-Temporal Graph Convolutional Network.

    Paper: Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting
    Link: https://arxiv.org/abs/1709.04875
    """

    def __init__(self, config: STGCNConfig):
        super().__init__()
        self.input_len = config.input_len
        self.output_len = config.output_len
        self.num_nodes = config.num_nodes
        self.feature_dim = config.feature_dim
        self.output_dim = config.output_dim

        supports = self._build_cheb_supports(config)
        self.register_buffer("supports", supports)

        layers = []
        for layer_idx in range(config.num_layers):
            input_size = config.feature_dim if layer_idx == 0 else config.hidden_size
            layers.append(
                STConvBlock(
                    input_size=input_size,
                    hidden_size=config.hidden_size,
                    cheb_order=config.cheb_order,
                    kernel_size=config.temporal_kernel_size,
                    dropout=config.dropout,
                )
            )
        self.blocks = nn.ModuleList(layers)
        self.output_projection = nn.Linear(config.input_len * config.hidden_size, config.output_len * config.output_dim)

    def _build_cheb_supports(self, config: STGCNConfig) -> torch.Tensor:
        adj_mx = self._load_adj(config.adj_mx_path, config.num_nodes)
        scaled_laplacian = self._scaled_laplacian(adj_mx)
        supports = self._cheb_polynomials(scaled_laplacian, config.cheb_order)
        return torch.tensor(np.stack(supports), dtype=torch.float32)

    @staticmethod
    def _load_adj(adj_mx_path: str, num_nodes: int) -> np.ndarray:
        if adj_mx_path is None:
            return np.eye(num_nodes, dtype=np.float32)
        if not os.path.exists(adj_mx_path):
            raise FileNotFoundError(f"Adjacency matrix file not found: {adj_mx_path}")
        with open(adj_mx_path, "rb") as f:
            adj_obj = pickle.load(f)
        adj_mx = adj_obj[-1] if isinstance(adj_obj, tuple) else adj_obj
        if hasattr(adj_mx, "todense"):
            adj_mx = adj_mx.todense()
        adj_mx = np.asarray(adj_mx, dtype=np.float32)
        if adj_mx.shape != (num_nodes, num_nodes):
            raise ValueError(f"Adjacency shape {adj_mx.shape} does not match num_nodes={num_nodes}.")
        return adj_mx

    @staticmethod
    def _scaled_laplacian(adj_mx: np.ndarray) -> np.ndarray:
        adj_mx = np.asarray(adj_mx, dtype=np.float32)
        degree = np.sum(adj_mx, axis=1)
        degree_inv_sqrt = np.power(degree, -0.5, where=degree > 0)
        degree_inv_sqrt[degree <= 0] = 0.0
        norm_adj = degree_inv_sqrt[:, None] * adj_mx * degree_inv_sqrt[None, :]
        laplacian = np.eye(adj_mx.shape[0], dtype=np.float32) - norm_adj
        try:
            lambda_max = float(np.linalg.eigvals(laplacian).real.max())
        except np.linalg.LinAlgError:
            lambda_max = 2.0
        if lambda_max < 1e-6:
            lambda_max = 2.0
        return (2.0 / lambda_max * laplacian - np.eye(adj_mx.shape[0], dtype=np.float32)).astype(np.float32)

    @staticmethod
    def _cheb_polynomials(matrix: np.ndarray, cheb_order: int) -> List[np.ndarray]:
        num_nodes = matrix.shape[0]
        supports = [np.eye(num_nodes, dtype=np.float32)]
        if cheb_order == 1:
            return supports
        supports.append(matrix.astype(np.float32))
        for _ in range(2, cheb_order):
            supports.append((2 * matrix @ supports[-1] - supports[-2]).astype(np.float32))
        return supports

    def _prepare_inputs(self, inputs: torch.Tensor) -> tuple:
        squeeze_output = inputs.dim() == 3
        if squeeze_output:
            inputs = inputs.unsqueeze(-1)
        if inputs.size(1) != self.input_len:
            raise ValueError(f"Expected input_len={self.input_len}, got {inputs.size(1)}.")
        if inputs.size(2) != self.num_nodes:
            raise ValueError(f"Expected num_nodes={self.num_nodes}, got {inputs.size(2)}.")
        if inputs.size(-1) != self.feature_dim:
            raise ValueError(f"Expected feature_dim={self.feature_dim}, got {inputs.size(-1)}.")
        return inputs, squeeze_output

    def forward(self, inputs: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        inputs, squeeze_output = self._prepare_inputs(inputs)
        x = inputs.permute(0, 3, 1, 2).contiguous()
        for block in self.blocks:
            x = block(x, self.supports)
        x = x.permute(0, 3, 2, 1).contiguous()
        batch_size = x.size(0)
        x = x.reshape(batch_size, self.num_nodes, self.input_len * x.size(-1))
        prediction = self.output_projection(x)
        prediction = prediction.view(batch_size, self.num_nodes, self.output_len, self.output_dim)
        prediction = prediction.permute(0, 2, 1, 3).contiguous()
        if squeeze_output and self.output_dim == 1:
            prediction = prediction.squeeze(-1)
        return prediction
