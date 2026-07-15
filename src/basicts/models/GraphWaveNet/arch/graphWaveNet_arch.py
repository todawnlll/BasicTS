import os
import pickle
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from basicts.utils.adjacent_matrix_norm import calculate_transition_matrix

from ..config.graphWaveNet_config import GraphWaveNetConfig


class NConv(nn.Module):
    """Neighborhood convolution over the graph dimension."""

    def forward(self, x: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bcnt,nm->bcmt", x, support).contiguous()


class GraphConv(nn.Module):
    """Diffusion graph convolution used by Graph WaveNet."""

    def __init__(self, input_size: int, output_size: int, dropout: float, support_len: int, order: int):
        super().__init__()
        if order < 1:
            raise ValueError("gcn_order must be positive.")
        self.nconv = NConv()
        self.order = order
        self.dropout = dropout
        self.project = nn.Conv2d((order * support_len + 1) * input_size, output_size, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor, supports: List[torch.Tensor]) -> torch.Tensor:
        out = [x]
        for support in supports:
            x1 = self.nconv(x, support)
            out.append(x1)
            for _ in range(2, self.order + 1):
                x1 = self.nconv(x1, support)
                out.append(x1)
        x = torch.cat(out, dim=1)
        x = self.project(x)
        return F.dropout(x, self.dropout, training=self.training)


class GraphWaveNet(nn.Module):
    """
    Graph WaveNet for Deep Spatial-Temporal Graph Modeling.

    Paper: Graph WaveNet for Deep Spatial-Temporal Graph Modeling
    Link: https://arxiv.org/abs/1906.00121
    """

    def __init__(self, config: GraphWaveNetConfig):
        super().__init__()
        self.input_len = config.input_len
        self.output_len = config.output_len
        self.num_nodes = config.num_nodes
        self.feature_dim = config.feature_dim
        self.output_dim = config.output_dim
        self.dropout = config.dropout
        self.gcn_bool = config.gcn_bool
        self.addaptadj = config.addaptadj

        supports = self._build_supports(config)
        for i, support in enumerate(supports):
            self.register_buffer(f"support_{i}", support)
        support_len = len(supports)

        if self.addaptadj:
            if config.node_dim <= 0:
                raise ValueError("node_dim must be positive when addaptadj=True.")
            self.nodevec1 = nn.Parameter(torch.randn(self.num_nodes, config.node_dim), requires_grad=True)
            self.nodevec2 = nn.Parameter(torch.randn(config.node_dim, self.num_nodes), requires_grad=True)
            support_len += 1
        else:
            self.nodevec1 = None
            self.nodevec2 = None

        self.receptive_field = self._calculate_receptive_field(
            config.blocks,
            config.layers,
            config.kernel_size,
        )

        self.start_conv = nn.Conv2d(
            in_channels=self.feature_dim,
            out_channels=config.residual_channels,
            kernel_size=(1, 1),
        )

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()

        for block in range(config.blocks):
            for layer in range(config.layers):
                dilation = 2 ** layer
                self.filter_convs.append(
                    nn.Conv2d(
                        config.residual_channels,
                        config.dilation_channels,
                        kernel_size=(1, config.kernel_size),
                        dilation=(1, dilation),
                    )
                )
                self.gate_convs.append(
                    nn.Conv2d(
                        config.residual_channels,
                        config.dilation_channels,
                        kernel_size=(1, config.kernel_size),
                        dilation=(1, dilation),
                    )
                )
                self.skip_convs.append(
                    nn.Conv2d(
                        config.dilation_channels,
                        config.skip_channels,
                        kernel_size=(1, 1),
                    )
                )
                self.bn.append(nn.BatchNorm2d(config.residual_channels))
                if self.gcn_bool:
                    self.gconv.append(
                        GraphConv(
                            config.dilation_channels,
                            config.residual_channels,
                            config.dropout,
                            support_len,
                            config.gcn_order,
                        )
                    )
                else:
                    self.residual_convs.append(
                        nn.Conv2d(
                            config.dilation_channels,
                            config.residual_channels,
                            kernel_size=(1, 1),
                        )
                    )

        self.end_conv_1 = nn.Conv2d(
            in_channels=config.skip_channels,
            out_channels=config.end_channels,
            kernel_size=(1, 1),
            bias=True,
        )
        self.end_conv_2 = nn.Conv2d(
            in_channels=config.end_channels,
            out_channels=self.output_len * self.output_dim,
            kernel_size=(1, 1),
            bias=True,
        )

    @staticmethod
    def _calculate_receptive_field(blocks: int, layers: int, kernel_size: int) -> int:
        receptive_field = 1
        for _ in range(blocks):
            additional_scope = kernel_size - 1
            for _ in range(layers):
                receptive_field += additional_scope
                additional_scope *= 2
        return receptive_field

    def _build_supports(self, config: GraphWaveNetConfig) -> List[torch.Tensor]:
        if config.aptonly:
            return []
        adj_mx = self._load_adj(config.adj_mx_path, config.num_nodes)
        if config.support_type == "identity":
            supports = [np.eye(config.num_nodes, dtype=np.float32)]
        elif config.support_type == "random_walk":
            supports = [np.asarray(calculate_transition_matrix(adj_mx), dtype=np.float32)]
        elif config.support_type == "dual_random_walk":
            supports = [
                np.asarray(calculate_transition_matrix(adj_mx), dtype=np.float32),
                np.asarray(calculate_transition_matrix(adj_mx.T), dtype=np.float32),
            ]
        else:
            raise ValueError(f"Unsupported support_type: {config.support_type}")
        return [torch.tensor(support, dtype=torch.float32) for support in supports]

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

    @property
    def supports(self) -> List[torch.Tensor]:
        names = sorted(
            name for name, _ in self.named_buffers() if name.startswith("support_")
        )
        return [getattr(self, name) for name in names]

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

    def _current_supports(self) -> List[torch.Tensor]:
        supports = self.supports
        if self.addaptadj:
            adaptive_adj = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
            supports = supports + [adaptive_adj]
        return supports

    def forward(self, inputs: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        inputs, squeeze_output = self._prepare_inputs(inputs)
        x = inputs.permute(0, 3, 2, 1).contiguous()
        if x.size(-1) < self.receptive_field:
            x = F.pad(x, (self.receptive_field - x.size(-1), 0, 0, 0))

        x = self.start_conv(x)
        skip = None
        supports = self._current_supports()

        for i in range(len(self.filter_convs)):
            residual = x
            filter_output = torch.tanh(self.filter_convs[i](residual))
            gate_output = torch.sigmoid(self.gate_convs[i](residual))
            x = F.dropout(filter_output * gate_output, self.dropout, training=self.training)

            skip_part = self.skip_convs[i](x)
            skip = skip_part if skip is None else skip[..., -skip_part.size(-1):] + skip_part

            if self.gcn_bool:
                x = self.gconv[i](x, supports)
            else:
                x = self.residual_convs[i](x)
            x = x + residual[..., -x.size(-1):]
            x = self.bn[i](x)

        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)
        x = x[..., -1]
        prediction = x.reshape(x.size(0), self.output_len, self.output_dim, self.num_nodes)
        prediction = prediction.permute(0, 1, 3, 2).contiguous()
        if squeeze_output and self.output_dim == 1:
            prediction = prediction.squeeze(-1)
        return prediction
