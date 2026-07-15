from dataclasses import dataclass, field
from typing import Optional

from basicts.configs import BasicTSModelConfig


@dataclass
class GraphWaveNetConfig(BasicTSModelConfig):
    """
    Config class for Graph WaveNet.
    """

    input_len: int = field(default=None, metadata={"help": "Input sequence length."})
    output_len: int = field(default=None, metadata={"help": "Output sequence length."})
    num_nodes: int = field(default=None, metadata={"help": "Number of graph nodes."})
    feature_dim: int = field(default=1, metadata={"help": "Input feature channels per node."})
    output_dim: int = field(default=1, metadata={"help": "Output channels per node."})
    dropout: float = field(default=0.3, metadata={"help": "Dropout probability."})
    adj_mx_path: Optional[str] = field(default=None, metadata={"help": "Path to adjacency matrix pickle file."})
    support_type: str = field(default="dual_random_walk", metadata={"help": "Graph support type."})
    gcn_bool: bool = field(default=True, metadata={"help": "Whether to use diffusion graph convolution."})
    addaptadj: bool = field(default=True, metadata={"help": "Whether to learn an adaptive adjacency matrix."})
    aptonly: bool = field(default=False, metadata={"help": "Whether to use only adaptive adjacency."})
    gcn_order: int = field(default=2, metadata={"help": "Diffusion order for graph convolution."})
    node_dim: int = field(default=10, metadata={"help": "Node embedding dimension for adaptive adjacency."})
    blocks: int = field(default=4, metadata={"help": "Number of temporal convolution blocks."})
    layers: int = field(default=2, metadata={"help": "Number of layers in each block."})
    kernel_size: int = field(default=2, metadata={"help": "Temporal convolution kernel size."})
    residual_channels: int = field(default=32, metadata={"help": "Residual channel size."})
    dilation_channels: int = field(default=32, metadata={"help": "Dilation channel size."})
    skip_channels: int = field(default=256, metadata={"help": "Skip connection channel size."})
    end_channels: int = field(default=512, metadata={"help": "Output head hidden channel size."})
