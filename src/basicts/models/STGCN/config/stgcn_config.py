from dataclasses import dataclass, field
from typing import Optional

from basicts.configs import BasicTSModelConfig


@dataclass
class STGCNConfig(BasicTSModelConfig):
    """
    Config class for STGCN.
    """

    input_len: int = field(default=None, metadata={"help": "Input sequence length."})
    output_len: int = field(default=None, metadata={"help": "Output sequence length."})
    num_nodes: int = field(default=None, metadata={"help": "Number of graph nodes."})
    feature_dim: int = field(default=1, metadata={"help": "Input feature channels per node."})
    output_dim: int = field(default=1, metadata={"help": "Output channels per node."})
    hidden_size: int = field(default=64, metadata={"help": "Hidden size of STGCN blocks."})
    num_layers: int = field(default=2, metadata={"help": "Number of STGCN blocks."})
    cheb_order: int = field(default=3, metadata={"help": "Chebyshev polynomial order K."})
    temporal_kernel_size: int = field(default=3, metadata={"help": "Temporal convolution kernel size."})
    dropout: float = field(default=0.0, metadata={"help": "Dropout probability."})
    adj_mx_path: Optional[str] = field(default=None, metadata={"help": "Path to adjacency matrix pickle file."})
