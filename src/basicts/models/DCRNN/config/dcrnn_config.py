from dataclasses import dataclass, field
from typing import Optional

from basicts.configs import BasicTSModelConfig


@dataclass
class DCRNNConfig(BasicTSModelConfig):
    """
    Config class for DCRNN.
    """

    input_len: int = field(default=None, metadata={"help": "Input sequence length."})
    output_len: int = field(default=None, metadata={"help": "Output sequence length."})
    num_nodes: int = field(default=None, metadata={"help": "Number of graph nodes."})
    feature_dim: int = field(default=1, metadata={"help": "Input feature channels per node."})
    output_dim: int = field(default=1, metadata={"help": "Output channels per node."})
    hidden_size: int = field(default=64, metadata={"help": "Hidden size of each DCGRU cell."})
    num_layers: int = field(default=2, metadata={"help": "Number of encoder and decoder recurrent layers."})
    max_diffusion_step: int = field(default=2, metadata={"help": "Maximum diffusion step K."})
    cl_decay_steps: int = field(default=2000, metadata={"help": "Curriculum learning decay steps."})
    use_curriculum_learning: bool = field(default=True, metadata={"help": "Whether to use teacher forcing during training."})
    adj_mx_path: Optional[str] = field(default=None, metadata={"help": "Path to adjacency matrix pickle file."})
    filter_type: str = field(default="dual_random_walk", metadata={"help": "Graph filter: dual_random_walk, random_walk, or identity."})
