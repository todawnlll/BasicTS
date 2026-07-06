from dataclasses import dataclass, field

from basicts.configs import BasicTSModelConfig


@dataclass
class HAConfig(BasicTSModelConfig):

    """
    Config class for HA model.
    """

    input_len: int = field(default=None, metadata={"help": "Input sequence length."})
    output_len: int = field(default=None, metadata={"help": "Output sequence length."})
    num_features: int = field(default=1, metadata={"help": "Number of features."})
