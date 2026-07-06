import torch
from torch import nn

from ..config.ha_config import HAConfig

class HA(nn.Module):
    """
    HA model.
    """

    def __init__(self, config: HAConfig):
        super().__init__()
        self.input_len = config.input_len
        self.output_len = config.output_len
        self.num_features = config.num_features

        self.dummy_param = nn.Parameter(torch.zeros(1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        
        mean_value = inputs.mean(dim=1, keepdim=True)
        prediction = mean_value.repeat(1, self.output_len, 1)
        prediction = prediction + self.dummy_param * 0.0

        return prediction
