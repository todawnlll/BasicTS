# pylint: disable=wrong-import-position

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
os.chdir(PROJECT_ROOT)

import torch

from basicts.models.GraphWaveNet import GraphWaveNet, GraphWaveNetConfig


def test_graphwavenet_forward_backward():
    input_len = 12
    output_len = 3
    num_nodes = 8
    feature_dim = 2
    output_dim = 1
    batch_size = 4

    model = GraphWaveNet(
        GraphWaveNetConfig(
            input_len=input_len,
            output_len=output_len,
            num_nodes=num_nodes,
            feature_dim=feature_dim,
            output_dim=output_dim,
            residual_channels=16,
            dilation_channels=16,
            skip_channels=32,
            end_channels=64,
            blocks=2,
            layers=2,
            node_dim=4,
            dropout=0.1,
        )
    )
    inputs = torch.randn(batch_size, input_len, num_nodes, feature_dim)
    targets = torch.randn(batch_size, output_len, num_nodes, output_dim)

    prediction = model(inputs)
    assert prediction.shape == (batch_size, output_len, num_nodes, output_dim)

    loss = torch.nn.functional.l1_loss(prediction, targets)
    loss.backward()

    assert model.end_conv_2.weight.grad is not None
    assert model.nodevec1.grad is not None


if __name__ == "__main__":
    test_graphwavenet_forward_backward()
