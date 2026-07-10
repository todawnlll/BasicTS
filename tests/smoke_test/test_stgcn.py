# pylint: disable=wrong-import-position

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
os.chdir(PROJECT_ROOT)

import torch

from basicts.models.STGCN import STGCN, STGCNConfig


def test_stgcn_forward_backward():
    input_len = 12
    output_len = 3
    num_nodes = 8
    feature_dim = 2
    output_dim = 1
    batch_size = 4

    model = STGCN(
        STGCNConfig(
            input_len=input_len,
            output_len=output_len,
            num_nodes=num_nodes,
            feature_dim=feature_dim,
            output_dim=output_dim,
            hidden_size=16,
            num_layers=2,
            cheb_order=3,
            dropout=0.1,
        )
    )
    inputs = torch.randn(batch_size, input_len, num_nodes, feature_dim)
    targets = torch.randn(batch_size, output_len, num_nodes, output_dim)

    prediction = model(inputs)
    assert prediction.shape == (batch_size, output_len, num_nodes, output_dim)

    loss = torch.nn.functional.l1_loss(prediction, targets)
    loss.backward()

    assert model.output_projection.weight.grad is not None


if __name__ == "__main__":
    test_stgcn_forward_backward()
