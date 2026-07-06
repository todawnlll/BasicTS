# pylint: disable=wrong-import-position

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
os.chdir(PROJECT_ROOT)

from basicts.configs import BasicTSForecastingConfig
from basicts.launcher import BasicTSLauncher
from basicts.models.DCRNN import DCRNN, DCRNNConfig


def test_dcrnn_smoke_test():
    input_len = 12
    output_len = 12
    dcrnn_config = DCRNNConfig(
        input_len=input_len,
        output_len=output_len,
        num_nodes=358,
        feature_dim=1,
        hidden_size=16,
        num_layers=1,
        adj_mx_path="datasets/PEMS03/adj_mx.pkl",
    )

    BasicTSLauncher.launch_training(
        BasicTSForecastingConfig(
            model=DCRNN,
            dataset_name="PEMS03",
            input_len=input_len,
            output_len=output_len,
            dataset_params={
                "dataset_name": "PEMS03",
                "data_file_path": "datasets/PEMS03",
                "input_len": input_len,
                "output_len": output_len,
                "use_timestamps": False,
            },
            model_config=dcrnn_config,
            gpus=None,
            num_epochs=None,
            num_steps=1,
            batch_size=8,
            metrics=["MAE"],
            null_val=0.0,
            norm_each_channel=True,
            rescale=True,
            lr=0.001,
            val_interval=1000,
            test_interval=1000,
            eval_after_train=False,
        )
    )


if __name__ == "__main__":
    test_dcrnn_smoke_test()
