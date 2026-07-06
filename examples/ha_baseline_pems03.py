from basicts import BasicTSLauncher
from basicts.configs import BasicTSForecastingConfig
from basicts.models.HA import HA, HAConfig


def main():
    """
    Run HA model as a naive baseline for PEMS03 dataset.
    """
    # Configure the HA model
    model_config = HAConfig(input_len=12, output_len=12, num_features=1)

    # Configure the task
    cfg = BasicTSForecastingConfig(
        model=HA,
        model_config=model_config,
        dataset_name="PEMS04",
        gpus="0",
        input_len=12,
        output_len=12,
        num_epochs=10,
    )

    # Launch training
    BasicTSLauncher.launch_training(cfg)


if __name__ == "__main__":
    main()