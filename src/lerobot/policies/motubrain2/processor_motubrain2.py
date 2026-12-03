from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    RenameObservationsProcessorStep,
)
from lerobot.processor.factory import make_policy_processor_pipelines

from .configuration_motubrain2 import Motubrain2Config


def make_motubrain2_pre_post_processors(config: Motubrain2Config, dataset_stats=None):
    """The policy maps each action channel to and from controller units."""
    if config.device is None:
        raise ValueError("Resolve the Motubrain 2.0 device before building the processors.")
    return make_policy_processor_pipelines(
        input_steps=[
            RenameObservationsProcessorStep(rename_map={}),
            AddBatchDimensionProcessorStep(),
            DeviceProcessorStep(device=config.device),
        ],
        output_steps=[DeviceProcessorStep(device="cpu")],
    )
