from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    RenameObservationsProcessorStep,
)
from lerobot.processor.factory import load_pretrained_policy_processors, make_policy_processor_pipelines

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


def make_motubrain2_pre_post_processors_from_pretrained(
    config, pretrained_path, *, dataset_stats=None, dataset_meta=None, **kwargs
):
    """The shared CLI supplies normalization overrides even for identity processors."""
    for key, step in (
        ("preprocessor_overrides", "normalizer_processor"),
        ("postprocessor_overrides", "unnormalizer_processor"),
    ):
        overrides = dict(kwargs.get(key) or {})
        overrides.pop(step, None)
        kwargs[key] = overrides
    return load_pretrained_policy_processors(pretrained_path, **kwargs)
