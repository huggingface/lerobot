# Copyright 2027 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Convert a local OpenLambda checkpoint to a portable LeRobot policy directory.

Example:
    python -m lerobot.policies.lambda0.convert_lambda0 --help
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_STATE

from .action_specs import action_space_specs_from_config
from .configuration_lambda0 import Lambda0Config
from .modeling_lambda0 import Lambda0Policy
from .processor_lambda0 import Lambda0InputStep, make_lambda0_pre_post_processors, validate_normalization


def convert_checkpoint(
    checkpoint: Path,
    output: Path,
    normalization_path: Path,
    action_space_id: int,
    embodiment_id: int,
    camera_keys: tuple[str, ...],
    dtype: torch.dtype = torch.bfloat16,
    source_repo_id: str | None = None,
    source_revision: str | None = None,
) -> None:
    """Validate weights and export both pipelines, including all tokenizer assets.

    The caller supplies an explicit normalization file and embodiment ID because
    released SIMPLE checkpoints do not contain training metadata for inferring IDs.
    """
    if output.exists():
        raise FileExistsError(f"Output must be a new directory: {output}")
    if bool(source_repo_id) != bool(source_revision):
        raise ValueError("Record both source_repo_id and source_revision, or neither.")
    native_config = json.loads((checkpoint / "config.json").read_text())
    if native_config.get("model_type") != "lambda0":
        raise ValueError("Expected an original OpenLambda checkpoint, not a converted LeRobot config.")
    normalization = json.loads(normalization_path.read_text())
    validate_normalization(normalization, action_space_id)
    metadata_path = checkpoint / "data_bundle" / "train" / f"{normalization['dataset_name']}.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("embodiment_id") != embodiment_id:
            raise ValueError("embodiment_id differs from the checkpoint's training metadata.")
        for key in ("action_space", "coordinate_contract", "normalization_contract"):
            if key in metadata and metadata[key] != normalization[key]:
                raise ValueError(f"Normalization {key} differs from the checkpoint's training metadata.")
    spec = action_space_specs_from_config(native_config.get("action_space_specs"))[action_space_id]
    config = Lambda0Config(
        model_config=native_config,
        action_space_id=action_space_id,
        embodiment_id=embodiment_id,
        camera_keys=camera_keys,
        processor_name_or_path=str(checkpoint),
        normalization=normalization,
        input_features={
            OBS_STATE: PolicyFeature(FeatureType.STATE, (spec.proprio_dim,)),
            **{key: PolicyFeature(FeatureType.VISUAL, (3, 224, 224)) for key in camera_keys},
        },
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (spec.action_dim,))},
        device="cpu",
        dtype=dtype,
        push_to_hub=False,
    )
    policy = Lambda0Policy(config)
    weights = load_file(str(checkpoint / "model.safetensors"))
    policy.model.load_state_dict(weights, strict=True)
    del weights
    preprocessor, postprocessor = make_lambda0_pre_post_processors(config)
    # Load assets before creating output so missing tokenizer files fail early.
    input_step = preprocessor.get_step(Lambda0InputStep)
    if input_step is None:
        raise ValueError("Lambda0 input processor is missing.")
    _ = input_step.processor
    output.mkdir(parents=True)
    # Pipelines own their local assets; the config must not retain machine paths.
    policy.config.processor_name_or_path = ""
    policy.config.model_config.pop("_name_or_path", None)
    policy.save_pretrained(output)
    preprocessor.save_pretrained(output)
    postprocessor.save_pretrained(output)
    (output / "conversion.json").write_text(
        json.dumps(
            {
                "source_model_type": "lambda0",
                "source_repo_id": source_repo_id,
                "source_revision": source_revision,
                "source_code": "LambdaHumanoid/openlambda@fc4afcf83a88c78ccb9ec96a010e63a1ccdeeeeb",
                "dataset_name": normalization["dataset_name"],
                "action_space_id": action_space_id,
                "embodiment_id": embodiment_id,
            },
            indent=2,
        )
        + "\n"
    )
    if (checkpoint / "LICENSE").is_file():
        shutil.copyfile(checkpoint / "LICENSE", output / "LICENSE")
    source = (
        f"[{source_repo_id}](https://huggingface.co/{source_repo_id}/tree/{source_revision})"
        if source_repo_id
        else "Local OpenLambda checkpoint (record its Hub revision before publication)"
    )
    (output / "README.md").write_text(
        "---\nlibrary_name: lerobot\ntags:\n- robotics\n- lambda0\n---\n\n"
        "# Lambda0 converted checkpoint\n\n"
        f"Source: {source}.\n\n"
        f"Action space: `{spec.name}` (ID {action_space_id}); embodiment ID: {embodiment_id}. "
        f"State/action widths: {spec.proprio_dim}/{spec.action_dim}; prediction horizon: 50. "
        f"Normalization dataset: `{normalization['dataset_name']}`.\n\n"
        "The pre/postprocessors include the source normalization, tokenizer, and image-processing assets. "
        "Load with `Lambda0Policy.from_pretrained(path, strict=True)` and "
        "`make_pre_post_processors(policy.config, pretrained_path=path)`. "
        "See the [LeRobot Lambda0 guide](https://huggingface.co/docs/lerobot/main/en/lambda0) "
        "for observation/action conventions and conversion details.\n\n"
        "This is a format conversion, not a new training run. No closed-loop benchmark result is claimed. "
        "Before publishing, record the exact source revision, verify the source model license, "
        "and add actual numerical parity and benchmark results.\n"
    )


def main() -> None:
    """Parse explicit embodiment and normalization arguments for checkpoint conversion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--action-space-id", type=int, required=True)
    parser.add_argument("--embodiment-id", type=int, required=True)
    parser.add_argument("--camera-key", action="append", required=True, dest="camera_keys")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--source-repo-id")
    parser.add_argument("--source-revision")
    args = parser.parse_args()
    convert_checkpoint(
        args.checkpoint,
        args.output,
        args.normalization,
        args.action_space_id,
        args.embodiment_id,
        tuple(args.camera_keys),
        getattr(torch, args.dtype),
        args.source_repo_id,
        args.source_revision,
    )


if __name__ == "__main__":
    main()
