# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

"""Compare multiple policy checkpoints in the same evaluation setup."""

import argparse
import json
import subprocess
import sys
from itertools import product
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Example: lerobot-benchmark --policy org/model-a --policy org/model-b "
        "--output-dir outputs/compare -- --env.type=pusht --seed=1000",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--policy", action="append", required=True, help="Hub ID or path. Repeat for each policy."
    )
    parser.add_argument(
        "--eval-config",
        action="append",
        type=Path,
        help="Evaluation recipe. Repeat to compare several setups.",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the results.")
    parser.add_argument("eval_args", nargs=argparse.REMAINDER, help="Shared lerobot-eval options after --.")
    args = parser.parse_args(argv)
    if len(args.policy) < 2:
        parser.error("specify at least two policies with --policy")
    eval_args = args.eval_args[1:] if args.eval_args[:1] == ["--"] else args.eval_args
    controlled_options = {
        "--config_path",
        "--env.max_parallel_tasks",
        "--eval.profile",
        "--output_dir",
        "--policy.path",
        "--policy.type",
    }
    for arg in eval_args:
        option = arg.partition("=")[0]
        if option in controlled_options:
            parser.error(f"{option} is managed by the benchmark")

    eval_configs = args.eval_config or [None]
    for config in args.eval_config or []:
        if not config.is_file():
            parser.error(f"evaluation config is not a file: {config}")
    try:
        args.output_dir.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"output directory already exists: {args.output_dir}")

    results = []
    for index, (config, policy) in enumerate(product(eval_configs, args.policy), start=1):
        result_dir = args.output_dir / f"policy-{index}"
        config_args = [f"--config_path={config}"] if config is not None else []
        subprocess.run(
            [
                sys.executable,
                "-m",
                "lerobot.scripts.lerobot_eval",
                *config_args,
                *eval_args,
                f"--output_dir={result_dir}",
                f"--policy.path={policy}",
                "--env.max_parallel_tasks=1",
                "--eval.profile=true",
            ],
            check=True,
        )
        with (result_dir / "eval_info.json").open(encoding="utf-8") as result_file:
            run = json.load(result_file)
        overall = run["overall"]
        results.append(
            {
                "policy": policy,
                "eval_config": str(config) if config is not None else None,
                "eval_info": f"{result_dir.name}/eval_info.json",
                "pc_success": overall["pc_success"],
                "n_episodes": overall["n_episodes"],
                **run["profile"],
            }
        )

    report = args.output_dir / "comparison.json"
    report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    policy_width = max(len("Policy"), *(len(policy) for policy in args.policy))
    config_width = max(len("Config"), *(len(str(config)) for config in eval_configs))
    print(
        f"{'Policy':<{policy_width}}  {'Config':<{config_width}}  {'Success':>8}  {'Action ms':>9}  {'CUDA MiB':>8}"
    )
    for result in results:
        action_ms = result["mean_select_action_ms"]
        cuda_bytes = result["peak_cuda_memory_bytes"]
        action = "-" if action_ms is None else f"{action_ms:.2f}"
        memory = "-" if cuda_bytes is None else f"{cuda_bytes / 2**20:.1f}"
        config = result["eval_config"] or "-"
        print(
            f"{result['policy']:<{policy_width}}  {config:<{config_width}}  "
            f"{result['pc_success']:>7.1f}%  {action:>9}  {memory:>8}"
        )
    print(f"\nResults: {report}")


if __name__ == "__main__":
    main()
