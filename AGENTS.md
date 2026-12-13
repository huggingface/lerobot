This file provides guidance to AI agents when working with code in this repository.

> **User-facing help → [`AGENT_GUIDE.md`](./AGENT_GUIDE.md)** (SO-101 setup, recording, picking a policy, training duration, eval — with copy-pasteable commands).

## DualArmLab 团队 Git 协作规范

### Commit 和 PR 标题

- 创建或建议 Commit 消息、PR 标题时，统一使用 `类型(模块): 中文修改说明`。类型和模块用小写英文，括号和冒号用半角字符，冒号后留一个空格。用中文写清实际改动，保留技术名称，避免只写“更新代码”或“测试一下”。
- 类型选用 `feat`（新功能）、`fix`（修复）、`docs`（文档）、`refactor`（重构）、`test`（测试）、`perf`（性能优化）、`style`（格式）、`chore`（工程维护）。
- 模块按改动范围选择，优先使用 `so101`、`control`、`teleop`、`camera`、`vision`、`calibration`、`dataset`、`training`、`inference`、`config`。跨模块改动可用 `dualarmlab`，文档、依赖和脚本可用 `readme`、`deps`、`scripts`。
- 每次提交尽量只解决一个问题。PR 标题概括全部改动，包含多次提交时不要直接照抄最后一次提交的标题。

示例

- `feat(dualarmlab): 新增 SO-101 主从臂校准、遥操作、力矩控制及本地运动日志`
- `fix(camera): 修复双摄像头读取失败的问题`
- `docs(readme): 更新开发环境搭建教程`

### 分支、推送与审核

- 默认由成员执行 Git 操作。提供简明中文指导，每条命令上方用 `#` 说明用途。只要求标题、说明或教程时，仅提供文字。成员明确委托操作时，按授权范围执行。
- 在成员自己的开发分支工作。先核对当前分支、工作区及 `origin`，不要将示例分支名当作所有人的默认值。开发前和 PR 合并后，用 `git fetch origin` 获取更新并检查差异。工作区干净且可快进时，在个人分支执行 `git merge --ff-only origin/main`。遇到分叉先分析，避免强推或覆盖本地改动。
- 只暂存本次相关文件，检查 `git diff --cached --stat` 和 `git diff --cached --check`。避免误提交个人校准文件、运动日志、数据集、模型权重或密钥。首次推送个人分支用 `git push -u origin HEAD`，日常用 `git push origin HEAD`。用 `git status -sb` 和 `git branch -vv` 核对结果。
- 团队 PR 从个人分支合并到 `cwlia/DualArmLab` 的 `main`，避免误投 `huggingface/lerobot`。依照 [PR 模板](.github/PULL_REQUEST_TEMPLATE.md) 说明改动、实际测试结果和未验证项。其他成员提交的 PR 请 `@cwlia` 审核，作者不能自批。按意见修改后推送到原来源分支，更新同一个 PR。
- 遵循仓库的审核规则和必需检查。确认无冲突且满足合并条件后，由有权限的成员合并。长期个人分支优先使用 `Create a merge commit`，合并后保留个人分支。

## Project Overview

LeRobot is a PyTorch-based library for real-world robotics, providing datasets, pretrained policies, and tools for training, evaluation, data collection, and robot control. It integrates with Hugging Face Hub for model/dataset sharing.

## Tech Stack

Python 3.12+ · PyTorch · Hugging Face (datasets, Hub, accelerate) · draccus (config/CLI) · Gymnasium (envs) · uv (package management)

## Development Setup

```bash
uv sync --locked                            # Base dependencies
uv sync --locked --extra test --extra dev   # Test + dev tools
uv sync --locked --extra all                # Everything
git lfs install && git lfs pull             # Test artifacts
```

## Key Commands

```bash
uv run pytest tests -svv --maxfail=10                 # All tests
DEVICE=cuda make test-end-to-end                      # All E2E tests
pre-commit run --all-files                           # Lint + format (ruff, typos, bandit, etc.)
```

## Architecture (`src/lerobot/`)

- **`scripts/`** — CLI entry points (`lerobot-train`, `lerobot-eval`, `lerobot-record`, etc.), mapped in `pyproject.toml [project.scripts]`.
- **`configs/`** — Dataclass configs parsed by draccus. `train.py` has `TrainPipelineConfig` (top-level). `policies.py` has `PreTrainedConfig` base. Polymorphism via `draccus.ChoiceRegistry` with `@register_subclass("name")` decorators.
- **`policies/`** — Each policy in its own subdir. All inherit `PreTrainedPolicy` (`nn.Module` + `HubMixin`) from `pretrained.py`. Factory with lazy imports in `factory.py`.
- **`processor/`** — Data transformation pipeline. `ProcessorStep` base with registry. `DataProcessorPipeline` / `PolicyProcessorPipeline` chain steps.
- **`datasets/`** — `LeRobotDataset` (episode-aware sampling + video decoding) and `LeRobotDatasetMetadata`.
- **`envs/`** — `EnvConfig` options in `configs.py`; `make_env()` / `make_task_env()` in `factory.py` build the envs. A config's `sim_settings()` maps its options to its `lerobot.sim.integrations.<type>` module's `env_fns()` kwargs.
- **`robots/`, `motors/`, `cameras/`, `teleoperators/`** — Hardware abstraction layers.
- **`types.py`** and **`configs/types.py`** — Core type aliases and feature type definitions.

## Repository Structure (outside `src/`)

- **`tests/`** — Pytest suite organized by module. Fixtures in `tests/fixtures/`, mocks in `tests/mocks/`. Hardware tests use skip decorators from `tests/utils.py`. E2E tests via `Makefile` write to `tests/outputs/`.
- **`.github/workflows/`** — CI: `quality.yml` (pre-commit), `fast_tests.yml` (one tier per extra, selected by pytest mark, every PR), `full_tests.yml` (all extras + E2E, GPU job runs `-m gpu`, post-approval), `latest_deps_tests.yml` (daily lockfile upgrade), `security.yml` (TruffleHog), `release.yml` (PyPI publish on tags).
- **`docs/source/`** — HF documentation (`.mdx` files). Per-policy READMEs, hardware guides, tutorials. Built separately via `docs-requirements.txt` and CI workflows.
- **`examples/`** — End-user tutorials and scripts organized by use case (dataset creation, training, hardware setup).
- **`docker/`** — Dockerfiles for user (`Dockerfile.user`) and CI (`Dockerfile.internal`).
- **`benchmarks/`** — Performance benchmarking scripts.
- **Root files**: `pyproject.toml` (single source of truth for deps, build, tool config), `Makefile` (E2E test targets), `uv.lock`, `CONTRIBUTING.md` & `README.md` (general information).

## Notes

- **Mypy**: one ruleset (`[tool.mypy]` in `pyproject.toml`) checks the paths in its `files` setting, except `lerobot.rl`, the vendored `molmoact2_hf_model` and the generated `*_pb2` modules. Run it with `pre-commit run mypy --all-files`. Add type annotations when modifying code.
- **Imports**: prefer top-level imports; relative (`from .sibling import X`) across sibling files within a module, absolute (`from lerobot.module import X`) across modules.
- **Optional dependencies**: many policies, envs, and robots are behind extras (e.g., `lerobot[aloha]`, see `pyproject.toml`). Guard optional imports with `TYPE_CHECKING or _foo_available` at module top + a `require_package(...)` check at use time. Reuse the `_foo_available` flags in `utils/import_utils.py`; don't call `is_package_available`.
- **Video decoding**: datasets can store observations as video files. `LeRobotDataset` handles frame extraction, but tests need ffmpeg installed.
- **Prioritize use of `uv run`** to execute Python commands (not raw `python` or `pip`).
- **Test marks**: Fast Tests runs one tier per extra (`-m base|dataset|hardware|viz`) and the GPU job runs `-m gpu`. A test that needs the `dataset`, `hardware` or `viz` extra must be marked (`pytestmark = pytest.mark.dataset`), otherwise it only runs in `base` and skips there. A test that uses CUDA outside `tests/policies` and without `@require_cuda` needs `@pytest.mark.gpu`. Details in CONTRIBUTING.md, "Running Tests".
