# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

import datetime as dt
import json
import threading
from types import SimpleNamespace

import draccus
import pytest
from huggingface_hub.errors import RepositoryNotFoundError
from huggingface_hub.utils import httpx

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.configs.train import TrainPipelineConfig
from lerobot.jobs.hf import (
    _build_resume_job,
    _pod_forwarded_args,
    _poll_until_done,
    build_remote_config_file,
    build_repo_id,
    follow_job,
    resolve_job_tags,
    submit_to_hf,
)

pytestmark = pytest.mark.dataset


def test_follow_job_detach_returns_without_watching(monkeypatch):
    """`detach` must short-circuit before any polling or log streaming starts."""

    def _boom(*a, **kw):
        raise AssertionError("detach must not touch the job")

    monkeypatch.setattr("lerobot.jobs.hf.inspect_job", _boom)
    monkeypatch.setattr("lerobot.jobs.hf.fetch_job_logs", _boom)
    # False = "stopped watching without a verdict", so callers stay quiet rather than
    # claiming success for a job that is still running.
    assert follow_job("job-1", detach=True) is False


def test_resolve_job_tags_always_includes_lerobot_and_dedups():
    assert resolve_job_tags(None) == ["lerobot"]
    assert resolve_job_tags([]) == ["lerobot"]
    assert resolve_job_tags(["lelab"]) == ["lerobot", "lelab"]
    # lerobot isn't duplicated if passed explicitly; order is stable.
    assert resolve_job_tags(["lelab", "lerobot", "lelab"]) == ["lerobot", "lelab"]


def _fake_inspect(stage_value, *, as_enum=True):
    # huggingface_hub returns `stage` as an enum (with `.value`) in some versions and a plain str in others.
    stage = SimpleNamespace(value=stage_value) if as_enum else stage_value
    return lambda job_id: SimpleNamespace(status=SimpleNamespace(stage=stage))


@pytest.mark.parametrize("as_enum", [True, False], ids=["enum_stage", "str_stage"])
def test_poll_until_done_returns_terminal_stage(monkeypatch, as_enum):
    monkeypatch.setattr("lerobot.jobs.hf.inspect_job", _fake_inspect("COMPLETED", as_enum=as_enum))
    done = threading.Event()
    assert _poll_until_done("j", done, poll_interval=0.01) == "COMPLETED"
    assert done.is_set()


def test_poll_until_done_exits_when_done_already_set(monkeypatch):
    # Non-terminal forever; with done pre-set the loop must not block and returns None.
    monkeypatch.setattr("lerobot.jobs.hf.inspect_job", _fake_inspect("RUNNING"))
    done = threading.Event()
    done.set()
    assert _poll_until_done("j", done, poll_interval=0.01) is None


def test_poll_until_done_gives_up_after_repeated_network_failures(monkeypatch):
    monkeypatch.setattr(
        "lerobot.jobs.hf.inspect_job", lambda job_id: (_ for _ in ()).throw(httpx.ConnectError("boom"))
    )
    done = threading.Event()
    result = _poll_until_done("j", done, poll_interval=0.001, max_failures=3)
    assert result is None
    assert done.is_set()


def test_poll_until_done_propagates_programming_errors(monkeypatch):
    """A bug (e.g. TypeError) must surface, not be silently retried as a transient failure."""
    monkeypatch.setattr("lerobot.jobs.hf.inspect_job", lambda job_id: (_ for _ in ()).throw(TypeError("bug")))
    done = threading.Event()
    with pytest.raises(TypeError):
        _poll_until_done("j", done, poll_interval=0.001, max_failures=3)


def test_build_repo_id_sanitizes_and_timestamps():
    now = dt.datetime(2026, 6, 19, 10, 22, 3)
    assert build_repo_id("alice", "act", now) == "alice/act_2026-06-19_10-22-03"
    # Runs of illegal characters collapse to a single dash; edges are trimmed.
    assert build_repo_id("alice", "my cool/run!!", now) == "alice/my-cool-run_2026-06-19_10-22-03"
    # A name with nothing usable falls back to "train".
    assert build_repo_id("alice", "///", now) == "alice/train_2026-06-19_10-22-03"


def test_pod_forwarded_args_drops_host_only_flags():
    """User overrides are replayed on the pod, minus flags that only make sense on the submitter.

    `--dataset.root` is a host-local path the pod can't read, so it must be dropped in both the
    `--name=value` and `--name value` forms; unrelated overrides are forwarded untouched.
    """
    argv = [
        "--config_path=u/d",
        "--dataset.root=/local/data",
        "--dataset.root",
        "/other/local/data",
        "--policy.repo_id=u/keep",
        "--steps=10",
        "--job.target=a10g-small",
    ]
    forwarded = _pod_forwarded_args(
        argv,
        drop_names=("--config_path", "--policy.repo_id", "--policy.push_to_hub", "--dataset.root"),
        drop_prefixes=("--job.",),
    )
    assert forwarded == ["--steps=10"]


def test_build_resume_job_requires_config_path(monkeypatch):
    """Resuming without --config_path fails with a clear ValueError, not a TypeError from Path(None)."""
    monkeypatch.setattr("lerobot.configs.parser.parse_arg", lambda *a, **k: None)
    cfg = SimpleNamespace(checkpoint_path=None, job_name="j")
    with pytest.raises(ValueError, match="config_path"):
        _build_resume_job(cfg, "alice")


def test_build_resume_job_local_checkpoint_requires_resolved_checkpoint_path(monkeypatch, tmp_path):
    """A local --config_path whose checkpoint validate() never resolved (--policy.path given) is rejected.

    `--policy.path` takes priority over `--resume` in TrainPipelineConfig, leaving `checkpoint_path`
    None; the helper must name that clash instead of crashing, and must not upload anything.
    """
    local_cfg = tmp_path / "train_config.json"
    local_cfg.write_text("{}")
    monkeypatch.setattr("lerobot.configs.parser.parse_arg", lambda *a, **k: str(local_cfg))
    monkeypatch.setattr("sys.argv", ["lerobot-train", "--resume=true", f"--config_path={local_cfg}"])

    def _boom(*a, **kw):
        raise AssertionError("must not upload a checkpoint that was never resolved")

    monkeypatch.setattr("lerobot.jobs.hf.push_checkpoint_to_hub", _boom)
    cfg = SimpleNamespace(checkpoint_path=None, job_name="j")
    with pytest.raises(ValueError, match="policy.path"):
        _build_resume_job(cfg, "alice")


def test_build_resume_job_forwards_resolved_trackio_space(monkeypatch):
    """The pod resumes into the Space submit_to_hf resolved, once, whatever the CLI or checkpoint said."""
    monkeypatch.setattr("lerobot.configs.parser.parse_arg", lambda *a, **k: "alice/ckpt")
    monkeypatch.setattr(
        "sys.argv",
        [
            "lerobot-train",
            "--resume=true",
            "--config_path=alice/ckpt",
            "--trackio.space_id=a/b",
            "--trackio.private=false",
        ],
    )
    cfg = SimpleNamespace(
        trackio=SimpleNamespace(enable=True, space_id="alice/lerobot-trackio", private=True)
    )
    _, command = _build_resume_job(cfg, "alice")
    assert [arg for arg in command if arg.startswith("--trackio.space_id")] == [
        "--trackio.space_id=alice/lerobot-trackio"
    ]
    assert [arg for arg in command if arg.startswith("--trackio.private")] == ["--trackio.private=true"]


def test_submit_resume_dispatches_to_build_resume_job(monkeypatch):
    """`--resume` takes the resume branch: no fresh repo or config staging, the checkpoint's repo is used."""
    monkeypatch.setattr("lerobot.jobs.hf.get_token", lambda: "tok")

    class FakeHfApi:
        def __init__(self, token=None):
            pass

        def whoami(self, token=None):
            return {"name": "alice"}

    monkeypatch.setattr("lerobot.jobs.hf.HfApi", FakeHfApi)
    monkeypatch.setattr("lerobot.jobs.hf.ensure_dataset_available", lambda *a, **kw: None)

    def _boom(*a, **kw):
        raise AssertionError("a resume must not stage a fresh config")

    monkeypatch.setattr("lerobot.jobs.hf._stage_config_on_hub", _boom)
    resume_command = ["lerobot-train", "--config_path=alice/ckpt", "--job.target=local"]
    resume_calls = []

    def fake_build_resume_job(cfg, username):
        resume_calls.append((cfg, username))
        return "alice/ckpt", resume_command

    monkeypatch.setattr("lerobot.jobs.hf._build_resume_job", fake_build_resume_job)
    run_job_calls = []

    def fake_run_job(**kwargs):
        run_job_calls.append(kwargs)
        return SimpleNamespace(id="job-1", url=None)

    monkeypatch.setattr("lerobot.jobs.hf.run_job", fake_run_job)

    cfg = draccus.parse(
        TrainPipelineConfig,
        args=[
            "--dataset.repo_id",
            "u/d",
            "--policy.type",
            "act",
            "--resume",
            "true",
            "--job.target",
            "a10g-small",
            "--job.detach",
            "true",
        ],
    )
    # validate() would look for --config_path on the real sys.argv; resolving the checkpoint is
    # _build_resume_job's job here, so skip it (as test_submit_rejects_reward_model_training does).
    monkeypatch.setattr(cfg, "validate", lambda: None)

    cfg.trackio.enable = False
    submit_to_hf(cfg)

    assert resume_calls == [(cfg, "alice")]
    assert run_job_calls[0]["command"] == resume_command
    # The fresh-run branch must not have run: no auto-assigned model repo on the policy.
    assert cfg.policy.repo_id is None


def _minimal_cfg():
    return draccus.parse(
        TrainPipelineConfig,
        args=["--dataset.repo_id", "u/d", "--policy.type", "act", "--job.target", "a10g-small"],
    )


def test_validate_skips_repo_id_check_for_remote():
    """Remote runs auto-assign repo_id in submit_to_hf, so validate() must not demand it up front."""
    cfg = _minimal_cfg()  # remote target, push_to_hub default True, no explicit repo_id
    assert cfg.policy.repo_id is None
    cfg.validate()  # must not raise


def test_validate_requires_repo_id_for_local_push():
    """Local runs that push to the Hub still need an explicit repo_id."""
    cfg = draccus.parse(
        TrainPipelineConfig,
        args=["--dataset.repo_id", "u/d", "--policy.type", "act"],
    )
    with pytest.raises(ValueError, match="repo_id"):
        cfg.validate()


@pytest.mark.parametrize("consent", [False, True])
@pytest.mark.parametrize("policy_type", ["act", "pi0_fast"])
def test_build_remote_config_applies_overrides(tmp_path, consent, policy_type):
    from lerobot.policies.factory import make_policy_config

    cfg = _minimal_cfg()
    cfg.policy = make_policy_config(policy_type, device="cpu")
    cfg.policy.trust_remote_code = consent
    dest = tmp_path / "train_config.json"
    out = build_remote_config_file(cfg, "u/run", dest)
    assert out == dest
    data = json.loads(dest.read_text())
    # `job` is client-only orchestration and must be stripped for the pod.
    assert "job" not in data
    assert "trust_remote_code" not in data["policy"]
    args = ["--policy.trust_remote_code=true"] if consent else []
    restored = TrainPipelineConfig.from_pretrained(tmp_path, cli_args=args)
    assert restored.policy.trust_remote_code is consent
    assert cfg.policy.trust_remote_code is consent
    # save_checkpoint_to_hub defaults off → omitted so older images accept the config.
    assert "save_checkpoint_to_hub" not in data
    assert data["policy"]["push_to_hub"] is True
    assert data["policy"]["repo_id"] == "u/run"
    assert data["policy"]["device"] is None  # pod auto-detects its GPU
    assert data["dataset"]["root"] is None  # pod resolves the dataset by repo_id
    # the caller's cfg must be left untouched (function works on a deep copy)
    assert cfg.job.target == "a10g-small"
    assert cfg.save_checkpoint_to_hub is False


def test_build_remote_config_includes_checkpoint_flag_when_enabled(tmp_path):
    cfg = draccus.parse(
        TrainPipelineConfig,
        args=[
            "--dataset.repo_id",
            "u/d",
            "--policy.type",
            "act",
            "--job.target",
            "a10g-small",
            "--save_checkpoint_to_hub",
            "true",
        ],
    )
    dest = tmp_path / "train_config.json"
    build_remote_config_file(cfg, "u/run", dest)
    data = json.loads(dest.read_text())
    # explicitly enabled → kept in the config (requires a matching trainer image).
    assert data["save_checkpoint_to_hub"] is True
    assert "job" not in data


def test_build_remote_config_merges_tags_into_policy(tmp_path):
    cfg = _minimal_cfg()
    dest = tmp_path / "train_config.json"
    build_remote_config_file(cfg, "u/run", dest, tags=["lerobot", "lelab"])
    data = json.loads(dest.read_text())
    # tags propagate to the model the pod pushes.
    assert data["policy"]["tags"] == ["lerobot", "lelab"]


def test_build_remote_config_merges_tags_without_duplicating(tmp_path):
    cfg = _minimal_cfg()
    cfg.policy.tags = ["existing", "lerobot"]
    dest = tmp_path / "train_config.json"
    build_remote_config_file(cfg, "u/run", dest, tags=["lerobot", "lelab"])
    data = json.loads(dest.read_text())
    # pre-existing policy tags are kept; only genuinely-new tags are appended (no dup "lerobot").
    assert data["policy"]["tags"] == ["existing", "lerobot", "lelab"]


def test_submit_requires_login(monkeypatch):
    monkeypatch.setattr("lerobot.jobs.hf.get_token", lambda: None)
    cfg = draccus.parse(
        TrainPipelineConfig,
        args=["--dataset.repo_id", "u/d", "--policy.type", "act", "--job.target", "a10g-small"],
    )
    with pytest.raises(RuntimeError, match="hf auth login"):
        submit_to_hf(cfg)


@pytest.mark.parametrize("consent", [False, True])
def test_submit_passes_validation_and_submits(monkeypatch, consent):
    """A type-based policy with no explicit repo_id is auto-assigned one and submitted."""
    from unittest.mock import MagicMock

    # Patch get_token
    monkeypatch.setattr("lerobot.jobs.hf.get_token", lambda: "tok")

    # Patch HfApi so whoami returns alice
    class FakeHfApi:
        def __init__(self, token=None):
            pass

        def whoami(self, token=None):
            return {"name": "alice"}

    monkeypatch.setattr("lerobot.jobs.hf.HfApi", FakeHfApi)

    # ensure_dataset_available returns None; patch it out so no Hub access happens
    # (hf.py imports it at module level, so patch it on lerobot.jobs.hf).
    ensure_available = MagicMock()
    monkeypatch.setattr("lerobot.jobs.hf.ensure_dataset_available", ensure_available)

    # Patch _stage_config_on_hub to skip network
    monkeypatch.setattr(
        "lerobot.jobs.hf._stage_config_on_hub",
        lambda cfg, repo_id, token, tags=None: repo_id,
    )

    # Patch run_job to return a fake job
    fake_job = MagicMock()
    fake_job.id = "job-123"
    run_job_calls = []

    def fake_run_job(**kwargs):
        run_job_calls.append(kwargs)
        return fake_job

    monkeypatch.setattr("lerobot.jobs.hf.run_job", fake_run_job)

    cfg = draccus.parse(
        TrainPipelineConfig,
        args=[
            "--dataset.repo_id",
            "u/d",
            "--dataset.root",
            "/local/repo",
            "--dataset.subfolder",
            "datasets/dataset-a",
            "--policy.type",
            "act",
            "--job.target",
            "a10g-small",
            "--job.detach",
            "true",
        ],
    )

    cfg.policy.trust_remote_code = consent
    # Must NOT raise (pre-fix this raised ValueError about missing repo_id)
    cfg.trackio.enable = False
    submit_to_hf(cfg)

    assert ensure_available.call_args.kwargs["root"] == "/local/repo"
    assert ensure_available.call_args.kwargs["subfolder"] == "datasets/dataset-a"

    assert len(run_job_calls) == 1, "run_job should have been called exactly once"
    assert cfg.policy.repo_id is not None
    assert cfg.policy.repo_id.startswith("alice/")
    call = run_job_calls[0]
    # The pod runs `lerobot-train --config_path=<staged repo>` on the requested flavor/image.
    assert call["command"][0] == "lerobot-train"
    assert call["command"][1].startswith("--config_path=")
    assert ("--policy.trust_remote_code=true" in call["command"]) is consent
    assert call["flavor"] == "a10g-small"
    assert call["image"] == "cr.hf.co/lerobot/lerobot-images:latest-gpu"
    # The Hub token is forwarded so the pod can pull the (possibly private) dataset.
    assert call["secrets"]["HF_TOKEN"] == "tok"
    # Every job carries the lerobot tag as a queryable label.
    assert call["labels"].get("lerobot") == "true"


def test_submit_rejects_reward_model_training(monkeypatch):
    """Remote training only supports policies; reward-model runs fail fast with a clear error."""
    monkeypatch.setattr("lerobot.jobs.hf.get_token", lambda: "tok")

    class FakeHfApi:
        def __init__(self, token=None):
            pass

        def whoami(self, token=None):
            return {"name": "alice"}

    monkeypatch.setattr("lerobot.jobs.hf.HfApi", FakeHfApi)

    cfg = _minimal_cfg()
    cfg.reward_model = SimpleNamespace(type="reward")  # marks this as reward-model training
    monkeypatch.setattr(cfg, "validate", lambda: None)  # skip pretrained-path resolution

    with pytest.raises(ValueError, match="reward model"):
        submit_to_hf(cfg)


def test_submit_rejects_a_policy_runtime(monkeypatch):
    """A runtime is a package installed here; the job's image does not have it."""
    monkeypatch.setattr("lerobot.jobs.hf.get_token", lambda: "tok")
    monkeypatch.setattr(
        "lerobot.jobs.hf.HfApi",
        lambda token=None: SimpleNamespace(whoami=lambda token=None: {"name": "alice"}),
    )
    monkeypatch.setattr("lerobot.jobs.hf.run_job", lambda **_: pytest.fail("submitted"))

    cfg = _minimal_cfg()
    cfg.policy.runtime = "myruntime"
    monkeypatch.setattr(cfg, "validate", lambda: None)

    with pytest.raises(ValueError, match="not supported for remote jobs"):
        submit_to_hf(cfg)


@pytest.mark.timeout(15)
def test_submit_returns_when_job_completes(monkeypatch):
    """Non-detach path must RETURN (not hang) once the job reaches a terminal stage."""
    from types import SimpleNamespace

    monkeypatch.setattr("lerobot.jobs.hf.get_token", lambda: "tok")

    class FakeHfApi:
        def __init__(self, token=None):
            pass

        def whoami(self, token=None):
            return {"name": "alice"}

    monkeypatch.setattr("lerobot.jobs.hf.HfApi", FakeHfApi)
    monkeypatch.setattr("lerobot.jobs.hf.ensure_dataset_available", lambda *a, **kw: None)
    monkeypatch.setattr(
        "lerobot.jobs.hf._stage_config_on_hub", lambda cfg, repo_id, token, tags=None: repo_id
    )
    monkeypatch.setattr("lerobot.jobs.hf.run_job", lambda **kw: SimpleNamespace(id="job-1", url="http://x"))
    # Job is already COMPLETED on the first poll.
    monkeypatch.setattr(
        "lerobot.jobs.hf.inspect_job",
        lambda job_id: SimpleNamespace(
            status=SimpleNamespace(stage=SimpleNamespace(value="COMPLETED"), message=None)
        ),
    )
    # Log stream ends immediately.
    monkeypatch.setattr("lerobot.jobs.hf.fetch_job_logs", lambda job_id, follow=True: iter(()))

    cfg = draccus.parse(
        TrainPipelineConfig,
        args=["--dataset.repo_id", "u/d", "--policy.type", "act", "--job.target", "a10g-small"],
    )
    # Runs in the pytest main thread (signal handler install requires it); the
    # @timeout marker fails the test instead of hanging if it regresses.
    cfg.trackio.enable = False
    submit_to_hf(cfg)


@pytest.mark.timeout(15)
def test_submit_returns_on_model_pushed_marker(monkeypatch):
    """Finish when the model-pushed log appears, even if the job stage never flips."""
    from types import SimpleNamespace

    monkeypatch.setattr("lerobot.jobs.hf.get_token", lambda: "tok")

    class FakeHfApi:
        def __init__(self, token=None):
            pass

        def whoami(self, token=None):
            return {"name": "alice"}

    monkeypatch.setattr("lerobot.jobs.hf.HfApi", FakeHfApi)
    monkeypatch.setattr("lerobot.jobs.hf.ensure_dataset_available", lambda *a, **kw: None)
    monkeypatch.setattr(
        "lerobot.jobs.hf._stage_config_on_hub", lambda cfg, repo_id, token, tags=None: repo_id
    )
    monkeypatch.setattr("lerobot.jobs.hf.run_job", lambda **kw: SimpleNamespace(id="job-1", url="http://x"))
    # Job stays RUNNING forever — only the log marker can end the command.
    monkeypatch.setattr(
        "lerobot.jobs.hf.inspect_job",
        lambda job_id: SimpleNamespace(
            status=SimpleNamespace(stage=SimpleNamespace(value="RUNNING"), message=None)
        ),
    )
    pushed_line = "INFO Model pushed to https://huggingface.co/alice/myrun"
    monkeypatch.setattr("lerobot.jobs.hf.fetch_job_logs", lambda job_id, follow=True: iter([pushed_line]))

    cfg = draccus.parse(
        TrainPipelineConfig,
        args=[
            "--dataset.repo_id",
            "u/d",
            "--policy.type",
            "act",
            "--policy.repo_id",
            "alice/myrun",
            "--job.target",
            "a10g-small",
        ],
    )
    # Must return via the model-pushed marker despite the perpetual RUNNING stage.
    cfg.trackio.enable = False
    submit_to_hf(cfg)


@pytest.mark.parametrize(
    ("space_args", "env_space", "expected_space", "expected_private"),
    [
        (["--trackio.space_id", "u/s"], "env/s", "u/s", None),
        ([], "env/s", "env/s", None),
        ([], None, "alice/lerobot-trackio", True),
        (["--trackio.private=false"], None, "alice/lerobot-trackio", False),
    ],
)
def test_submit_stages_trackio_space_and_forwards_only_hf_token(
    monkeypatch, tmp_path, space_args, env_space, expected_space, expected_private
):
    """The staged config carries a Space (explicit, else TRACKIO_SPACE_ID, else the user's default one,
    since the pod's local database is lost) and the pod gets only HF_TOKEN."""

    monkeypatch.setattr("lerobot.jobs.hf.get_token", lambda: "tok")
    if env_space is None:
        monkeypatch.delenv("TRACKIO_SPACE_ID", raising=False)
    else:
        monkeypatch.setenv("TRACKIO_SPACE_ID", env_space)

    class FakeHfApi:
        def __init__(self, token=None):
            pass

        def whoami(self, token=None):
            return {"name": "alice"}

        def space_info(self, repo_id):
            raise RepositoryNotFoundError(
                "Space does not exist",
                response=httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co")),
            )

    monkeypatch.setattr("lerobot.jobs.hf.HfApi", FakeHfApi)
    monkeypatch.setattr("lerobot.jobs.hf.ensure_dataset_available", lambda *a, **kw: None)
    staged = {}

    def fake_stage(cfg, repo_id, token, tags=None):
        # Build the real pod config (no upload) so the test sees what the pod would parse.
        path = build_remote_config_file(cfg, repo_id, tmp_path / "train_config.json", tags=tags)
        staged.update(json.loads(path.read_text()))
        return repo_id

    monkeypatch.setattr("lerobot.jobs.hf._stage_config_on_hub", fake_stage)
    run_job_calls = []

    def fake_run_job(**kwargs):
        run_job_calls.append(kwargs)
        return SimpleNamespace(id="job-1", url=None)

    monkeypatch.setattr("lerobot.jobs.hf.run_job", fake_run_job)

    cfg = draccus.parse(
        TrainPipelineConfig,
        args=[
            "--dataset.repo_id",
            "u/d",
            "--policy.type",
            "act",
            "--job.target",
            "a10g-small",
            "--job.detach",
            "true",
            *space_args,
        ],
    )
    submit_to_hf(cfg)

    assert len(run_job_calls) == 1
    # The Hub token alone authenticates both the dataset pull and the trackio Space sync.
    assert run_job_calls[0]["secrets"] == {"HF_TOKEN": "tok"}
    assert staged["trackio"]["enable"] is True
    assert staged["trackio"]["space_id"] == expected_space
    assert staged["trackio"]["private"] is expected_private


@pytest.mark.parametrize(
    ("space", "match"),
    [
        (SimpleNamespace(private=False, sdk="gradio"), "is public"),
        (SimpleNamespace(private=True, sdk="static"), "is frozen"),
    ],
)
def test_submit_rejects_unusable_default_trackio_space(monkeypatch, space, match):
    """A job can't fall back to its local database, so an unusable default Space fails the submission. The
    config is left untouched, so a retry checks the Space again."""
    monkeypatch.delenv("TRACKIO_SPACE_ID", raising=False)
    monkeypatch.setattr("lerobot.jobs.hf.get_token", lambda: "tok")
    api = SimpleNamespace(whoami=lambda **kwargs: {"name": "alice"}, space_info=lambda repo_id: space)
    monkeypatch.setattr("lerobot.jobs.hf.HfApi", lambda **kwargs: api)
    cfg = _minimal_cfg()

    for _ in range(2):
        with pytest.raises(ValueError, match=f"default Trackio Space .* {match}"):
            submit_to_hf(cfg)
        assert (cfg.trackio.space_id, cfg.trackio.private) == (None, None)


def test_submit_rejects_local_only_trackio(monkeypatch):
    monkeypatch.setattr("lerobot.jobs.hf.get_token", lambda: "tok")
    api = SimpleNamespace(whoami=lambda **kwargs: {"name": "alice"})
    monkeypatch.setattr("lerobot.jobs.hf.HfApi", lambda **kwargs: api)
    cfg = _minimal_cfg()
    cfg.trackio.push_to_hub = False

    with pytest.raises(ValueError, match="push_to_hub=false"):
        submit_to_hf(cfg)


@pytest.mark.timeout(15)
def test_submit_raises_when_job_ends_in_error(monkeypatch):
    """A terminal non-COMPLETED stage with no model-pushed marker must raise with the status."""
    from types import SimpleNamespace

    monkeypatch.setattr("lerobot.jobs.hf.get_token", lambda: "tok")

    class FakeHfApi:
        def __init__(self, token=None):
            pass

        def whoami(self, token=None):
            return {"name": "alice"}

    monkeypatch.setattr("lerobot.jobs.hf.HfApi", FakeHfApi)
    monkeypatch.setattr("lerobot.jobs.hf.ensure_dataset_available", lambda *a, **kw: None)
    monkeypatch.setattr(
        "lerobot.jobs.hf._stage_config_on_hub", lambda cfg, repo_id, token, tags=None: repo_id
    )
    monkeypatch.setattr("lerobot.jobs.hf.run_job", lambda **kw: SimpleNamespace(id="job-1", url="http://x"))
    # Job fails: a terminal ERROR stage carrying the platform's status message.
    monkeypatch.setattr(
        "lerobot.jobs.hf.inspect_job",
        lambda job_id: SimpleNamespace(
            status=SimpleNamespace(stage=SimpleNamespace(value="ERROR"), message="Job timeout")
        ),
    )
    # Logs end without the model-pushed marker.
    monkeypatch.setattr("lerobot.jobs.hf.fetch_job_logs", lambda job_id, follow=True: iter(()))

    cfg = draccus.parse(
        TrainPipelineConfig,
        args=["--dataset.repo_id", "u/d", "--policy.type", "act", "--job.target", "a10g-small"],
    )
    cfg.trackio.enable = False
    with pytest.raises(RuntimeError, match=r"stage=ERROR \(Job timeout\)"):
        submit_to_hf(cfg)
