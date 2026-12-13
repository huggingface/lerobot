# 用途  用临时 Git 仓库验证 PR 预填链接，不推送或提交真实 PR。
# 环境  在装有项目测试依赖的 dualarmlab 环境中，从仓库根目录运行。
# 帮助  python -m pytest --help
# 示例  python -m pytest -q tests/scripts/test_DualArmLab_create_pr.py
"""Exercise the PR link generator without GitHub access or changes to the user's Git refs."""

import subprocess
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from scripts.DualArmLab import create_pr


def test_help_without_git(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setattr(create_pr, "git", lambda *_: pytest.fail("Unexpected Git command"))
    monkeypatch.setattr("sys.argv", ["create_pr.py", "--help"])
    with pytest.raises(SystemExit) as stopped:
        create_pr.main()
    assert stopped.value.code == 0
    help_text = capsys.readouterr().out
    assert "python3 scripts/DualArmLab/create_pr.py --open" in help_text
    assert "--title" in help_text and "--summary" in help_text and "--tests" in help_text


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "-c",
            "commit.gpgSign=false",
            "-c",
            "core.hooksPath=/dev/null",
            *args,
        ],
        cwd=root,
        text=True,
    ).strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(create_pr, "ROOT", tmp_path)
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "remote", "add", "origin", "git@github.com:example/DualArmLab.git")
    git(tmp_path, "commit", "-q", "--allow-empty", "-m", "base")
    git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    git(tmp_path, "checkout", "-q", "-b", "cww/test")
    (tmp_path / "示例.py").write_text("# example\n", encoding="utf-8")
    git(tmp_path, "add", "示例.py")
    git(tmp_path, "commit", "-qm", "feat: 支持 J4 + J6 & 预检 #1")
    git(tmp_path, "update-ref", "refs/remotes/origin/cww/test", "HEAD")
    return tmp_path


@pytest.mark.parametrize(
    "remote",
    [
        "git@github.com:example/DualArmLab.git",
        "https://username:placeholder@github.com/example/DualArmLab.git",
        "ssh://git@github.com:22/example/DualArmLab",
    ],
)
def test_parse_remote(remote: str) -> None:
    assert create_pr.github_repo(remote) == "example/DualArmLab"


def test_reject_foreign_remote() -> None:
    with pytest.raises(ValueError, match="GitHub.com"):
        create_pr.github_repo("https://github.com.invalid/example/DualArmLab.git")


def test_pushed_changes_only(repo: Path, capsys: pytest.CaptureFixture) -> None:
    (repo / "local.py").write_text("# unpublished\n", encoding="utf-8")
    git(repo, "add", "local.py")
    git(repo, "commit", "-qm", "unpublished")
    (repo / "untracked.txt").touch()
    before = git(repo, "status", "--porcelain")
    link = create_pr.build_link("main", "", "验证中文 & 加号 +", "待验证\n第二行")
    assert git(repo, "status", "--porcelain") == before
    assert urlsplit(link).path == "/example/DualArmLab/compare/main...cww/test"
    query = parse_qs(urlsplit(link).query)
    assert query["quick_pull"] == ["1"]
    assert query["title"] == ["feat: 支持 J4 + J6 & 预检 #1"]
    body = query["body"][0]
    assert "验证中文 & 加号 +" in body and "待验证\n第二行" in body
    assert "示例.py" in body and "unpublished" not in body and "local.py" not in body
    assert "untracked.txt" not in body
    warnings = capsys.readouterr().err
    assert "不一致" in warnings and "未提交" in warnings


def test_no_changes_or_missing_branch(repo: Path) -> None:
    with pytest.raises(ValueError, match="不同的分支"):
        create_pr.build_link("cww/test", "", "", "")
    with pytest.raises(ValueError, match="找不到"):
        create_pr.build_link("missing", "", "", "")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    with pytest.raises(ValueError, match="没有相对"):
        create_pr.build_link("main", "", "", "")


def test_browser_opt_in(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    opened = []
    monkeypatch.setattr(create_pr.webbrowser, "open", lambda url: opened.append(url) is None)
    for flags in ([], ["--open"]):
        monkeypatch.setattr("sys.argv", ["create_pr.py", "--title", "自定义标题", *flags])
        create_pr.main()
        assert len(opened) == len(flags)
    assert parse_qs(urlsplit(opened[0]).query)["title"] == ["自定义标题"]


def test_long_body_fallback(repo: Path, capsys: pytest.CaptureFixture) -> None:
    summary = "变更说明" * 500
    url = create_pr.build_link("main", "title", summary, "")
    assert url.endswith("main...cww/test?quick_pull=1")
    assert summary in capsys.readouterr().out
