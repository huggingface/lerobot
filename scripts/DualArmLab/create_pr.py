# 用途  生成 GitHub PR 预填链接，提交前由你在网页核对。
# 环境  在仓库根目录使用 Python 3.9+ 和 Git，无需激活 Conda。
# 配置  从本地 Git 读取 origin 地址和远端跟踪分支，默认目标为 main。
# 帮助  python3 scripts/DualArmLab/create_pr.py --help
# 示例  python3 scripts/DualArmLab/create_pr.py --open
#
# 1. 先把要评审的提交 push 到个人分支。需要更新远端信息时，手动运行 git fetch origin。
# 2. python3 scripts/DualArmLab/create_pr.py
# 3. 按住 Ctrl 点击输出的链接，核对分支、说明和测试结果，再点 Create pull request。
#
# 可选填写项（直接加在命令后面，无需修改代码）
# --title "本次 PR 的标题"       默认取当前远程分支最近一次提交的标题
# --summary "做了什么，为什么"    建议写明本次改动的目的
# --tests "测试命令、结果及未验证项"  只填写实际完成的验证
# --base main                    目标分支，默认 main
# --open                         直接打开浏览器，仍需手动提交
# 示例
# python3 scripts/DualArmLab/create_pr.py --title "新增运动日志" --summary "排查跟随延迟" --tests "待真机复测"
# 标题和说明会写进网址，请勿填写密钥、令牌或私有日志。
"""Generate a prefilled GitHub PR link from local Git refs. No push or PR submission."""

import argparse
import re
import subprocess
import sys
import webbrowser
from pathlib import Path
from urllib.parse import quote, urlencode

ROOT = Path(__file__).resolve().parents[2]
# 保持链接简短，长列表可在 GitHub 的 Commits 和 Files changed 中查看。
LINK_BUDGET = 4000


def git(*args: str) -> str:
    """Run a read-only Git command without printing potentially sensitive remote URLs."""
    result = subprocess.run(
        ["git", "--no-optional-locks", *args],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        raise ValueError(f"git {args[0]} 失败，请检查仓库、origin 和分支状态。")
    return result.stdout.rstrip("\n")


def github_repo(remote: str) -> str:
    """Extract owner/repo from an HTTPS or SSH origin, omitting credentials."""
    match = re.fullmatch(
        r"(?:https://(?:[^/]+@)?github\.com/|git@github\.com:|ssh://git@github\.com(?::\d+)?/)"
        r"([\w-]+/[\w.-]+)/?",
        remote,
        re.ASCII | re.IGNORECASE,
    )
    if not match:
        raise ValueError("请检查 origin，当前支持 GitHub.com 的 HTTPS 和 SSH 仓库地址。")
    return match[1].removesuffix(".git")


def remote_ref(branch: str) -> str:
    """Resolve a full remote-tracking ref without fetching or changing the worktree."""
    ref = f"refs/remotes/origin/{branch}"
    try:
        git("show-ref", "--verify", "--quiet", ref)
    except ValueError as exc:
        raise ValueError(f"找不到 origin/{branch}。请确认分支已推送，并运行 git fetch origin。") from exc
    return ref


def build_link(base: str, title: str, summary: str, tests: str) -> str:
    """Use the same comparison direction as GitHub, including only pushed changes."""
    branch = git("branch", "--show-current")
    if not branch:
        raise ValueError("HEAD 未指向分支，请先切换到个人开发分支。")
    if branch == base:
        raise ValueError(f"当前分支和目标分支都是 {base}，请选择不同的分支。")
    repo = github_repo(git("remote", "get-url", "origin"))
    target, source = remote_ref(base), remote_ref(branch)
    if git("rev-parse", "HEAD") != git("rev-parse", source):
        print(f"注意：本地提交与 origin/{branch} 不一致，说明仅根据远端跟踪分支生成。", file=sys.stderr)
    if git("status", "--porcelain"):
        print("工作区有未提交的改动，本次 PR 不包含这些改动。", file=sys.stderr)

    # 两个点列出个人分支独有的提交，三个点从共同祖先比较文件。
    commits = git("log", "--format=%h %s", f"{target}..{source}", "--").splitlines()
    if not commits:
        raise ValueError(f"origin/{branch} 没有相对 {base} 的新提交。请确认已推送，或检查是否已合并。")
    files = git("diff", "--no-ext-diff", "--name-only", "-z", f"{target}...{source}", "--").split("\0")[:-1]
    title = title.strip() or commits[0].partition(" ")[2]
    print(f"仓库 {repo}    {branch} → {base}    {len(commits)} 个提交，{len(files)} 个文件")
    print(f"标题 {title}")
    compare = f"https://github.com/{repo}/compare/{quote(base)}...{quote(branch)}?quick_pull=1"

    # 沿用仓库模板的勾选项，测试和评审结果留给提交者确认。
    template = ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md"
    checklist = ""
    if template.is_file():
        items = [s for s in template.read_text(encoding="utf-8").splitlines() if s.startswith("- [ ] ")]
        if items:
            checklist = "\n\n## 合并前检查\n" + "\n".join(items)
    for limit in (12, 5, 0):
        sections = [f"## 变更说明\n{summary.strip() or title}"]
        for label, entries in (("提交记录", commits), ("变更文件", files)):
            lines = [f"## {label}（{len(entries)}）"]
            lines.extend(f"- `{item}`" for item in entries[:limit])
            if len(entries) > limit:
                lines.append(f"其余 {len(entries) - limit} 项请在 GitHub 查看。")
            sections.append("\n".join(lines))
        sections.append(f"## 测试情况\n{tests.strip() or '待补充测试命令、结果及未验证项。'}")
        body = "\n\n".join(sections) + checklist
        url = compare + "&" + urlencode({"title": title, "body": body})
        if len(url) <= LINK_BUDGET:
            return url
    print("说明较长，请将以下正文复制到网页中并填写标题。")
    print(body)
    return compare


def build_parser() -> argparse.ArgumentParser:
    """Describe CLI options without invoking Git or opening a browser."""
    parser = argparse.ArgumentParser(
        description="生成 GitHub PR 预填链接。只读本地 Git，不推送、不提交 PR。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "在仓库根目录执行，先推送个人分支，按需运行 git fetch origin 更新比较信息。\n"
            "  python3 scripts/DualArmLab/create_pr.py\n"
            "  python3 scripts/DualArmLab/create_pr.py --open\n"
            '  python3 scripts/DualArmLab/create_pr.py --title "新增运动日志" '
            '--summary "排查跟随延迟" --tests "待真机复测"\n\n'
            "标题和说明会写进网址，请勿填写密钥或私有日志。"
        ),
    )
    parser.add_argument("--base", default="main", help="目标分支，默认 main")
    parser.add_argument("--title", default="", help="PR 标题，默认使用最新推送的提交标题")
    parser.add_argument("--summary", default="", help="改动目的和内容，默认沿用标题")
    parser.add_argument("--tests", default="", help="实际测试结果，默认留待补充")
    parser.add_argument("--open", action="store_true", help="用默认浏览器打开链接")
    return parser


def main() -> None:
    """Print a clickable link and open it only when explicitly requested."""
    parser = build_parser()
    args = parser.parse_args()
    try:
        url = build_link(args.base, args.title, args.summary, args.tests)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"无法生成 PR 链接。{exc}\n")
    print("在 VS Code 终端按住 Ctrl 点击下方链接，核对后手动创建 PR。")
    print(url)
    if args.open and not webbrowser.open(url):
        print("浏览器未能打开，请手动点击上方链接。", file=sys.stderr)


if __name__ == "__main__":
    main()
