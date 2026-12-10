"""Post to Slack for a release tag, or for the merge request a merge commit on main closes.

Run by the ``slack`` job of ``.gitlab-ci.yml`` on GitLab's own variables; the
channel is the one the webhook in ``SLACK_WEBHOOK_URL`` was made for. A release
tag posts the install steps and the tag's section of ``CHANGELOG.md``, a merge
commit one line.

usage:
    python scripts/slack_notice.py
"""
import html
import json
import os
import re
import urllib.request
from pathlib import Path

# pml_envs installs the suite and locks this repository's commit, so a release reaches people through it
INSTALL = (
    "Update: PML Studio &gt; Settings &gt; Environment &gt; Update and restart, or `pml-envs update`\n"
    "New install, Windows: `irm https://gitlab.com/losonczylab/pml_envs/-/raw/main/scripts/install.ps1 | iex`\n"
    "New install, Linux and macOS: "
    "`curl -fsSL https://gitlab.com/losonczylab/pml_envs/-/raw/main/scripts/install.sh | bash`"
)
MERGE_REQUEST = re.compile(r"^See merge request \S+!(\d+)$", re.MULTILINE)


def release_notice(tag: str, changelog: str) -> str:
    """The Slack message for release ``tag``: its name, the install steps and the tag's section of ``changelog``."""
    section = re.search(
        rf"^## {re.escape(tag)}(?=\s)[^\n]*\n(.*?)(?=^## |\Z)", changelog, re.MULTILINE | re.DOTALL
    )
    if section is None:
        raise ValueError(f"the changelog has no '## {tag}' section")
    notes = html.escape(section.group(1).strip(), quote=False)
    notes = re.sub(r"\*\*(.+?)\*\*", r"*\1*", notes)
    notes = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"<\2|\1>", notes)
    notes = re.sub(r"^- ", "• ", notes, flags=re.MULTILINE)
    return f"*pml_utilities {tag}*\n{INSTALL}\n{notes}"


def merge_notice(message: str, project_url: str, merged_by: str) -> str:
    """The Slack line for GitLab's merge commit ``message``: the request's number and title linked to it, and who merged it."""
    number = MERGE_REQUEST.search(message).group(1)
    title = message.split("\n\n")[1].strip()
    return (
        f"<{project_url}/-/merge_requests/{number}|!{number} {html.escape(title, quote=False)}>"
        f" merged by {html.escape(merged_by, quote=False)}"
    )


def main() -> int:
    """Post the notice for the tag or the merge commit the pipeline runs on."""
    tag = os.environ.get("CI_COMMIT_TAG")
    if tag:
        changelog = (Path(__file__).parent.parent / "CHANGELOG.md").read_text(encoding="utf-8")
        text = release_notice(tag, changelog)
    else:
        text = merge_notice(
            os.environ["CI_COMMIT_MESSAGE"], os.environ["CI_PROJECT_URL"], os.environ["GITLAB_USER_NAME"]
        )
    print(text)
    request = urllib.request.Request(
        os.environ["SLACK_WEBHOOK_URL"],
        data=json.dumps({"text": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    urllib.request.urlopen(request, timeout=30)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
