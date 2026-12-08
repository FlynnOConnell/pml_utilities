"""Post one line to Slack for the merge request a merge commit on main closes.

Run by the ``slack`` job of ``.gitlab-ci.yml`` on GitLab's own variables; the
channel is the one the webhook in ``SLACK_WEBHOOK_URL`` was made for.

usage:
    python scripts/slack_merge_notice.py
"""
import html
import json
import os
import re
import urllib.request

MERGE_REQUEST = re.compile(r"^See merge request \S+!(\d+)$", re.MULTILINE)


def merge_notice(message: str, project_url: str, merged_by: str) -> str:
    """The Slack line for GitLab's merge commit ``message``: the request's number and title linked to it, and who merged it."""
    number = MERGE_REQUEST.search(message).group(1)
    title = message.split("\n\n")[1].strip()
    return (
        f"<{project_url}/-/merge_requests/{number}|!{number} {html.escape(title, quote=False)}>"
        f" merged by {html.escape(merged_by, quote=False)}"
    )


def main() -> int:
    """Post the notice for the commit the pipeline runs on."""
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
