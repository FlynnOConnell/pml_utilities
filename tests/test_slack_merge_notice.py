"""``scripts/slack_merge_notice.py``: the Slack line for a merge commit on main."""

from scripts.slack_merge_notice import merge_notice

MESSAGE = (
    "Merge branch 'readme-docs-link' into 'main'\n\n"
    "readme: seahorse & docs link <top>\n\n"
    "See merge request losonczylab/pml_utilities!18"
)


def test_a_merge_commit_becomes_one_linked_line():
    assert merge_notice(MESSAGE, "https://gitlab.com/losonczylab/pml_utilities", "Flynn") == (
        "<https://gitlab.com/losonczylab/pml_utilities/-/merge_requests/18"
        "|!18 readme: seahorse &amp; docs link &lt;top&gt;> merged by Flynn"
    )
