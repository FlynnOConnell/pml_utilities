"""``scripts/slack_notice.py``: the Slack message for a release tag and the line for a merge commit on main."""

import pytest
from scripts.slack_notice import merge_notice, release_notice

PROJECT = "https://gitlab.com/losonczylab/pml_utilities"
MESSAGE = (
    "Merge branch 'readme-docs-link' into 'main'\n\n"
    "readme: seahorse & docs link <top>\n\n"
    "See merge request losonczylab/pml_utilities!18"
)
CHANGELOG = (
    "# Changelog\n\n"
    "## v4.0.0 — 2026-11-18\n\n"
    "- First release on PyPI.\n\n"
    "## v4.1.0 — 2026-12-10\n\n"
    "- **Process > MaskNMF** runs masknmf's own pipeline, see the [guide](https://example.org/guide).\n"
    "- Saved as `<stem>.trace.zarr`.\n"
)


def test_a_release_tag_becomes_the_install_line_and_its_changelog_section():
    assert release_notice("v4.1.0", CHANGELOG, PROJECT) == (
        "*pml_utilities v4.1.0*\n"
        '```uv pip install "pml_utilities[all] @ git+https://gitlab.com/losonczylab/pml_utilities.git@v4.1.0"```\n'
        "• *Process &gt; MaskNMF* runs masknmf's own pipeline, see the <https://example.org/guide|guide>.\n"
        "• Saved as `&lt;stem&gt;.trace.zarr`."
    )
    assert release_notice("v4.0.0", CHANGELOG, PROJECT).endswith("```\n• First release on PyPI.")


def test_a_tag_the_changelog_has_no_section_for_is_refused():
    with pytest.raises(ValueError, match="v4.2.0"):
        release_notice("v4.2.0", CHANGELOG, PROJECT)


def test_a_merge_commit_becomes_one_linked_line():
    assert merge_notice(MESSAGE, PROJECT, "Flynn") == (
        "<https://gitlab.com/losonczylab/pml_utilities/-/merge_requests/18"
        "|!18 readme: seahorse &amp; docs link &lt;top&gt;> merged by Flynn"
    )
