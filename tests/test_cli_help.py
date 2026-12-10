"""``mbo --help`` and every command's help print their preformatted paragraphs, never click's paragraph marker."""

from click.testing import CliRunner
from mbo_utilities.cli import main


def test_no_help_text_shows_the_paragraph_marker():
    runner = CliRunner()
    for arguments in [["--help"], *([name, "--help"] for name in main.commands)]:
        result = runner.invoke(main, arguments)
        assert result.exit_code == 0, arguments
        assert "\\b" not in result.output, arguments
    assert (
        "  mbo PATH --metadata   print metadata only\n"
        in runner.invoke(main, ["--help"]).output
    )
