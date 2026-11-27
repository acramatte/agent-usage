from importlib.metadata import version

import pytest

from agent_usage import cli


def run(capsys, *argv):
    with pytest.raises(SystemExit) as e:
        cli.main(list(argv))
    out = capsys.readouterr()
    return e.value.code, out.out, out.err


def test_no_command_prints_the_full_help(capsys):
    code, _, err = run(capsys)
    assert code == 2
    assert "commands:" in err and "examples:" in err and "dashboard" in err


def test_version(capsys):
    code, out, _ = run(capsys, "--version")
    assert (code, out) == (0, f"agent-usage {version('agent-usage')}\n")


def test_unknown_argument_is_reported_with_its_command_usage(capsys):
    code, _, err = run(capsys, "dashboard", "--bogus")
    assert code == 2
    assert err.startswith("usage: agent-usage dashboard")
    assert "unrecognized arguments: --bogus" in err


def test_sync_without_repo_shows_sync_usage(capsys, monkeypatch):
    monkeypatch.delenv("AGENT_USAGE_HF_REPO", raising=False)
    code, _, err = run(capsys, "sync")
    assert code == 2
    assert err.startswith("usage: agent-usage sync")
    assert "--repo USER/DATASET is required" in err
