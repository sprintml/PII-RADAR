"""Build provenance shared by the corpus and benchmark exports."""

import subprocess


def git_commit_hash() -> str | None:
    """Current repository commit, for provenance in metadata; None outside a repo."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
