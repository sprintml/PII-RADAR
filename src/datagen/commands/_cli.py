"""Plumbing shared by the commands."""

from collections.abc import Collection, Iterable

import typer


def check_choice(value: str, choices: Collection[str], option: str) -> None:
    """Reject `value` as a bad `option` unless it is one of `choices`."""
    if value not in choices:
        raise typer.BadParameter(f"{option} must be one of {list(choices)}")


def echo_lines(lines: Iterable[object]) -> None:
    for line in lines:
        typer.echo(line)


def exit_if(failed: object) -> None:
    """Exit with status 1 when `failed` is truthy, so a command can gate a batch loop."""
    if failed:
        raise typer.Exit(code=1)
