"""Static acceptance audit that is safe to run on a login node."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
FORBIDDEN_IMPORT_PREFIXES = (
    "src.moka",
    "src.mias",
    "deepspeed",
    "flash_attn",
    "peft",
    "pandas",
    "sklearn",
    "torchvision",
    "torchaudio",
    "whisper",
)
FORBIDDEN_DIRECT_DEPENDENCIES = {
    "deepspeed",
    "flash-attn",
    "peft",
    "pandas",
    "scikit-learn",
    "sklearn",
    "torchvision",
    "torchaudio",
    "openai-whisper",
    "triton",
}


def imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    return imported


def dependency_name(specification: str) -> str:
    return specification.split("[", 1)[0].split("@", 1)[0].split("=", 1)[0].split(">", 1)[0].strip().lower()


def main() -> None:
    assert not (SOURCE / "moka").exists()
    assert not (SOURCE / "mias").exists()
    failures = []
    for path in SOURCE.rglob("*.py"):
        for module in imported_modules(path):
            if module.startswith(FORBIDDEN_IMPORT_PREFIXES):
                failures.append(f"{path.relative_to(ROOT)} imports {module}")
        text = path.read_text(encoding="utf-8")
        if "batch_input_ids" in text or "batch_labels" in text:
            failures.append(f"{path.relative_to(ROOT)} contains a legacy batch key")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    direct = {dependency_name(spec) for spec in project["project"]["dependencies"]}
    forbidden = sorted(direct & FORBIDDEN_DIRECT_DEPENDENCIES)
    if forbidden:
        failures.append(f"forbidden direct dependencies: {forbidden}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Standalone audit passed for {len(list(SOURCE.rglob('*.py')))} modules")


if __name__ == "__main__":
    main()
