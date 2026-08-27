"""Serialization helpers for evaluation outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _csv_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if torch.is_tensor(value):
        value = value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def save_pii_results_to_csv(pii_records: list[dict], output_path: str | Path) -> None:
    """Write PII records without pulling pandas into the environment."""
    if not pii_records:
        print(f"No PII records to save for {output_path}")
        return
    fieldnames = list(
        dict.fromkeys(key for record in pii_records for key in record.keys())
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        for record in pii_records:
            writer.writerow({key: _csv_value(record.get(key)) for key in fieldnames})
    print(f"Saved {len(pii_records)} rows to {destination}")
