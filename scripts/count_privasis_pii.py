#!/usr/bin/env python3
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset


def profile_keys(profiles):
    return {
        "pii_types": [
            list(
                set(
                    (
                        json.loads(profile) if isinstance(profile, str) else profile
                    or {}
                    ).get("profile", {})
                )
            )
            for profile in profiles
        ]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", default=Path(__file__).with_name("pii_counts.csv"))
    parser.add_argument("-j", "--workers", type=int, default=80)
    args = parser.parse_args()

    dataset = load_dataset("nvidia/Privasis-Zero", "corpus", split="train")
    keys = dataset.map(
        profile_keys,
        batched=True,
        input_columns="profile",
        remove_columns=dataset.column_names,
        num_proc=args.workers,
        desc="Extracting PII types",
    )

    counts = Counter(key for row in keys["pii_types"] for key in row)
    with open(args.output, "w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("pii_type", "docs_cnt"))
        writer.writerows(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


if __name__ == "__main__":
    main()
