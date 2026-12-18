#!/usr/bin/env python3
"""Compare a no-skill SkillOpt run with the matching initial-skill run.

Usage:
    python compare_skillopt_runs.py \
        --noskill /path/to/noskill_output \
        --initial /path/to/initial_skill_output \
        [--initial-skill /path/to/initial.md]

Both runs must use the same target model and the same 280-item test split.
Prints pass-set overlaps, category breakdowns and skill-text similarity.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

GENERIC = re.compile(r"[a-z0-9_]+")


def load_jsonl(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pass_ids(run_dir: str, sub: str) -> set[str]:
    rows = load_jsonl(os.path.join(run_dir, sub, "results.jsonl"))
    return {str(r.get("id")) for r in rows if int(r.get("hard") or 0) == 1}


def category_map(split_dir: str) -> dict[str, str]:
    items = load_json(os.path.join(split_dir, "test", "items.json"))
    out = {}
    for it in items:
        t = str(it.get("instruction_type", ""))
        out[str(it["id"])] = "cell_level" if t.startswith("Cell") else "sheet_level"
    return out


def shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = GENERIC.findall(text.lower())
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def read_text(path: str) -> str:
    if not os.path.exists(path):
        return ""
    return open(path, encoding="utf-8").read()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--noskill", required=True)
    ap.add_argument("--initial", required=True)
    ap.add_argument("--initial-skill", default=None)
    ap.add_argument("--split-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "skillopt",
        "data", "spreadsheetbench_split"))
    args = ap.parse_args()

    cats = category_map(os.path.abspath(args.split_dir))
    new_base = pass_ids(args.noskill, "test_eval_baseline")
    old_base = pass_ids(args.initial, "test_eval_baseline")
    new_final = pass_ids(args.noskill, "test_eval")
    old_final = pass_ids(args.initial, "test_eval")

    def show(name: str, a: set[str], b: set[str]) -> None:
        only_a = a - b
        only_b = b - a
        print(f"\n{name}: noskill={len(a)} initial={len(b)} shared={len(a & b)}")
        print(f"  only noskill ({len(only_a)}): {sorted(only_a)}")
        print(f"  only initial ({len(only_b)}): {sorted(only_b)}")
        for cat in ("cell_level", "sheet_level"):
            na = sum(1 for i in only_a if cats.get(i) == cat)
            nb = sum(1 for i in only_b if cats.get(i) == cat)
            print(f"  {cat}: only noskill={na}, only initial={nb}")

    show("BASELINE TEST", new_base, old_base)
    show("FINAL TEST", new_final, old_final)

    # Skill text similarity.
    new_skill = read_text(os.path.join(args.noskill, "best_skill.md"))
    old_skill = read_text(os.path.join(args.initial, "best_skill.md"))
    initial_path = args.initial_skill or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "skillopt",
        "skillopt", "envs", "spreadsheetbench", "skills", "initial.md")
    seed = read_text(initial_path)
    print("\nSKILL TEXT")
    print(f"  sizes: noskill={len(new_skill.encode())}B initial-run={len(old_skill.encode())}B seed={len(seed.encode())}B")
    for name, a, b in (
        ("noskill vs initial-run", new_skill, old_skill),
        ("noskill vs seed", new_skill, seed),
        ("initial-run vs seed", old_skill, seed),
    ):
        print(f"  {name}: 5-gram Jaccard={jaccard(shingles(a), shingles(b)):.3f}")

    # Failure mix.
    for label, run_dir in (("noskill", args.noskill), ("initial", args.initial)):
        for sub in ("test_eval_baseline", "test_eval"):
            rows = load_jsonl(os.path.join(run_dir, sub, "results.jsonl"))
            mix = Counter()
            for r in rows:
                if int(r.get("hard") or 0) == 1:
                    mix["pass"] += 1
                elif r.get("phase") == "timeout":
                    mix["timeout"] += 1
                else:
                    reason = str(r.get("fail_reason") or "")
                    if reason.startswith("unexpected"):
                        mix["unexpected"] += 1
                    elif reason.startswith("exec-error"):
                        mix["exec-error"] += 1
                    else:
                        mix["eval-mismatch"] += 1
            print(f"  {label} {sub}: {dict(mix)}")


if __name__ == "__main__":
    main()
