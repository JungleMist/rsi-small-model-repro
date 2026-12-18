#!/usr/bin/env python3
"""Summarize SkillOpt SpreadsheetBench runs from their output directories.

Usage:
    python analyze_skillopt_runs.py \
        --run "4B+DS noskill=/path/to/output" \
        --run "9B+DS noskill=/path/to/output" \
        [--json out.json]

Reads summary.json, test_eval_baseline/results.jsonl and test_eval/results.jsonl
(best skill on test), plus history.json and best_skill.md when present.
Prints a markdown table plus detailed per-arm JSON.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from math import comb

DEEPSEEK_IN_PER_M = 0.225
DEEPSEEK_OUT_PER_M = 0.90
OPTIMIZER_ROLES = ("analyst", "merge", "ranking", "slow_update", "meta_skill", "rewrite")


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def category_map(split_dir: str) -> dict[str, str]:
    path = os.path.join(split_dir, "test", "items.json")
    items = load_json(path) or []
    out = {}
    for item in items:
        t = str(item.get("instruction_type", ""))
        if t.startswith("Cell"):
            out[str(item["id"])] = "cell_level"
        elif t.startswith("Sheet"):
            out[str(item["id"])] = "sheet_level"
    return out


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, p)


def pass_set(rows: list[dict]) -> dict[str, bool]:
    return {str(r.get("id")): int(r.get("hard") or 0) == 1 for r in rows}


def bucket(rows: list[dict], cats: dict[str, str], cat: str) -> tuple[int, int]:
    selected = [r for r in rows if cats.get(str(r.get("id"))) == cat]
    return sum(1 for r in selected if int(r.get("hard") or 0) == 1), len(selected)


def failure_mix(rows: list[dict]) -> dict[str, int]:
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
    return dict(mix)


def summarize(label: str, run_dir: str, cats: dict[str, str]) -> dict:
    summary = load_json(os.path.join(run_dir, "summary.json")) or {}
    cfg = summary.get("config", {})

    base_rows = load_jsonl(os.path.join(run_dir, "test_eval_baseline", "results.jsonl"))
    final_rows = load_jsonl(os.path.join(run_dir, "test_eval", "results.jsonl"))
    if not final_rows:
        final_rows = load_jsonl(os.path.join(run_dir, "test_eval_final", "results.jsonl"))
    last_rows = load_jsonl(os.path.join(run_dir, "test_eval_final", "results.jsonl"))

    base = pass_set(base_rows)
    final = pass_set(final_rows)
    ids = sorted(set(base) & set(final))
    b_pass = sum(1 for i in ids if base[i])
    f_pass = sum(1 for i in ids if final[i])
    fail_to_pass = sum(1 for i in ids if (not base[i]) and final[i])
    pass_to_fail = sum(1 for i in ids if base[i] and (not final[i]))
    stable_pass = sum(1 for i in ids if base[i] and final[i])

    base_rows_by_id = {str(r.get("id")): r for r in base_rows}
    final_rows_by_id = {str(r.get("id")): r for r in final_rows}

    cat_stats = {}
    for cat in ("cell_level", "sheet_level", "overall"):
        if cat == "overall":
            b, n = b_pass, len(ids)
        else:
            b = sum(1 for i in ids if cats.get(i) == cat and base[i])
            n = sum(1 for i in ids if cats.get(i) == cat)
        if cat == "overall":
            f = f_pass
        else:
            f = sum(1 for i in ids if cats.get(i) == cat and final[i])
        cat_stats[cat] = {"baseline": b, "final": f, "total": n}

    tokens = summary.get("token_summary", {}) or {}
    opt_in = opt_out = opt_calls = 0
    for role in OPTIMIZER_ROLES:
        t = tokens.get(role) or {}
        opt_in += int(t.get("prompt_tokens", 0) or 0)
        opt_out += int(t.get("completion_tokens", 0) or 0)
        opt_calls += int(t.get("calls", 0) or 0)
    opt_cost = (opt_in / 1e6) * DEEPSEEK_IN_PER_M + (opt_out / 1e6) * DEEPSEEK_OUT_PER_M

    history = load_json(os.path.join(run_dir, "history.json")) or []
    best_skill_path = os.path.join(run_dir, "best_skill.md")
    final_skill_path = os.path.join(
        run_dir, "skills", f"skill_v{int(summary.get('total_steps') or 0):04d}.md")
    best_skill_text = ""
    if os.path.exists(best_skill_path):
        best_skill_text = open(best_skill_path, encoding="utf-8").read()

    # Training-task IDs that leak into the final skill (approximate: exact
    # substring match for IDs of length >= 4, which avoids single-digit noise).
    train_items = load_json(os.path.join(cfg.get("split_dir", ""), "train", "items.json")) or []
    train_ids = [str(it["id"]) for it in train_items if len(str(it["id"])) >= 4]
    leaked_ids = [tid for tid in train_ids if tid in best_skill_text]

    actions = Counter(str(h.get("action", "")) for h in history)
    cand_lens = [int(h.get("candidate_skill_len", 0) or 0) for h in history]
    step_rows = [
        {
            "step": h.get("step"),
            "epoch": h.get("epoch"),
            "rollout_hard": h.get("rollout_hard"),
            "selection_hard": h.get("selection_hard"),
            "action": h.get("action"),
            "candidate_skill_len": h.get("candidate_skill_len"),
            "wall_time_s": h.get("wall_time_s"),
        }
        for h in history
    ]

    result = {
        "label": label,
        "run_dir": run_dir,
        "config": {
            "optimizer_model": cfg.get("optimizer_model"),
            "target_model": cfg.get("target_model"),
            "skill_init": cfg.get("skill_init"),
            "train_size": cfg.get("train_size"),
            "num_epochs": cfg.get("num_epochs"),
            "total_steps": summary.get("total_steps"),
            "batch_size": cfg.get("batch_size"),
            "minibatch_size": cfg.get("minibatch_size"),
            "workers": cfg.get("workers"),
            "exec_timeout": cfg.get("exec_timeout"),
            "seed": cfg.get("seed"),
            "split_dir": cfg.get("split_dir"),
            "target_base_url": cfg.get("target_qwen_chat_base_url"),
            "optimizer_base_url": cfg.get("optimizer_qwen_chat_base_url"),
        },
        "selection": {
            "baseline_hard": summary.get("baseline_selection_hard"),
            "best_hard": summary.get("best_selection_hard"),
            "final_hard": summary.get("final_selection_hard"),
            "best_step": summary.get("best_step"),
            "best_origin": summary.get("best_origin"),
            "accepts": summary.get("total_accepts"),
            "rejects": summary.get("total_rejects"),
            "skips": summary.get("total_skips"),
        },
        "test": {
            "baseline_hard": summary.get("baseline_test_hard"),
            "final_hard": summary.get("test_hard"),
            "last_skill_hard": summary.get("final_test_hard"),
            "delta_pp": (summary.get("test_delta_hard") or 0.0) * 100,
            "n": len(ids),
            "baseline_pass": b_pass,
            "final_pass": f_pass,
            "fail_to_pass": fail_to_pass,
            "pass_to_fail": pass_to_fail,
            "stable_pass": stable_pass,
            "retention": (stable_pass / b_pass) if b_pass else None,
            "mcnemar_p": mcnemar_exact(fail_to_pass, pass_to_fail),
            "categories": cat_stats,
        },
        "failures": {
            "baseline": failure_mix(base_rows),
            "final": failure_mix(final_rows),
            "last_skill": failure_mix(last_rows) if last_rows else None,
        },
        "tokens": {
            "optimizer_calls": opt_calls,
            "optimizer_prompt_tokens": opt_in,
            "optimizer_completion_tokens": opt_out,
            "optimizer_cost_usd": round(opt_cost, 4),
            "all": tokens.get("_total"),
        },
        "skill": {
            "best_size_b": len(best_skill_text.encode("utf-8")),
            "final_size_b": os.path.getsize(final_skill_path) if os.path.exists(final_skill_path) else None,
            "history_candidate_lens": cand_lens,
            "train_id_mentions": len(leaked_ids),
            "train_ids_mentioned": leaked_ids,
        },
        "wall_time_s": summary.get("total_wall_time_s"),
        "actions": dict(actions),
        "steps": step_rows,
    }
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="label=/path/to/skillopt/output")
    ap.add_argument("--split-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "skillopt",
        "data", "spreadsheetbench_split"))
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    cats = category_map(os.path.abspath(args.split_dir))
    results = []
    for spec in args.run:
        label, path = spec.split("=", 1)
        results.append(summarize(label, os.path.abspath(path), cats))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"wrote {args.json}")

    hdr = ("| arm | val base→best→final | test base | test final | Δpp | flips +/− | McNemar p "
           "| cell | sheet | accepts | best skill | optimizer tok in/out | cost | wall |")
    print(hdr)
    print("|" + "---|" * 14)
    for r in results:
        s, t = r["selection"], r["test"]
        c = t["categories"]
        def pct(x):
            return "—" if x is None else f"{x*100:.1f}%"
        print(
            f"| {r['label']} | {pct(s['baseline_hard'])}→{pct(s['best_hard'])}→{pct(s['final_hard'])} "
            f"| {pct(t['baseline_hard'])} ({t['baseline_pass']}/{t['n']}) "
            f"| {pct(t['final_hard'])} ({t['final_pass']}/{t['n']}) | {t['delta_pp']:+.1f} "
            f"| +{t['fail_to_pass']}/−{t['pass_to_fail']} | {t['mcnemar_p']:.4f} "
            f"| {c['cell_level']['baseline']}→{c['cell_level']['final']}/{c['cell_level']['total']} "
            f"| {c['sheet_level']['baseline']}→{c['sheet_level']['final']}/{c['sheet_level']['total']} "
            f"| {s['accepts']}/{r['config']['total_steps']} | {r['skill']['best_size_b']} B "
            f"| {r['tokens']['optimizer_prompt_tokens']/1e6:.2f}M/{r['tokens']['optimizer_completion_tokens']/1e3:.0f}k "
            f"| ${r['tokens']['optimizer_cost_usd']:.3f} | {r['wall_time_s']/3600:.2f}h |"
        )

    print("\nDetailed JSON:")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
