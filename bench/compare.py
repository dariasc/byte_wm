#!/usr/bin/env python3
"""Merge multi-round Google Benchmark JSONs and compare with upstream tools/compare.py."""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def merge_side(side_dir: Path, out_path: Path) -> bool:
    files = sorted(Path(p) for p in glob.glob(str(side_dir / "**" / "gbench_*.json"), recursive=True))
    if not files:
        return False

    ctx: dict = {}
    by_name: dict[str, list[dict]] = defaultdict(list)
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        ctx = ctx or data.get("context", {})
        by_run: dict[str, list[dict]] = defaultdict(list)
        for b in data.get("benchmarks", []):
            by_run[b.get("run_name") or b["name"]].append(b)
        for name, entries in by_run.items():
            iters = [e for e in entries if e.get("run_type") == "iteration"]
            chosen = iters or [e for e in entries if e.get("aggregate_name") == "median"]
            by_name[name].extend(chosen)

    benches = []
    for fam_idx, (name, samples) in enumerate(by_name.items()):
        for rep_idx, s in enumerate(samples):
            entry = dict(s)
            entry["name"] = name
            entry["run_name"] = name
            entry["run_type"] = "iteration"
            entry["family_index"] = fam_idx
            entry["per_family_instance_index"] = 0
            entry["repetition_index"] = rep_idx
            benches.append(entry)
        agg = {
            "name": f"{name}_median",
            "run_name": name,
            "family_index": fam_idx,
            "per_family_instance_index": 0,
            "run_type": "aggregate",
            "aggregate_name": "median",
            "aggregate_unit": "time",
            "iterations": len(samples),
            "real_time": statistics.median(x["real_time"] for x in samples),
            "cpu_time": statistics.median(x["cpu_time"] for x in samples),
            "time_unit": samples[0].get("time_unit", "ns"),
        }
        if "bytes_per_elem" in samples[0]:
            agg["bytes_per_elem"] = statistics.median(x["bytes_per_elem"] for x in samples)
        benches.append(agg)

    out_path.write_text(json.dumps({"context": ctx, "benchmarks": benches}, indent=2) + "\n", encoding="utf-8")
    return True


def find_significant(diff: list[dict], alpha: float, threshold_pct: float) -> tuple[list[tuple], list[tuple]]:
    thresh = threshold_pct / 100.0
    pvals = {
        e["name"]: e["utest"]["time_pvalue"]
        for e in diff
        if e.get("utest") and e["utest"].get("time_pvalue") is not None
    }
    regs, imps = [], []
    for e in diff:
        if e.get("aggregate_name") != "median":
            continue
        name = e["name"].removesuffix("_median")
        m = e["measurements"][0]
        p = pvals.get(name)
        if p is not None and p < alpha and abs(m["time"]) >= thresh:
            row = (m["time"], name, m["real_time"], m["real_time_other"], p)
            (regs if m["time"] > 0 else imps).append(row)
    regs.sort(reverse=True)
    imps.sort()
    return regs, imps


def render_markdown(
    diff: list[dict],
    raw_txt: str,
    base_label: str,
    head_label: str,
    dataset: str,
    alpha: float,
    threshold_pct: float,
) -> str:
    regs, imps = find_significant(diff, alpha, threshold_pct)
    geomean = next((e for e in diff if e["name"] == "OVERALL_GEOMEAN"), None)

    ds_suffix = f", `{dataset}`" if dataset and dataset != "uniform" else ""
    title = (
        f"## Benchmark Comparison (`{base_label}` -> `{head_label}`{ds_suffix})"
        if base_label and head_label
        else f"## Benchmark Comparison{f' (`{dataset}`)' if dataset and dataset != 'uniform' else ''}"
    )
    parts = []
    if geomean:
        parts.append(f"Geomean: `{geomean['measurements'][0]['time'] * 100:+.2f}%`")
    parts.append(f"Regressions: `{len(regs)}`")
    parts.append(f"Improvements: `{len(imps)}` (`p < {alpha:g}`, `|delta| >= {threshold_pct:g}%`)")

    lines = [title, "", " | ".join(parts), ""]
    if regs or imps:
        lines += [
            "| Benchmark | Base (ns) | Head (ns) | Delta | p-value |",
            "|---|---:|---:|---:|---:|",
        ]
        for d, name, old, new, p in regs + imps:
            lines.append(f"| `{name}` | {old:.1f} | {new:.1f} | {d * 100:+.2f}% | {p:.4f} |")
        lines.append("")

    lines += [
        "<details><summary>Full compare.py output</summary>",
        "",
        "```text",
        raw_txt.rstrip(),
        "```",
        "",
        "</details>",
        "",
    ]
    return "\n".join(lines)


def render_sdsl_section(head_json: Path, sdsl_json: Path) -> str:
    head = json.loads(head_json.read_text(encoding="utf-8"))
    sdsl = json.loads(sdsl_json.read_text(encoding="utf-8"))

    # (op, regime) -> (ns, bpe)
    sdsl_map: dict[tuple[str, str], tuple[float, float | None]] = {}
    for b in sdsl.get("benchmarks", []):
        if b.get("aggregate_name") != "median":
            continue
        parts = b["run_name"].split("/")
        if len(parts) == 4:
            op, _, _, regime = parts
            sdsl_map[(op, regime)] = (b["real_time"], b.get("bytes_per_elem"))

    # (rank, simd) -> {(op, regime): (ns, bpe)}
    wm_map: dict[tuple[str, str], dict[tuple[str, str], tuple[float, float | None]]] = defaultdict(dict)
    for b in head.get("benchmarks", []):
        if b.get("aggregate_name") != "median":
            continue
        parts = b["run_name"].split("/")
        if len(parts) == 5 and parts[0] != "sweep_bsize":
            op, rank, _, regime, simd = parts
            wm_map[(rank, simd)][(op, regime)] = (b["real_time"], b.get("bytes_per_elem"))

    if not sdsl_map or not wm_map:
        return ""

    simd_order = {"avx512": 0, "avx2": 1, "sse4.1": 2}
    rank_order = {"Plain": 0, "Bidir": 0, "Compressed": 1}
    cols = sorted(wm_map.keys(), key=lambda rs: (simd_order.get(rs[1], 9), rank_order.get(rs[0], 9), rs))
    col_labels = [f"{'Comp' if r == 'Compressed' else r} ({s})" for r, s in cols]

    lines = ["### vs `sdsl::wm_int`", ""]

    # Space table
    ranks = sorted({r for r, _ in cols}, key=lambda r: rank_order.get(r, 9))
    lines += [
        "| BPE | `sdsl::wm_int` | " + " | ".join(f"`byte_wm` {r}" for r in ranks) + " |",
        "|---|---:|" + "---:|" * len(ranks),
    ]
    for regime in ("Hot", "Cold"):
        sdsl_bpes = [bpe for (op, reg), (_, bpe) in sdsl_map.items() if reg == regime and bpe is not None]
        if not sdsl_bpes:
            continue
        row = [regime, f"{sdsl_bpes[0]:.2f}"]
        for r in ranks:
            bpes = [
                bpe
                for (rk, _), ops in wm_map.items()
                if rk == r
                for (_, reg), (_, bpe) in ops.items()
                if reg == regime and bpe is not None
            ]
            row.append(f"{bpes[0]:.2f}" if bpes else "-")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # Latency tables per regime
    op_order = ["access", "access_dep", "rank", "rank_dep", "select", "inverse_select"]
    for regime in ("Hot", "Cold"):
        ops = [op for op in op_order if (op, regime) in sdsl_map]
        if not ops:
            continue
        lines += [
            f"#### {regime} (ns, speedup vs `sdsl::wm_int`)",
            "",
            "| Op | `sdsl::wm_int` | " + " | ".join(col_labels) + " |",
            "|---|---:|" + "---:|" * len(cols),
        ]
        for op in ops:
            sdsl_ns = sdsl_map[(op, regime)][0]
            row = [f"`{op}`", f"{sdsl_ns:.1f}"]
            for key in cols:
                entry = wm_map[key].get((op, regime))
                if entry is None:
                    row.append("-")
                else:
                    ns = entry[0]
                    sp = sdsl_ns / ns if ns > 0 else 0.0
                    row.append(f"{ns:.1f} ({sp:.2f}x)")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    return "\n".join(lines)


def find_gbench_compare(explicit: Path | None) -> Path:
    if explicit:
        return explicit
    candidates = [
        *sorted(Path(".").glob("build*/_deps/googlebenchmark-src/tools/compare.py")),
        Path("/tmp/gbench-tools/tools/compare.py"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise SystemExit("ERROR: google/benchmark tools/compare.py not found; pass --gbench-compare <path>")


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge and compare Google Benchmark outputs via upstream compare.py.")
    ap.add_argument("--bench-out", type=Path, help="Directory containing head/ and optional base/")
    ap.add_argument("--base-dir", type=Path, help="Base JSON directory (overrides <bench-out>/base)")
    ap.add_argument("--head-dir", type=Path, help="Head JSON directory (overrides <bench-out>/head)")
    ap.add_argument("--sdsl-dir", type=Path, help="SDSL JSON directory (overrides <bench-out>/sdsl)")
    ap.add_argument("--gbench-compare", type=Path, help="Path to google/benchmark/tools/compare.py")
    ap.add_argument("--base-label", default="base")
    ap.add_argument("--head-label", default="head")
    ap.add_argument("--dataset", default="uniform")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--threshold", type=float, default=5.0, help="Percent change threshold")
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--summary-out", type=Path, help="Markdown summary path (default: <out-dir>/bench_summary.md)")
    ap.add_argument("--append-summary", action="store_true", help="Append to --summary-out with divider if non-empty")
    ap.add_argument("--step-summary", type=Path, help="Optional file to append Markdown summary to")
    ap.add_argument("--fail-on-regression", action="store_true")
    ap.add_argument("--check-only", type=Path, help="Gate on an existing bench_comparison.json and exit")
    args = ap.parse_args()

    if args.check_only:
        diff = json.loads(args.check_only.read_text(encoding="utf-8"))
        regs, _ = find_significant(diff, args.alpha, args.threshold)
        if regs:
            names = ", ".join(r[1] for r in regs)
            print(f"Regressions (p < {args.alpha:g}, >= +{args.threshold:g}%): {names}", file=sys.stderr)
            return 1
        return 0

    head_dir = args.head_dir or (args.bench_out / "head" if args.bench_out else None)
    base_dir = args.base_dir or (args.bench_out / "base" if args.bench_out else None)
    sdsl_dir = args.sdsl_dir or (args.bench_out / "sdsl" if args.bench_out else None)
    if not head_dir or not head_dir.is_dir():
        raise SystemExit(f"ERROR: head directory not found: {head_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    head_json = args.out_dir / "bench_results.json"
    base_json = args.out_dir / "bench_results_base.json"
    sdsl_json = args.out_dir / "bench_results_sdsl.json"
    cmp_json = args.out_dir / "bench_comparison.json"
    cmp_txt = args.out_dir / "bench_compare.txt"
    summary_md = args.summary_out or (args.out_dir / "bench_summary.md")

    def write_md(path: Path, text: str, append: bool) -> None:
        if append and path.is_file() and path.stat().st_size > 0:
            with path.open("a", encoding="utf-8") as f:
                f.write("\n---\n\n" + text)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    if not merge_side(head_dir, head_json):
        raise SystemExit(f"ERROR: no gbench_*.json files under {head_dir}")

    has_sdsl = bool(sdsl_dir and sdsl_dir.is_dir() and merge_side(sdsl_dir, sdsl_json))
    sdsl_md = render_sdsl_section(head_json, sdsl_json) if has_sdsl else ""

    has_base = bool(base_dir and base_dir.is_dir() and merge_side(base_dir, base_json))
    if not has_base:
        ds_suffix = f", `{args.dataset}`" if args.dataset and args.dataset != "uniform" else ""
        md = f"## Benchmark (`{args.head_label}`{ds_suffix})\n\nHead-only run (no base commit).\n"
        if sdsl_md:
            md += "\n" + sdsl_md
        write_md(summary_md, md, args.append_summary)
        if args.step_summary:
            write_md(args.step_summary, md, True)
        return 0

    gbench_compare = find_gbench_compare(args.gbench_compare)
    res = subprocess.run(
        [
            sys.executable,
            str(gbench_compare),
            "--no-color",
            "-a",
            "--alpha",
            str(args.alpha),
            "--dump_to_json",
            str(cmp_json),
            "benchmarks",
            str(base_json),
            str(head_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cmp_txt.write_text(res.stdout, encoding="utf-8")

    diff = json.loads(cmp_json.read_text(encoding="utf-8"))
    md = render_markdown(diff, res.stdout, args.base_label, args.head_label, args.dataset, args.alpha, args.threshold)
    if sdsl_md:
        md += "\n" + sdsl_md
    write_md(summary_md, md, args.append_summary)
    if args.step_summary:
        write_md(args.step_summary, md, True)

    regs, imps = find_significant(diff, args.alpha, args.threshold)
    print(f"Regressions: {len(regs)}, Improvements: {len(imps)} (p < {args.alpha:g}, |delta| >= {args.threshold:g}%)")
    if args.fail_on_regression and regs:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
