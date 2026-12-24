#!/usr/bin/env python3
"""Interleaved benchmark suite: pure-Blood qmd vs Rust qmd v1.3.0.

Runs the same corpus and model files through both CLIs and the GGUF engines,
alternating Rust and Blood samples to average out machine contention, and
reports medians. Writes a Markdown table and JSON to --out-dir.
"""

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BLOOD = str(REPO / "qmd")
RUST = os.path.expanduser("~/.cargo/bin/qmd")
RUSTBENCH = os.path.expanduser("~/.capy/work/phase3d/qmdgenref/target/release/rustbench")
MODELS = os.path.expanduser("~/.cache/qmd/models")
CORPUS = os.path.expanduser("~/.capy/work/qmdbench/corpus")
ROOT = Path(os.path.expanduser("~/.capy/work/qmdbench/suite"))


def env_for(tool, root):
    base = root / tool
    env = os.environ.copy()
    env["XDG_CONFIG_HOME"] = str(base / "config")
    env["XDG_CACHE_HOME"] = str(base / "cache")
    env["LLM_CACHE_DIR"] = MODELS
    env["HOME"] = os.path.expanduser("~")
    return env


def run_timed(cmd, env, timeout=900):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    dt = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr[-2000:]}")
    return dt, p.stdout, p.stderr


def fresh_dirs(tool, root):
    base = root / tool
    for sub in ("config", "cache"):
        d = base / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)


def setup_index(tool, root, index, collection="bench"):
    env = env_for(tool, root)
    binp = RUST if tool == "rust" else BLOOD
    run_timed([binp, "--index", index, "add", CORPUS, "--name", collection], env)


def cli_bench(name, args_fn, samples, root, fresh=False, timeout=900):
    """Interleave Rust and Blood runs of one CLI command; return medians."""
    res = {"rust": [], "blood": []}
    for _ in range(samples):
        for tool in ("rust", "blood"):
            if fresh:
                fresh_dirs(tool, root)
            env = env_for(tool, root)
            binp = RUST if tool == "rust" else BLOOD
            dt, _, _ = run_timed([binp] + args_fn(tool), env, timeout=timeout)
            res[tool].append(dt)
    out = {}
    for tool in ("rust", "blood"):
        out[tool] = statistics.median(res[tool])
    out["samples"] = {k: [round(v, 2) for v in res[k]] for k in ("rust", "blood")}
    return out


def run_blood_bench(test_file, out_file, timeout=1200):
    env = os.environ.copy()
    env["PATH"] = os.path.expanduser("~/.blood/bin") + ":" + env.get("PATH", "")
    env["QMD_BENCH"] = "1"
    env["BLOOD_NO_VERDICT_CACHE"] = "1"
    cmd = ["blood", "test", "--release", test_file, "--timeout=1200"]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=timeout)
    dt = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        raise RuntimeError(f"blood bench failed: {test_file}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    text = Path(out_file).read_text() if Path(out_file).exists() else ""
    return dt, text


def run_rust_harness(mode, model, n, max_tokens=300, timeout=1200):
    cmd = [RUSTBENCH, mode, model, str(n)]
    if mode == "generate":
        cmd.append(str(max_tokens))
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    dt = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        raise RuntimeError(f"rustbench failed: {mode}\n{p.stderr[-2000:]}")
    return dt, p.stderr


def parse_embed_blood(text):
    m = re.search(r"par ([0-9.]+) ms", text)
    q = re.search(r"query: seq [0-9.]+ ms, par ([0-9.]+) ms", text)
    return float(m.group(1)) if m else None, float(q.group(1)) if q else None


def parse_embed_rust(err):
    m = re.search(r"per_doc_ms=([0-9.]+)", err)
    q = re.search(r"per_query_ms=([0-9.]+)", err)
    return float(m.group(1)) if m else None, float(q.group(1)) if q else None


def parse_rerank_blood(text):
    m = re.search(r"row-parallel ([0-9.]+) ms", text)
    return float(m.group(1)) if m else None


def parse_rerank_rust(err):
    m = re.search(r"per_run_ms=([0-9.]+)", err)
    return float(m.group(1)) if m else None


def parse_generate_blood(text):
    m = re.search(r"row-parallel ([0-9.]+) ms", text)
    e = re.search(r"end-to-end generate_text_par.*?: ([0-9.]+) ms", text)
    return (float(m.group(1)) if m else None), (float(e.group(1)) if e else None)


def parse_generate_rust(err):
    m = re.search(r"total_ms=([0-9.]+)", err)
    return float(m.group(1)) if m else None


def engine_bench(samples, root):
    results = {}
    embed_model = os.path.join(MODELS, "embeddinggemma-300M-Q8_0.gguf")
    rerank_model = os.path.join(MODELS, "bge-reranker-v2-m3-Q4_K_M.gguf")
    gen_model = os.path.join(MODELS, "qmd-query-expansion-1.7B-q4_k_m.gguf")

    # embed: 512-token doc and short query
    rust_doc, rust_q, blood_doc, blood_q = [], [], [], []
    for _ in range(samples):
        _, err = run_rust_harness("embed", embed_model, 1)
        d, q = parse_embed_rust(err)
        rust_doc.append(d); rust_q.append(q)
        _, text = run_blood_bench("src/bench_embed_tests.blood", "/tmp/qmd_embed_bench.txt")
        d, q = parse_embed_blood(text)
        blood_doc.append(d); blood_q.append(q)
    results["embed_doc_512"] = {"rust": statistics.median(rust_doc), "blood": statistics.median(blood_doc),
                                "rust_samples": rust_doc, "blood_samples": blood_doc}
    results["embed_query"] = {"rust": statistics.median(rust_q), "blood": statistics.median(blood_q),
                              "rust_samples": rust_q, "blood_samples": blood_q}

    # rerank: 20 candidates
    rust_r, blood_r = [], []
    for _ in range(samples):
        _, err = run_rust_harness("rerank", rerank_model, 1)
        rust_r.append(parse_rerank_rust(err))
        _, text = run_blood_bench("src/bench_rerank_tests.blood", "/tmp/qmd_rerank_bench.txt")
        blood_r.append(parse_rerank_blood(text))
    results["rerank_20"] = {"rust": statistics.median(rust_r), "blood": statistics.median(blood_r),
                            "rust_samples": rust_r, "blood_samples": blood_r}

    # generate: 300 tokens
    rust_g, blood_g, blood_e2e = [], [], []
    for _ in range(samples):
        _, err = run_rust_harness("generate", gen_model, 1, 300)
        rust_g.append(parse_generate_rust(err))
        _, text = run_blood_bench("src/bench_generate_tests.blood", "/tmp/qmd_generate_bench.txt")
        g, e = parse_generate_blood(text)
        blood_g.append(g); blood_e2e.append(e)
    results["generate_300"] = {"rust": statistics.median(rust_g), "blood": statistics.median(blood_g),
                               "rust_samples": rust_g, "blood_samples": blood_g}
    results["generate_300_e2e"] = {"rust": None, "blood": statistics.median(blood_e2e),
                                   "blood_samples": blood_e2e}
    return results


def fmt_row(name, r, b, unit="ms"):
    if r is None or b is None:
        return f"| {name} | {r if r is not None else 'n/a'} | {b if b is not None else 'n/a'} | n/a | n/a |"
    ratio = b / r
    winner = "Blood" if ratio < 1.0 else "Rust"
    return f"| {name} | {r:.2f} | {b:.2f} | {ratio:.2f}x | {winner} |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=5, help="CLI samples per tool")
    ap.add_argument("--engine-samples", type=int, default=2, help="engine samples per tool")
    ap.add_argument("--skip-engine", action="store_true")
    ap.add_argument("--skip-embed-cli", action="store_true")
    ap.add_argument("--out-dir", default=str(ROOT))
    args = ap.parse_args()

    root = Path(args.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    results = {}

    # --- CLI setup: fresh index with 200 docs for each tool ---
    for tool in ("rust", "blood"):
        fresh_dirs(tool, root)
        setup_index(tool, root, "bench")

    # --- CLI benchmarks ---
    cli = {}
    cli["startup"] = cli_bench("startup", lambda t: ["--version"], args.samples, root)
    cli["status"] = cli_bench("status", lambda t: ["--index", "bench", "status"], args.samples, root)
    cli["get"] = cli_bench("get", lambda t: ["--index", "bench", "get", "bench/doc000.md"], args.samples, root)
    cli["ls"] = cli_bench("ls", lambda t: ["--index", "bench", "ls"], args.samples, root)
    cli["search"] = cli_bench("search", lambda t: ["--index", "bench", "search", "hybrid retrieval"], args.samples, root)
    cli["add_200"] = cli_bench("add_200", lambda t: ["--index", "bench", "add", CORPUS, "--name", "bench"],
                               args.samples, root, fresh=True)
    cli["update_noop"] = cli_bench("update_noop", lambda t: ["--index", "bench", "update"], args.samples, root)
    cli["index_noop"] = cli_bench("index_noop", lambda t: ["--index", "bench", "index"], args.samples, root)
    results["cli"] = cli

    # --- embed + vector/hybrid search on a fresh index ---
    if not args.skip_embed_cli:
        embed_res = {"rust": [], "blood": []}
        for _ in range(1):
            for tool in ("rust", "blood"):
                fresh_dirs(tool, root)
                setup_index(tool, root, "emb")
                env = env_for(tool, root)
                binp = RUST if tool == "rust" else BLOOD
                dt, _, _ = run_timed([binp, "--index", "emb", "embed"], env, timeout=1800)
                embed_res[tool].append(dt)
        cli["embed_200"] = {"rust": statistics.median(embed_res["rust"]),
                            "blood": statistics.median(embed_res["blood"]),
                            "samples": embed_res}
        # vsearch and query on the embedded index
        cli["vsearch"] = cli_bench("vsearch", lambda t: ["--index", "emb", "vsearch", "hybrid retrieval"],
                                   args.samples, root, timeout=600)
        cli["query"] = cli_bench("query", lambda t: ["--index", "emb", "query", "hybrid retrieval"],
                                 args.samples, root, timeout=900)

    # --- engine benchmarks ---
    if not args.skip_engine:
        results["engine"] = engine_bench(args.engine_samples, root)

    # --- write outputs ---
    (root / "results.json").write_text(json.dumps(results, indent=2))
    lines = ["# bloody-qmd vs Rust qmd v1.3.0 (interleaved medians)", ""]
    lines.append("## CLI (ms)")
    lines.append("| Benchmark | Rust | Blood | Blood/Rust | Winner |")
    lines.append("|---|---:|---:|---:|---|")
    for k, v in cli.items():
        lines.append(fmt_row(k, v["rust"], v["blood"]))
    if "engine" in results:
        lines.append("")
        lines.append("## GGUF engine (ms)")
        lines.append("| Benchmark | Rust (llama.cpp Metal) | Blood (pure CPU) | Blood/Rust | Winner |")
        lines.append("|---|---:|---:|---:|---|")
        for k, v in results["engine"].items():
            lines.append(fmt_row(k, v["rust"], v["blood"]))
    md = "\n".join(lines) + "\n"
    (root / "results.md").write_text(md)
    print(md)
    print(f"wrote {root / 'results.md'} and {root / 'results.json'}")


if __name__ == "__main__":
    main()
