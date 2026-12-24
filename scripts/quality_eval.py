#!/usr/bin/env python3
"""Quality comparison of Blood qmd vs Rust qmd on copies of a real index.

Runs search, vsearch, query (hybrid + rerank), get, ls, and status against
isolated copies of the same index/config/models, and reports:

- search/vsearch: identical file lists and ordering, max score difference
- get/ls/status: byte-identical output
- query: MRR@10 and top-1 hits for a labeled set of concept queries, plus
  vsearch candidate parity (so ranking differences come from the reranker)

Usage:
  python3 scripts/quality_eval.py --blood ./qmd --rust ~/.cargo/bin/qmd
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

CASES = [
    ("what is bm25", "entities/36333564-bm25.md"),
    ("reranking in rag pipelines", "concepts/36386535-reranking-in-rag-pipelines.md"),
    ("reciprocal rank fusion", "concepts/36643632-reciprocal-rank-fusion-rrf.md"),
    ("hybrid search", "concepts/38316462-hybrid-search.md"),
    ("hybrid retrieval embeddings bm25", "concepts/30343439-hybrid-retrieval-embeddings--bm25.md"),
    ("mcp server integration", "concepts/61303266-mcp-server-integration.md"),
    ("knowledge graph construction", "concepts/knowledge-graph-construction.md"),
    ("hypothetical document embedding hyde", "concepts/38313331-hypothetical-document-embedding-hyde.md"),
    ("document based chunking", "concepts/37663838-document-based-chunking.md"),
    ("confidence aware reranking", "concepts/32663037-confidence-aware-reranking.md"),
]

GET_DOCS = [
    "concepts/38316462-hybrid-search.md",
    "entities/36333564-bm25.md",
    "concepts/36643632-reciprocal-rank-fusion-rrf.md",
    "concepts/knowledge-graph-construction.md",
]


def setup_side(root, side, src_cache, src_config):
    cache = os.path.join(root, side, "cache", "qmd")
    config = os.path.join(root, side, "config", "qmd")
    os.makedirs(cache, exist_ok=True)
    os.makedirs(config, exist_ok=True)
    shutil.copy2(os.path.join(src_cache, "index.sqlite"), os.path.join(cache, "index.sqlite"))
    for suffix in ("-wal", "-shm"):
        p = os.path.join(src_cache, "index.sqlite" + suffix)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(cache, "index.sqlite" + suffix))
    shutil.copy2(os.path.join(src_config, "index.yml"), os.path.join(config, "index.yml"))
    models = os.path.join(cache, "models")
    if not os.path.exists(models):
        os.symlink(os.path.join(src_cache, "models"), models)
    return cache, config


def run(bin_path, cache, config, args, timeout=180):
    env = dict(os.environ)
    env["XDG_CACHE_HOME"] = os.path.dirname(cache)
    env["XDG_CONFIG_HOME"] = os.path.dirname(config)
    p = subprocess.run([bin_path] + args, capture_output=True, text=True, env=env, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def rank_of(items, target):
    for i, it in enumerate(items):
        if it.get("file") == target:
            return i + 1
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blood", default="./qmd")
    ap.add_argument("--rust", default=os.path.expanduser("~/.cargo/bin/qmd"))
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/qmd"))
    ap.add_argument("--config", default=os.path.expanduser("~/.config/qmd"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    root = tempfile.mkdtemp(prefix="qmd_quality_")
    try:
        bc, bcfg = setup_side(root, "blood", args.cache, args.config)
        rc, rcfg = setup_side(root, "rust", args.cache, args.config)
        lines = []
        lines.append("# qmd quality comparison (Blood vs Rust)\n")

        # search / vsearch parity
        for cmd in ("search", "vsearch"):
            same = 0
            max_diff = 0.0
            for q, _ in CASES:
                _, ob, _ = run(args.blood, bc, bcfg, [cmd, q, "-n", "10", "--json"])
                _, orr, _ = run(args.rust, rc, rcfg, [cmd, q, "-n", "10", "--json"])
                try:
                    jb = json.loads(ob)
                    jr = json.loads(orr)
                except Exception:
                    jb, jr = [], []
                fb = [x.get("file") for x in jb]
                fr = [x.get("file") for x in jr]
                if fb == fr:
                    same += 1
                for a, b in zip(jb, jr):
                    max_diff = max(max_diff, abs(a.get("score", 0.0) - b.get("score", 0.0)))
            lines.append(f"- `{cmd}`: {same}/{len(CASES)} queries identical file order, max score diff {max_diff:.2e}")

        # get / ls / status byte parity
        get_same = 0
        for doc in GET_DOCS:
            _, ob, _ = run(args.blood, bc, bcfg, ["get", doc, "--full"])
            _, orr, _ = run(args.rust, rc, rcfg, ["get", doc, "--full"])
            if ob == orr:
                get_same += 1
        lines.append(f"- `get --full`: {get_same}/{len(GET_DOCS)} documents byte-identical")
        for argv in (["ls"], ["ls", "concepts"], ["status"]):
            _, ob, _ = run(args.blood, bc, bcfg, argv)
            _, orr, _ = run(args.rust, rc, rcfg, argv)
            lines.append(f"- `{' '.join(argv)}`: {'byte-identical' if ob == orr else 'differs'}")

        # query + rerank quality
        rows = []
        for q, target in CASES:
            row = {"query": q, "target": target}
            for side, bin_path, cache, config in (
                ("blood", args.blood, bc, bcfg),
                ("rust", args.rust, rc, rcfg),
            ):
                _, out, _ = run(bin_path, cache, config, ["query", q, "-n", "10", "--json"])
                try:
                    items = json.loads(out)
                except Exception:
                    items = []
                row[side + "_rank"] = rank_of(items, target)
                row[side + "_top1"] = items[0].get("file") if items else None
            _, ob, _ = run(args.blood, bc, bcfg, ["vsearch", q, "-n", "10", "--json"])
            _, orr, _ = run(args.rust, rc, rcfg, ["vsearch", q, "-n", "10", "--json"])
            try:
                row["vsearch_same"] = [x.get("file") for x in json.loads(ob)] == [
                    x.get("file") for x in json.loads(orr)
                ]
            except Exception:
                row["vsearch_same"] = False
            rows.append(row)

        def mrr(key):
            return sum(1.0 / r[key] for r in rows if r[key]) / len(rows)

        def top1(key):
            return sum(1 for r in rows if r[key] == 1)

        lines.append("")
        lines.append("## query (hybrid + rerank) on labeled concept queries\n")
        lines.append("| Query | Target | Blood rank | Rust rank | vsearch candidates same |")
        lines.append("| --- | --- | ---: | ---: | --- |")
        for r in rows:
            lines.append(
                f"| {r['query']} | {r['target']} | {r['blood_rank']} | {r['rust_rank']} | {'yes' if r['vsearch_same'] else 'no'} |"
            )
        lines.append("")
        lines.append(
            f"- Blood MRR@10 {mrr('blood_rank'):.4f}, top-1 {top1('blood_rank')}/{len(rows)}"
        )
        lines.append(
            f"- Rust MRR@10 {mrr('rust_rank'):.4f}, top-1 {top1('rust_rank')}/{len(rows)}"
        )
        lines.append(
            f"- vsearch candidate lists identical: {sum(1 for r in rows if r['vsearch_same'])}/{len(rows)}"
        )
        text = "\n".join(lines) + "\n"
        if args.out:
            with open(args.out, "w") as f:
                f.write(text)
        sys.stdout.write(text)
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
