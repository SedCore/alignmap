"""Command line: ``alignmap fetch | fetch-forum | download | run | compare | robustness | themes | replot | demo``."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

from .ard import DEFAULT_SOURCES, KNOWN_SOURCES, download_ard
from .corpus import build_corpus, collect_inputs, iter_records, write_jsonl
from .compare import compare_arms, compare_arms_seeds, write_compare
from .fetch import TERM_SETS, fetch_years
from .forum import FORUMS, fetch_forums
from .pipeline import RunConfig, run_pipeline
from .presets import PRESETS, apply_preset
from .robust import load_themes, robustness, theme_changes, theme_markdown, theme_table, write_robustness
from .toy import make_composition_toy, make_toy_records
from .trends import parse_year_range


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _add_run_options(p: argparse.ArgumentParser) -> None:
    """Every flag defaults to None so that a flag given on the command line overrides a preset."""
    p.add_argument("--preset", choices=list(PRESETS), help="start from a named configuration")
    p.add_argument("--sources", nargs="+", help="keep only these `source` values (e.g. alignmentforum arxiv)")
    p.add_argument("--drop-tags", nargs="+",
                   help="leave out posts carrying any of these community tags (e.g. Newsletters)")
    p.add_argument("--embedder", choices=["tfidf", "sbert"])
    p.add_argument("--sbert-model", help="sentence-transformers model for --embedder sbert")
    p.add_argument("--max-seq-length", type=int, help="truncate inputs to this many tokens (sbert)")
    p.add_argument("--dims", type=int, help="LSA dimensions for the tfidf embedder")
    p.add_argument("--reducer", choices=["none", "umap"])
    p.add_argument("--umap-components", type=int)
    p.add_argument("--umap-neighbors", type=int)
    p.add_argument("--clusterer", choices=["kmeans", "hdbscan"])
    p.add_argument("--k", help="k-means clusters, or 'auto' to pick by silhouette over --k-range")
    p.add_argument("--k-range", nargs=3, type=int, metavar=("START", "STOP", "STEP"))
    p.add_argument("--min-cluster-size", type=float, help="HDBSCAN; < 1 is a fraction of the documents")
    p.add_argument("--baseline", help="baseline years, e.g. 2021-2022")
    p.add_argument("--recent", help="recent years, e.g. 2025-2026")
    p.add_argument("--min-group-docs", type=int, help="min papers per source group and period for the adjustment")
    p.add_argument("--seed", type=int)
    p.add_argument("--n-boot", type=int)
    p.add_argument("--tag-top", type=int, help="number of community tags used as reference labels")
    p.add_argument("--tag-exclude", nargs="+", help="tags to ignore as too generic (replaces the default list)")
    p.add_argument("--llm-labels", action="store_true",
                   help="name clusters with Claude (needs alignmap[llm] and ANTHROPIC_API_KEY)")
    p.add_argument("--llm-model")
    p.add_argument("--cache-dir", help="cache embeddings here so several runs can share them")


def _config(args, **forced) -> RunConfig:
    cfg = RunConfig()
    if getattr(args, "preset", None):
        cfg = apply_preset(cfg, args.preset)
    updates: dict = {}
    for name in ("embedder", "sbert_model", "max_seq_length", "dims", "reducer", "umap_components",
                 "umap_neighbors", "clusterer", "min_cluster_size", "min_group_docs", "seed", "n_boot",
                 "tag_top", "llm_model"):
        value = getattr(args, name, None)
        if value is not None:
            updates[name] = value
    if getattr(args, "k", None) is not None:
        updates["k"] = None if str(args.k).lower() == "auto" else int(args.k)
    if getattr(args, "k_range", None):
        updates["k_range"] = tuple(args.k_range)
    if getattr(args, "baseline", None):
        updates["baseline"] = parse_year_range(args.baseline)
    if getattr(args, "recent", None):
        updates["recent"] = parse_year_range(args.recent)
    if getattr(args, "sources", None):
        updates["sources"] = tuple(args.sources)
    if getattr(args, "tag_exclude", None):
        updates["tag_exclude"] = tuple(args.tag_exclude)
    if getattr(args, "drop_tags", None):
        updates["drop_tags"] = tuple(args.drop_tags)
    if getattr(args, "llm_labels", False):
        updates["llm_labels"] = True
    return replace(cfg, **updates, **forced)


def _cmd_fetch(args) -> int:
    lo, hi = parse_year_range(args.years)
    if args.terms_file:
        terms = [t.strip() for t in Path(args.terms_file).read_text(encoding="utf-8").splitlines() if t.strip()]
    else:
        terms = TERM_SETS[args.terms]
    paths = fetch_years(
        range(lo, hi + 1), args.out, terms,
        max_per_year=args.max_per_year, refresh=args.refresh, delay=args.delay, page_size=args.page_size,
        terms_per_query=args.terms_per_query,
    )
    print(f"\nDone. {len(paths)} files in {args.out}. Next: alignmap run --input {args.out}")
    return 0


def _cmd_fetch_forum(args) -> int:
    paths = fetch_forums(
        args.sources, parse_year_range(args.years), args.out,
        refresh=args.refresh, paging=args.paging, page_size=args.page_size, delay=args.delay,
        all_posts=args.all_posts, max_text_chars=args.max_text_chars,
    )
    print(f"\nDone. {len(paths)} files in {args.out}. Next: alignmap run --input {args.out}")
    return 0


def _cmd_download(args) -> int:
    paths = download_ard(args.sources, args.out, refresh=args.refresh)
    print(f"\nDone. {len(paths)} files in {args.out}. Next: alignmap run --input {args.out}")
    return 0


def _provenance(files) -> dict:
    return {"inputs": [{"path": str(f), "sha256": _sha256(f)} for f in files]}


def _cmd_run(args) -> int:
    files = collect_inputs(args.input)
    cfg = _config(args)
    result = run_pipeline(
        iter_records(files), args.out, cfg, provenance=_provenance(files), cache_dir=args.cache_dir
    )
    n_clusters = result["summary"]["n_clusters"]
    print(f"Wrote {Path(args.out) / 'report.md'}  ({len(result['df']):,} papers, {n_clusters} clusters)")
    return 0


def _cmd_compare(args) -> int:
    files = collect_inputs(args.input)
    base = _config(args)
    if args.configs:
        spec = json.loads(Path(args.configs).read_text(encoding="utf-8"))
        arms = {name: replace(base, **over) for name, over in spec.items()}
    else:
        arms = {name: apply_preset(base, name) for name in args.presets}
    df, stats = build_corpus(
        iter_records(files), sources=base.sources, min_chars=base.min_chars, max_chars=base.max_chars,
        drop_tags=base.drop_tags,
    )
    if args.seeds:
        table, used = compare_arms_seeds(df, arms, args.seeds, cache_dir=args.cache_dir, n_rounds=args.stability_rounds)
    else:
        table, used = compare_arms(df, arms, cache_dir=args.cache_dir, n_rounds=args.stability_rounds)
    out = Path(args.out)
    write_compare(table, used, out / "compare.md", n_docs=len(df), sources=stats["by_source"])
    print(f"Wrote {out / 'compare.md'}")
    return 0


def _cmd_robustness(args) -> int:
    files = collect_inputs(args.input)
    cfg = _config(args)
    df, stats = build_corpus(
        iter_records(files), sources=cfg.sources, min_chars=cfg.min_chars, max_chars=cfg.max_chars,
        drop_tags=cfg.drop_tags,
    )
    themes = load_themes(args.themes) if args.themes else None
    print(f"{len(df):,} papers; reclustering with seeds {args.seeds}")
    res = robustness(df, cfg, args.seeds, cache_dir=args.cache_dir)
    path = write_robustness(res, args.out, df, cfg, themes=themes)
    print(f"Wrote {path}")
    return 0


def _cmd_themes(args) -> int:
    import pandas as pd

    labels = pd.read_csv(args.labels)
    themes = load_themes(args.themes)
    tt = theme_table(labels, themes, parse_year_range(args.baseline), parse_year_range(args.recent))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tt.to_csv(out / "themes.csv", index=False)
    theme_changes(tt).to_csv(out / "theme_changes.csv", index=False)
    (out / "themes.md").write_text("\n".join(["# Themes", ""] + theme_markdown(tt, themes)), encoding="utf-8")
    print(f"Wrote {out / 'themes.md'}")
    return 0


def _cmd_replot(args) -> int:
    from .report import figure_font, replot

    print(f"Font: {figure_font()}")
    for run_dir in args.runs:
        for path in replot(run_dir):
            print(f"Wrote {path}")
    return 0


def _cmd_demo(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = (
        make_composition_toy(seed=args.seed or 0) if args.kind == "composition" else make_toy_records(seed=args.seed or 0)
    )
    write_jsonl(records, out / "toy_corpus.jsonl")
    cfg = _config(args, k=4, n_boot=2000)
    run_pipeline(records, out, cfg, provenance={"inputs": ["synthetic (alignmap.toy)"]})
    print(f"Synthetic demo written to {out / 'report.md'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="alignmap", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fetch", help="download alignment-related papers from the arXiv API")
    f.add_argument("--years", default="2021-2026", help="e.g. 2021-2026")
    f.add_argument("--terms", choices=list(TERM_SETS), default="core",
                   help="core: 13 pre-2023 phrases; broad: core + 23 more pre-2023 phrases; extended: core + post-2022 vocabulary")
    f.add_argument("--terms-file", help="text file with one search phrase per line (overrides --terms)")
    f.add_argument("--max-per-year", type=int, default=3000)
    f.add_argument("--delay", type=float, default=3.1, help="seconds between requests (arXiv asks for >= 3)")
    f.add_argument("--page-size", type=int, default=100,
                   help="papers per request (arXiv allows up to 2000); larger pages mean fewer requests")
    f.add_argument("--terms-per-query", type=int, default=None,
                   help="split the terms into several lighter queries of at most this many terms, merged "
                        "without duplicates (default: all terms in one query)")
    f.add_argument("--refresh", action="store_true", help="ignore cached years")
    f.add_argument("--out", default="data/raw")
    f.set_defaults(func=_cmd_fetch)

    fo = sub.add_parser(
        "fetch-forum", help="download recent posts from LessWrong, the Alignment Forum and the EA Forum"
    )
    fo.add_argument("--sources", nargs="+", default=list(FORUMS), choices=list(FORUMS))
    fo.add_argument("--years", default="2021-2026", help="e.g. 2021-2026")
    fo.add_argument("--paging", choices=["auto", "before", "offset"], default="auto",
                    help="how to walk back through the posts; auto tests which one the server honours")
    fo.add_argument("--page-size", type=int, default=50)
    fo.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    fo.add_argument("--all-posts", action="store_true",
                    help="keep posts that are not about AI too (by default LessWrong and EA Forum posts are "
                         "kept only if their tags or title mention AI)")
    fo.add_argument("--max-text-chars", type=int, default=15000, help="characters of each post to keep")
    fo.add_argument("--refresh", action="store_true", help="fetch again even if the file exists")
    fo.add_argument("--out", default="data/forums")
    fo.set_defaults(func=_cmd_fetch_forum)

    d = sub.add_parser("download", help="download the AI Alignment Research Dataset (one JSONL per source)")
    d.add_argument("--sources", nargs="+", default=list(DEFAULT_SOURCES), choices=list(KNOWN_SOURCES))
    d.add_argument("--out", default="data/ard")
    d.add_argument("--refresh", action="store_true")
    d.set_defaults(func=_cmd_download)

    r = sub.add_parser("run", help="cluster a corpus and report subfield shifts")
    r.add_argument("--input", nargs="+", required=True, help="JSONL files, directories or glob patterns")
    r.add_argument("--out", default="results/run")
    _add_run_options(r)
    r.set_defaults(func=_cmd_run)

    c = sub.add_parser("compare", help="compare methods on the same corpus, scored against community tags")
    c.add_argument("--input", nargs="+", required=True)
    c.add_argument("--out", default="results/compare")
    c.add_argument("--presets", nargs="+", choices=list(PRESETS), default=["lsa-baseline", "2022-style", "modern-fast"])
    c.add_argument("--configs", help="JSON file {arm name: {RunConfig overrides}} instead of --presets")
    c.add_argument("--stability-rounds", type=int, default=3)
    c.add_argument("--seeds", nargs="+", type=int, help="run every arm with each of these seeds and report mean ± sd")
    _add_run_options(c)
    c.set_defaults(func=_cmd_compare)

    rb = sub.add_parser("robustness", help="rerun the clustering with several seeds and check which shifts hold")
    rb.add_argument("--input", nargs="+", required=True)
    rb.add_argument("--out", default="results/robustness")
    rb.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4],
                    help="the first seed is the reference (use the run's own seed so cluster ids match its report)")
    rb.add_argument("--themes", help="JSON file {theme: [reference cluster ids, e.g. \"C14\"]} to report theme shares")
    _add_run_options(rb)
    rb.set_defaults(func=_cmd_robustness)

    th = sub.add_parser("themes", help="theme shares per source group and period from a robustness run's labels")
    th.add_argument("--labels", required=True, help="labels_by_seed.csv written by `alignmap robustness`")
    th.add_argument("--themes", required=True, help="JSON file {theme: [reference cluster ids]}")
    th.add_argument("--baseline", default="2021-2022")
    th.add_argument("--recent", default="2025-2026")
    th.add_argument("--out", default="results/themes")
    th.set_defaults(func=_cmd_themes)

    rp = sub.add_parser("replot", help="redraw the figures of finished runs from their saved tables (no recomputation)")
    rp.add_argument("runs", nargs="+", help="run folders written by `alignmap run` (with run.json and the CSV tables)")
    rp.set_defaults(func=_cmd_replot)

    m = sub.add_parser("demo", help="run the full pipeline on a synthetic corpus (offline)")
    m.add_argument("--out", default="results/demo")
    m.add_argument("--kind", choices=["composition", "trend"], default="composition",
                   help="'composition': venue mix drifts while topics inside each venue barely change")
    _add_run_options(m)
    m.set_defaults(func=_cmd_demo)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, RuntimeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
