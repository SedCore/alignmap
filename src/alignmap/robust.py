"""Do the findings survive a different random seed?

UMAP and k-means are randomised, so one run is one draw. This module reruns the reduction and the
clustering with several seeds on the *same* embeddings (they are deterministic for sentence
transformers and cached on disk), lines every run's clusters up with the reference run (the first seed),
and reports, for each reference cluster, the spread of its source-adjusted change in share.

Lining clusters up: two runs number their clusters arbitrarily, so each run's clusters are matched to
the reference clusters by maximum document overlap (the Hungarian algorithm on the contingency table).
The Jaccard overlap of each matched pair is reported: a cluster whose match is weak in some seeds is a
less stable object, whatever its shift says.

Themes: a claim such as "theoretical work fell" concerns a *group* of clusters. ``theme_table`` takes a
mapping theme -> reference cluster ids and reports the theme's share within each source group and
period, for every seed. Because every seed's labels are mapped onto the reference ids, the same theme
definition applies to all of them.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from .cluster import cluster_reduced, ctfidf_keywords, reduce, select_k
from .corpus import docs_for_embedding
from .embed import embed
from .evaluate import agreement
from .pipeline import RunConfig, _renumber, tag_truth
from .trends import period_label, shift_table, shift_table_adjusted, usable_groups


def match_to_reference(ref: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, dict[int, float]]:
    """Relabel ``other`` so that its clusters carry the ids of the reference clusters they overlap most.

    Matching is one-to-one (Hungarian algorithm on the overlap counts). Noise (-1) stays -1; clusters of
    ``other`` left without a partner (possible with HDBSCAN, whose number of clusters varies) get new ids
    after the reference's largest. Returns the relabelled array and, for each reference cluster, the
    Jaccard overlap with its partner (0 if it has none).
    """
    ref = np.asarray(ref)
    other = np.asarray(other)
    r_ids = np.unique(ref[ref >= 0])
    o_ids = np.unique(other[other >= 0])
    C = np.array([[np.sum((ref == i) & (other == j)) for j in o_ids] for i in r_ids], dtype=float)
    rows, cols = linear_sum_assignment(-C) if C.size else (np.array([], int), np.array([], int))
    mapping = {int(o_ids[c]): int(r_ids[r]) for r, c in zip(rows, cols)}
    next_id = int(r_ids.max()) + 1 if len(r_ids) else 0
    for j in o_ids:
        if int(j) not in mapping:
            mapping[int(j)] = next_id
            next_id += 1
    out = np.array([mapping.get(int(x), -1) if x >= 0 else -1 for x in other])
    jaccard = {}
    for i in r_ids:
        a, b = ref == i, out == i
        union = np.sum(a | b)
        jaccard[int(i)] = float(np.sum(a & b) / union) if union else 0.0
    return out, jaccard


def _shift(df: pd.DataFrame, cfg: RunConfig, adjusted: bool, seed: int) -> pd.DataFrame:
    if adjusted:
        return shift_table_adjusted(df, cfg.baseline, cfg.recent, min_docs=cfg.min_group_docs, n_boot=cfg.n_boot, seed=seed)
    return shift_table(df, cfg.baseline, cfg.recent, n_boot=cfg.n_boot, seed=seed)


def robustness(df: pd.DataFrame, cfg: RunConfig, seeds: list[int], *, cache_dir=None, log=print) -> dict:
    """Recluster with every seed and line the runs up with the first one. ``df`` comes from build_corpus."""
    if len(seeds) < 2:
        raise ValueError("Give at least two seeds")
    Z = embed(
        docs_for_embedding(df, cfg.doc_format), cfg.embedder, dims=cfg.dims, seed=cfg.seed,
        sbert_model=cfg.sbert_model, max_seq_length=cfg.max_seq_length, doc_prefix=cfg.doc_prefix,
        cache_dir=cache_dir,
    )
    spec = cfg.spec()
    adjusted = len(usable_groups(df, cfg.baseline, cfg.recent, min_docs=cfg.min_group_docs)) >= 2
    truth, used_tags = tag_truth(df, cfg)

    ref = None
    runs = []
    for s in seeds:
        log(f"  seed {s}: {spec.describe()}")
        X = reduce(Z, spec, s)
        if spec.clusterer == "kmeans" and spec.k is None:  # resolve k once, on the reference seed
            start, stop, step = cfg.k_range
            k, _ = select_k(X, range(start, stop + 1, step), seed=s)
            spec = replace(spec, k=k)
        raw = cluster_reduced(X, spec, s)
        if not (raw >= 0).any():
            raise ValueError(f"Seed {s} found no clusters")
        labels = _renumber(raw)
        if ref is None:
            ref, mapped, jac = labels, labels, {int(c): 1.0 for c in np.unique(labels[labels >= 0])}
        else:
            mapped, jac = match_to_reference(ref, labels)
        both = (ref >= 0) & (mapped >= 0)
        run = {
            "seed": s,
            "labels": mapped,
            "jaccard": jac,
            "ari_vs_reference": float(adjusted_rand_score(ref[both], mapped[both])) if both.any() else float("nan"),
            "noise_fraction": float((mapped < 0).mean()),
            "shift": _shift(df.assign(cluster=mapped), cfg, adjusted, cfg.seed),
        }
        if truth is not None:
            run["tags_ami"] = agreement(mapped, truth)["ami"]
        runs.append(run)

    ref_ids = [int(c) for c in np.unique(ref[ref >= 0])]
    keywords = ctfidf_keywords(df["doc"].tolist(), ref, top_n=cfg.top_keywords)
    summary = summarise(runs, ref_ids, keywords)
    return {"runs": runs, "summary": summary, "spec": spec, "adjusted": adjusted, "used_tags": used_tags,
            "seeds": list(seeds), "reference": ref}


def summarise(runs: list[dict], ref_ids: list[int], keywords: dict) -> pd.DataFrame:
    """One row per reference cluster: the reference shift and its spread over the seeds."""
    rows = []
    reference = runs[0]["shift"].set_index("cluster")
    for c in ref_ids:
        vals, sig_same, jacs = [], 0, []
        ref_row = reference.loc[c]
        direction = np.sign(ref_row["log2_ratio"])
        for run in runs:
            tab = run["shift"].set_index("cluster")
            if c not in tab.index:
                continue
            r = tab.loc[c]
            vals.append(float(r["log2_ratio"]))
            sig_same += bool(r["significant"]) and np.sign(r["log2_ratio"]) == direction
            jacs.append(run["jaccard"].get(c, 0.0))
        rows.append({
            "cluster": c,
            "label": f"C{c:02d} · " + (", ".join(keywords.get(c, [])[:3]) or "unlabelled"),
            "share_baseline": float(ref_row["share_baseline"]),
            "share_recent": float(ref_row["share_recent"]),
            "log2_reference": float(ref_row["log2_ratio"]),
            "significant_reference": bool(ref_row["significant"]),
            "log2_mean": float(np.mean(vals)),
            "log2_min": float(np.min(vals)),
            "log2_max": float(np.max(vals)),
            "seeds_significant_same_direction": int(sig_same),
            "n_seeds": len(runs),
            "match_jaccard_mean": float(np.mean(jacs[1:])) if len(jacs) > 1 else float("nan"),
            "match_jaccard_min": float(np.min(jacs[1:])) if len(jacs) > 1 else float("nan"),
        })
    return pd.DataFrame(rows).sort_values("log2_reference", ascending=False).reset_index(drop=True)


def labels_frame(df: pd.DataFrame, runs: list[dict]) -> pd.DataFrame:
    """Every seed's labels (mapped onto the reference ids), one column per seed, for later theme analysis."""
    out = df[["id", "source", "group", "year"]].copy()
    for run in runs:
        out[f"seed_{run['seed']}"] = run["labels"]
    return out


def parse_themes(spec: dict) -> dict[str, list[int]]:
    """{"theory": ["C14", 19], ...} -> {"theory": [14, 19]}; accepts ids or "Cnn" labels."""
    out = {}
    for name, ids in spec.items():
        clean = []
        for x in ids:
            text = str(x).strip().upper()
            clean.append(int(text[1:] if text.startswith("C") else text))
        if not clean:
            raise ValueError(f"Theme {name!r} has no clusters")
        out[str(name)] = clean
    taken = [c for ids in out.values() for c in ids]
    if len(taken) != len(set(taken)):
        raise ValueError("A cluster is listed in more than one theme")
    return out


def theme_table(labels: pd.DataFrame, themes: dict[str, list[int]], baseline, recent,
                *, groups: list[str] | None = None) -> pd.DataFrame:
    """Share of each theme within each source group and period, for every seed (long format).

    Columns: theme, group, period, seed, n, total, share. Noise counts in the total (it is part of the
    group's papers) but in no theme.
    """
    seed_cols = [c for c in labels.columns if c.startswith("seed_")]
    groups = groups if groups is not None else sorted(labels["group"].unique())
    rows = []
    for g in groups:
        for lo, hi in (baseline, recent):
            cell = labels[(labels["group"] == g) & labels["year"].between(lo, hi)]
            total = len(cell)
            for col in seed_cols:
                for name, ids in themes.items():
                    n = int(cell[col].isin(ids).sum())
                    rows.append({"theme": name, "group": g, "period": period_label(lo, hi), "seed": int(col[5:]),
                                 "n": n, "total": total, "share": n / total if total else float("nan")})
    return pd.DataFrame(rows)


def theme_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Mean, min and max share over the seeds, per theme, group and period."""
    agg = table.groupby(["theme", "group", "period"], sort=False)["share"].agg(["mean", "min", "max"]).reset_index()
    return agg


def theme_changes(table: pd.DataFrame, *, n_boot: int = 20000, alpha: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Change in each theme's share (recent minus baseline) within each source group.

    Two sources of uncertainty are reported separately:
    * sampling of papers, for the reference seed: a bootstrap interval for the difference in shares
      (each period's papers resampled with replacement; membership is binary, so the resample is
      binomial), Bonferroni-adjusted over all theme x group cells;
    * randomness of the method: the smallest and largest difference over the seeds.
    ``holds`` is True when the interval excludes zero and every seed gives a difference of the same sign.
    """
    periods = list(dict.fromkeys(table["period"]))
    if len(periods) != 2:
        raise ValueError("theme_changes needs exactly two periods (baseline and recent)")
    base, recent = periods
    ref_seed = int(table["seed"].iloc[0])
    cells = list(table.groupby(["theme", "group"], sort=False))
    level = alpha / max(1, len(cells))
    rng = np.random.default_rng(seed)
    rows = []
    for (theme, group), sub in cells:
        wide = sub.pivot(index="seed", columns="period", values="share")
        diffs = (wide[recent] - wide[base]).dropna()
        ref = sub[sub["seed"] == ref_seed].set_index("period")
        n_b, n_r = int(ref.at[base, "total"]), int(ref.at[recent, "total"])
        p_b, p_r = ref.at[base, "share"], ref.at[recent, "share"]
        if n_b and n_r:
            boot = rng.binomial(n_r, p_r, n_boot) / n_r - rng.binomial(n_b, p_b, n_boot) / n_b
            lo, hi = np.quantile(boot, [level / 2, 1 - level / 2])
        else:
            lo = hi = float("nan")
        d = p_r - p_b
        same_sign = len(diffs) > 0 and (bool((diffs > 0).all()) or bool((diffs < 0).all()))
        rows.append({
            "theme": theme, "group": group, "n_baseline": n_b, "n_recent": n_r,
            "share_baseline": p_b, "share_recent": p_r, "change": d, "ci_low": lo, "ci_high": hi,
            "change_seed_min": diffs.min() if len(diffs) else float("nan"),
            "change_seed_max": diffs.max() if len(diffs) else float("nan"),
            "holds": bool((lo > 0 or hi < 0) and same_sign and np.sign(d) == np.sign(diffs.iloc[0])),
            "interval_level": 1 - level,
        })
    return pd.DataFrame(rows)


# --- writing ---------------------------------------------------------------------------------------


def _pct(x: float) -> str:
    return "—" if pd.isna(x) else f"{100 * x:.1f}%"


def write_robustness(res: dict, out_dir, df: pd.DataFrame, cfg: RunConfig, themes: dict[str, list[int]] | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = res["summary"]
    summary.to_csv(out_dir / "robustness.csv", index=False)
    labels = labels_frame(df, res["runs"])
    labels.to_csv(out_dir / "labels_by_seed.csv", index=False)
    per_seed = pd.DataFrame([{k: v for k, v in r.items() if k not in ("labels", "jaccard", "shift")} for r in res["runs"]])
    per_seed.to_csv(out_dir / "seeds.csv", index=False)

    n = len(res["seeds"])
    lines = [
        f"# Robustness to the random seed ({n} seeds)", "",
        f"Clustering: {res['spec'].describe()} on {cfg.sbert_model if cfg.embedder == 'sbert' else 'TF-IDF + LSA'} "
        f"embeddings (embeddings fixed; the reduction and the clustering are re-seeded). Seeds: "
        f"{', '.join(str(s) for s in res['seeds'])}; the first is the reference. "
        f"Baseline {period_label(*cfg.baseline)}, recent {period_label(*cfg.recent)}; "
        + ("source-adjusted shifts." if res["adjusted"] else "pooled shifts (fewer than two usable source groups)."),
        "",
        f"Agreement of each run with the reference (adjusted Rand index): "
        + ", ".join(f"seed {r['seed']}: {r['ari_vs_reference']:.2f}" for r in res["runs"][1:]) + ".",
    ]
    if "tags_ami" in per_seed.columns:
        ami = per_seed["tags_ami"]
        lines.append(f"Agreement with community tags (AMI): mean {ami.mean():.3f}, range {ami.min():.3f}–{ami.max():.3f}.")
    lines += [
        "",
        "| Cluster (reference run) | Share before → after | log₂ ratio, reference | log₂ ratio over seeds: mean [min, max] "
        "| Significant, same direction | Match with reference (Jaccard, mean / min) |",
        "|---|---|---:|---|---:|---|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['label']} | {_pct(r['share_baseline'])} → {_pct(r['share_recent'])} | {r['log2_reference']:+.2f}"
            f"{' ✓' if r['significant_reference'] else ''} | {r['log2_mean']:+.2f} [{r['log2_min']:+.2f}, {r['log2_max']:+.2f}] "
            f"| {r['seeds_significant_same_direction']}/{r['n_seeds']} | {r['match_jaccard_mean']:.2f} / {r['match_jaccard_min']:.2f} |"
        )
    lines += [
        "",
        "**How to read this.** Every seed's clusters are matched one-to-one to the reference clusters by document "
        "overlap. A finding is robust when its shift keeps the same sign and stays significant across seeds and the "
        "matched clusters overlap well (Jaccard close to 1). A low Jaccard means the cluster itself moves between "
        "runs: read its shift as a property of that particular partition, not of a stable topic. Intervals within "
        "each run reflect the sampling of papers; the spread across seeds reflects the randomness of the method.",
        "",
    ]
    if themes:
        tt = theme_table(labels, themes, cfg.baseline, cfg.recent)
        tt.to_csv(out_dir / "themes.csv", index=False)
        theme_changes(tt).to_csv(out_dir / "theme_changes.csv", index=False)
        lines += theme_markdown(tt, themes)
    path = out_dir / "robustness.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def theme_markdown(tt: pd.DataFrame, themes: dict[str, list[int]]) -> list[str]:
    summ = theme_summary(tt)
    periods = list(dict.fromkeys(tt["period"]))
    lines = ["## Themes (groups of reference clusters)", ""]
    lines += [f"- **{name}**: " + ", ".join(f"C{c:02d}" for c in ids) for name, ids in themes.items()]
    lines += ["", "Share of each source group's papers, mean over seeds [min, max]:", ""]
    header = "| Theme | Group | " + " | ".join(periods) + " |"
    lines += [header, "|---|---|" + "---:|" * len(periods)]
    for (theme, group), sub in summ.groupby(["theme", "group"], sort=False):
        cells = []
        for p in periods:
            row = sub[sub["period"] == p]
            cells.append("—" if row.empty else f"{_pct(row['mean'].iloc[0])} [{_pct(row['min'].iloc[0])}, {_pct(row['max'].iloc[0])}]")
        lines.append(f"| {theme} | {group} | " + " | ".join(cells) + " |")
    lines.append("")
    if len(periods) == 2:
        ch = theme_changes(tt)
        pp = lambda x: "—" if pd.isna(x) else f"{100 * x:+.1f}"  # noqa: E731
        level = ch["interval_level"].iloc[0] if len(ch) else 0.95
        lines += [
            f"Change in share, {periods[1]} minus {periods[0]}, in percentage points. Interval: sampling of papers "
            f"for the reference seed ({100 * level:.2f}% bootstrap interval, i.e. 95% Bonferroni-adjusted over the "
            f"{len(ch)} cells). Seeds: smallest and largest change over the seeds. *Holds* when the interval excludes "
            "zero and every seed agrees on the sign.",
            "",
            "| Theme | Group | Papers (before → after) | Change [interval] | Seeds [min, max] | Holds |",
            "|---|---|---:|---|---|:---:|",
        ]
        for _, r in ch.iterrows():
            lines.append(
                f"| {r['theme']} | {r['group']} | {r['n_baseline']:,} → {r['n_recent']:,} | {pp(r['change'])} "
                f"[{pp(r['ci_low'])}, {pp(r['ci_high'])}] | [{pp(r['change_seed_min'])}, {pp(r['change_seed_max'])}] "
                f"| {'yes' if r['holds'] else 'no'} |"
            )
        lines.append("")
    return lines


def load_themes(path) -> dict[str, list[int]]:
    return parse_themes(json.loads(Path(path).read_text(encoding="utf-8")))
