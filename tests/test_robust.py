"""Seed robustness: cluster matching, shift spread, themes, and the CLI."""

import json

import numpy as np
import pandas as pd
import pytest

from alignmap.cli import main
from alignmap.corpus import build_corpus, write_jsonl
from alignmap.pipeline import RunConfig
from alignmap.robust import (
    labels_frame,
    match_to_reference,
    parse_themes,
    robustness,
    theme_markdown,
    theme_summary,
    theme_table,
    write_robustness,
)

QUIET = dict(log=lambda *_: None)


# --- matching ------------------------------------------------------------------------------------


def test_a_permuted_partition_is_mapped_back_exactly():
    ref = np.array([0, 0, 1, 1, 2, 2, 2])
    other = np.array([2, 2, 0, 0, 1, 1, 1])  # same partition, different names
    mapped, jac = match_to_reference(ref, other)
    assert mapped.tolist() == ref.tolist()
    assert jac == {0: 1.0, 1: 1.0, 2: 1.0}


def test_matching_is_one_to_one_and_reports_partial_overlap():
    ref = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    other = np.array([5, 5, 5, 7, 7, 7, 7, 7])  # one document moved from cluster 0 to 1
    mapped, jac = match_to_reference(ref, other)
    assert mapped.tolist() == [0, 0, 0, 1, 1, 1, 1, 1]
    assert jac[0] == pytest.approx(3 / 4) and jac[1] == pytest.approx(4 / 5)


def test_noise_stays_noise_and_extra_clusters_get_new_ids():
    ref = np.array([0, 0, 1, 1, -1, 1])
    other = np.array([3, 3, 4, 9, -1, 4])  # an extra cluster (9) that has no partner
    mapped, jac = match_to_reference(ref, other)
    assert mapped[4] == -1
    assert mapped[:3].tolist() == [0, 0, 1] and mapped[5] == 1
    assert mapped[3] == 2  # new id after the reference's largest (1)
    assert jac[1] == pytest.approx(2 / 3)


def test_a_reference_cluster_without_partner_gets_zero_overlap():
    ref = np.array([0, 0, 1, 1, 2, 2])
    other = np.array([0, 0, 0, 0, 1, 1])  # only two clusters
    mapped, jac = match_to_reference(ref, other)
    assert sum(v == 0.0 for v in jac.values()) == 1


# --- robustness on a corpus with known structure -------------------------------------------------


@pytest.fixture(scope="module")
def composition_df(composition_records):
    df, _ = build_corpus(composition_records)
    return df


@pytest.fixture(scope="module")
def robust_result(composition_df):
    cfg = RunConfig(k=4, n_boot=500)
    return robustness(composition_df, cfg, [0, 1, 2], **QUIET), cfg


def test_robustness_lines_up_every_seed_and_reports_one_row_per_reference_cluster(robust_result, composition_df):
    res, _ = robust_result
    assert res["adjusted"] is True  # two venues -> source-adjusted shifts
    assert len(res["runs"]) == 3 and res["seeds"] == [0, 1, 2]
    s = res["summary"]
    assert len(s) == 4 and set(s["cluster"]) == {0, 1, 2, 3}
    assert (s["n_seeds"] == 3).all()
    assert (s["log2_min"] <= s["log2_mean"] + 1e-9).all() and (s["log2_mean"] <= s["log2_max"] + 1e-9).all()
    # well-separated planted topics: every seed finds (almost) the same partition
    assert all(r["ari_vs_reference"] > 0.9 for r in res["runs"][1:])
    assert (s["match_jaccard_mean"] > 0.9).all()


def test_the_planted_within_venue_changes_are_robust_and_the_composition_artefact_is_not(robust_result, composition_df):
    res, _ = robust_result
    s = res["summary"].set_index("cluster")
    topic_of = pd.Series(res["reference"]).groupby(composition_df["_topic"].to_numpy()).agg(lambda x: x.mode().iloc[0])
    af, gov, interp = int(topic_of["agent_foundations"]), int(topic_of["governance"]), int(topic_of["interpretability"])
    assert s.loc[af, "log2_mean"] < 0 and s.loc[af, "seeds_significant_same_direction"] == 3
    assert s.loc[gov, "log2_mean"] > 0 and s.loc[gov, "seeds_significant_same_direction"] == 3
    assert abs(s.loc[interp, "log2_mean"]) < 0.5  # constant within each venue: no robust "rise"


def test_tag_agreement_is_reported_for_every_seed(robust_result):
    res, _ = robust_result
    assert all(0.5 < r["tags_ami"] <= 1 for r in res["runs"])


def test_at_least_two_seeds_are_required(composition_df):
    with pytest.raises(ValueError, match="two seeds"):
        robustness(composition_df, RunConfig(k=4), [0], **QUIET)


# --- themes --------------------------------------------------------------------------------------


def test_parse_themes_accepts_ids_and_cluster_labels_and_rejects_overlaps():
    assert parse_themes({"theory": ["C14", 19], "empirical": ["c03"]}) == {"theory": [14, 19], "empirical": [3]}
    with pytest.raises(ValueError, match="more than one theme"):
        parse_themes({"a": [1, 2], "b": ["C02"]})
    with pytest.raises(ValueError, match="no clusters"):
        parse_themes({"a": []})


def test_theme_table_computes_shares_within_each_group_and_period():
    labels = pd.DataFrame({
        "id": range(8), "source": ["x"] * 8,
        "group": ["forum"] * 4 + ["papers"] * 4,
        "year": [2021, 2021, 2025, 2025, 2021, 2022, 2025, 2026],
        "seed_0": [1, 2, 3, 3, 1, -1, 2, 3],
        "seed_1": [1, 1, 3, 2, 1, 1, 3, 3],
    })
    tt = theme_table(labels, {"old": [1, 2], "new": [3]}, (2021, 2022), (2025, 2026))
    row = lambda th, g, p, s: tt[(tt.theme == th) & (tt.group == g) & (tt.period == p) & (tt.seed == s)].iloc[0]
    assert row("old", "forum", "2021–2022", 0)["share"] == 1.0
    assert row("new", "forum", "2025–2026", 0)["share"] == 1.0
    assert row("new", "forum", "2025–2026", 1)["share"] == 0.5
    r = row("old", "papers", "2021–2022", 0)
    assert r["n"] == 1 and r["total"] == 2  # noise counts in the total but in no theme
    summ = theme_summary(tt).set_index(["theme", "group", "period"])
    assert summ.loc[("new", "forum", "2025–2026"), "min"] == 0.5
    assert summ.loc[("new", "forum", "2025–2026"), "max"] == 1.0


def _labels_with_known_shares(n_before, n_after, p_before, p_after, seeds=(0, 1, 2)):
    """Labels where theme 'a' (cluster 1) has share p_before then p_after in group 'forum', for every seed."""
    rows = []
    for year, n, p in ((2021, n_before, p_before), (2025, n_after, p_after)):
        k = int(round(n * p))
        lab = np.array([1] * k + [2] * (n - k))
        row = {"group": ["forum"] * n, "year": [year] * n, "id": range(n), "source": ["x"] * n}
        row.update({f"seed_{s}": lab for s in seeds})
        rows.append(pd.DataFrame(row))
    return pd.concat(rows, ignore_index=True)


def test_theme_changes_reports_the_change_its_interval_and_the_seed_spread():
    from alignmap.robust import theme_changes

    labels = _labels_with_known_shares(2000, 4000, 0.30, 0.10)
    tt = theme_table(labels, {"a": [1]}, (2021, 2022), (2025, 2026))
    ch = theme_changes(tt).set_index("theme")
    r = ch.loc["a"]
    assert r["change"] == pytest.approx(-0.20, abs=1e-9)
    assert r["ci_low"] < -0.20 < r["ci_high"] and r["ci_high"] < 0
    assert r["change_seed_min"] == r["change_seed_max"] == pytest.approx(-0.20, abs=1e-9)
    assert bool(r["holds"]) and r["n_baseline"] == 2000 and r["n_recent"] == 4000


def test_a_small_baseline_gives_a_wide_interval_and_no_claim():
    from alignmap.robust import theme_changes

    labels = _labels_with_known_shares(20, 4000, 0.15, 0.10)
    r = theme_changes(theme_table(labels, {"a": [1]}, (2021, 2022), (2025, 2026))).iloc[0]
    assert r["ci_low"] < 0 < r["ci_high"] and not r["holds"]


def test_seeds_that_disagree_on_the_sign_mean_the_change_does_not_hold():
    from alignmap.robust import theme_changes

    n = 3000
    before = np.r_[np.ones(900, int), np.full(n - 900, 2)]  # 30% in cluster 1
    after = np.r_[np.ones(1200, int), np.full(n - 1200, 2)]  # 40% in cluster 1 for the reference seed
    after_other = np.r_[np.ones(600, int), np.full(n - 600, 2)]  # 20% for seed 1: opposite sign
    labels = pd.DataFrame({
        "group": "forum", "year": [2021] * n + [2025] * n, "id": range(2 * n), "source": "x",
        "seed_0": np.r_[before, after], "seed_1": np.r_[before, after_other],
    })
    r = theme_changes(theme_table(labels, {"a": [1]}, (2021, 2022), (2025, 2026))).iloc[0]
    assert r["ci_low"] > 0  # the reference seed alone would look clear-cut
    assert r["change_seed_min"] < 0 < r["change_seed_max"] and not r["holds"]


def test_the_interval_is_bonferroni_adjusted_over_cells():
    from alignmap.robust import theme_changes

    labels = _labels_with_known_shares(500, 500, 0.3, 0.3)
    one = theme_changes(theme_table(labels, {"a": [1]}, (2021, 2022), (2025, 2026)))
    two = theme_changes(theme_table(labels, {"a": [1], "b": [2]}, (2021, 2022), (2025, 2026)))
    assert one["interval_level"].iloc[0] == pytest.approx(0.95)
    assert two["interval_level"].iloc[0] == pytest.approx(0.975)
    width = lambda d: (d["ci_high"] - d["ci_low"]).iloc[0]  # noqa: E731
    assert width(two) > width(one)


def test_theme_markdown_includes_the_change_table():
    labels = _labels_with_known_shares(500, 800, 0.4, 0.2)
    text = "\n".join(theme_markdown(theme_table(labels, {"a": [1]}, (2021, 2022), (2025, 2026)), {"a": [1]}))
    assert "| Theme | Group | Papers (before → after) | Change [interval] | Seeds [min, max] | Holds |" in text
    assert "| a | forum | 500 → 800 | -20.0 [" in text and "| yes |" in text


def test_write_robustness_writes_the_report_tables_and_themes(robust_result, composition_df, tmp_path):
    res, cfg = robust_result
    themes = {"falling": [int(res["summary"].iloc[-1]["cluster"])], "rising": [int(res["summary"].iloc[0]["cluster"])]}
    path = write_robustness(res, tmp_path, composition_df, cfg, themes=themes)
    text = path.read_text(encoding="utf-8")
    assert "Robustness to the random seed (3 seeds)" in text and "Significant, same direction" in text
    assert "## Themes" in text and "**falling**" in text and "| falling | forum |" in text
    labels = pd.read_csv(tmp_path / "labels_by_seed.csv")
    assert {"seed_0", "seed_1", "seed_2", "group", "year"} <= set(labels.columns) and len(labels) == len(composition_df)
    assert (tmp_path / "robustness.csv").exists() and (tmp_path / "seeds.csv").exists() and (tmp_path / "themes.csv").exists()


def test_reference_labels_match_what_a_plain_run_with_the_same_seed_would_give(robust_result, composition_df):
    from alignmap.pipeline import _renumber, cluster_corpus

    res, cfg = robust_result
    plain = _renumber(cluster_corpus(composition_df, cfg)["labels"])
    assert (plain == res["reference"]).all()  # so "C14" means the same cluster in both reports


# --- CLI -----------------------------------------------------------------------------------------


def test_cli_robustness_and_themes_end_to_end(tmp_path, composition_records):
    src = tmp_path / "corpus.jsonl"
    write_jsonl(composition_records, src)
    themes = tmp_path / "themes.json"
    themes.write_text(json.dumps({"a": ["C00"], "b": ["C01", "C02"]}), encoding="utf-8")
    out = tmp_path / "rob"
    assert main(["robustness", "--input", str(src), "--out", str(out), "--seeds", "0", "1",
                 "--k", "4", "--n-boot", "300", "--themes", str(themes)]) == 0
    assert "Robustness to the random seed (2 seeds)" in (out / "robustness.md").read_text(encoding="utf-8")
    out2 = tmp_path / "th"
    assert main(["themes", "--labels", str(out / "labels_by_seed.csv"), "--themes", str(themes), "--out", str(out2)]) == 0
    text = (out2 / "themes.md").read_text(encoding="utf-8")
    assert "**a**: C00" in text and "**b**: C01, C02" in text
    assert (out2 / "theme_changes.csv").exists() and "Holds" in text
