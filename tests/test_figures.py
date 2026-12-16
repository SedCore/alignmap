"""Figures: the font (Arial, else the bundled Liberation Sans, never DejaVu) and redrawing from saved tables."""

import json
import shutil
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib import font_manager

from alignmap import report
from alignmap.cli import main
from alignmap.pipeline import RunConfig, run_pipeline


@pytest.fixture
def no_system_liberation(monkeypatch):
    """Make matplotlib forget any system-wide Liberation Sans, so only the bundled copy can be found."""
    fm = font_manager.fontManager
    monkeypatch.setattr(fm, "ttflist", [f for f in fm.ttflist if f.name != report.BUNDLED_FONT])
    monkeypatch.setattr(report, "_bundled_registered", False)
    if hasattr(fm, "_findfont_cached"):
        fm._findfont_cached.cache_clear()
    yield
    if hasattr(fm, "_findfont_cached"):
        fm._findfont_cached.cache_clear()


def test_arial_is_used_when_installed(monkeypatch):
    monkeypatch.setattr(report, "_installed", lambda family: True)
    assert report.figure_font() == "Arial"
    rc = report.font_rc()
    assert rc["font.sans-serif"] == ["Arial", "Liberation Sans"]  # Liberation only fills glyphs Arial lacks
    assert rc["mathtext.fontset"] == "custom" and rc["mathtext.rm"] == "Arial"


def test_without_arial_the_bundled_liberation_sans_is_used(monkeypatch, no_system_liberation):
    real = report._installed
    monkeypatch.setattr(report, "_installed", lambda family: family != "Arial" and real(family))
    assert report.figure_font() == "Liberation Sans"
    path = font_manager.findfont(font_manager.FontProperties(family="Liberation Sans"), fallback_to_default=False)
    assert report.FONT_DIR.resolve() in Path(path).resolve().parents
    assert report.font_rc()["font.sans-serif"] == ["Liberation Sans"]


def test_the_bundled_fonts_and_their_licence_ship_with_the_package():
    names = {p.name for p in report.FONT_DIR.iterdir()}
    assert {"LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "OFL.txt"} <= names
    assert "SIL OPEN FONT LICENSE Version 1.1" in (report.FONT_DIR / "OFL.txt").read_text(encoding="utf-8")


def test_no_silent_fallback_to_dejavu(monkeypatch):
    monkeypatch.setattr(report, "_installed", lambda family: False)
    with pytest.raises(RuntimeError, match="DejaVu"):
        report.figure_font()


def test_dollar_signs_in_cluster_names_stay_literal():
    assert report._trunc("cost $5 and $6") == r"cost \$5 and \$6"


def _svg_of(plot, tmp_path, *args, **kwargs):
    path = tmp_path / "fig.svg"
    with plt.rc_context({"svg.fonttype": "none"}):  # keep text as text so the font name is visible
        plot(*args, path, **kwargs)
    return path.read_text(encoding="utf-8")


def test_every_text_in_both_figures_is_set_in_the_figure_font(tmp_path):
    font = report.figure_font()
    names = {0: "C00 · interpretability, features", 1: "C01 · cost $5 and $6", -1: report.NOISE_LABEL}
    shift = pd.DataFrame({
        "cluster": [0, 1, -1], "log2_ratio": [1.2, -0.8, 0.1], "ci_low": [0.6, -1.4, -0.3],
        "ci_high": [1.9, -0.2, 0.5], "significant": [True, True, False],
    })
    bars = _svg_of(report.plot_shift, tmp_path, shift, names, baseline=(2021, 2022), recent=(2025, 2026),
                   title="Source-adjusted change in share", pooled=shift.assign(log2_ratio=[1.0, -0.5, 0.0]))
    share = pd.DataFrame([[0.5, 0.4], [0.3, 0.5], [0.2, 0.1]], index=[0, 1, -1], columns=[2021, 2025])
    heat = _svg_of(report.plot_share_heatmap, tmp_path, share, names, {2021: 10, 2025: 20}, title="Share")
    for svg in (bars, heat):
        assert "DejaVu" not in svg
        assert font in svg
    assert "cost $5 and $6" in bars  # printed as written, not parsed as a formula


@pytest.fixture
def finished_run(tmp_path, composition_records):
    out = tmp_path / "run"
    run_pipeline(composition_records, out, RunConfig(k=4, n_boot=300))
    return out


def test_a_run_records_the_figure_font(finished_run):
    assert json.loads((finished_run / "run.json").read_text(encoding="utf-8"))["figure_font"] == report.figure_font()


def test_replot_redraws_the_same_figures_from_the_saved_tables(finished_run, tmp_path):
    before = tmp_path / "before"
    shutil.copytree(finished_run / "figures", before)
    for f in (finished_run / "figures").iterdir():
        f.unlink()
    paths = report.replot(finished_run)
    assert sorted(p.name for p in paths) == ["share_heatmap.png", "shift.png"]
    for p in paths:
        assert np.array_equal(mpimg.imread(p), mpimg.imread(before / p.name)), p.name


def test_cli_replot(finished_run, capsys):
    assert main(["replot", str(finished_run)]) == 0
    out = capsys.readouterr().out
    assert f"Font: {report.figure_font()}" in out and "shift.png" in out
