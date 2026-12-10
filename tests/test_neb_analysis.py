from __future__ import annotations

import builtins
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read, write
from mace.calculators import MACECalculator
from wfl.configset import ConfigSet

from mlipflow.adapters.wflio import MACELLPRCalculator
from mlipflow.core import NEBAnalysis
from mlipflow.data.llpr import PerElementLLPR


def _make_image(
    energy: float,
    forces_scale: float = 1.0,
    fix_first: bool = False,
    offset: float = 0.0,
) -> Atoms:
    """Return a 3-atom H2O-like Atoms with prefixed energy/forces populated."""
    positions = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.96, 0.0]]) + offset
    atoms = Atoms("H2O", positions=positions)
    atoms.info["species"] = "H2O"
    atoms.info["MACE_energy"] = energy
    atoms.info["DFT_energy"] = energy * 1.05
    rng = np.random.default_rng(seed=42)
    f = rng.standard_normal((3, 3)) * forces_scale
    atoms.arrays["MACE_forces"] = f
    atoms.arrays["DFT_forces"] = f * 1.05
    if fix_first:
        atoms.set_constraint(FixAtoms(indices=[0]))
    return atoms


@pytest.fixture
def single_path() -> list[Atoms]:
    """A minimal 5-image NEB path with a simple energy barrier."""
    energies = [0.0, 0.5, 1.0, 0.5, 0.1]
    return [
        _make_image(e, forces_scale=0.3, offset=i * 0.1) for i, e in enumerate(energies)
    ]


@pytest.fixture
def two_path_images() -> list[Atoms]:
    """Ten images forming two 5-image paths for the same reaction."""
    energies = [0.0, 0.5, 1.0, 0.5, 0.1, 0.0, 0.4, 0.9, 0.3, 0.05]
    return [
        _make_image(e, forces_scale=0.3, offset=i * 0.1) for i, e in enumerate(energies)
    ]


@pytest.fixture
def neb(single_path) -> NEBAnalysis:
    return NEBAnalysis(images=single_path)


@pytest.fixture
def neb_two_paths(two_path_images) -> NEBAnalysis:
    return NEBAnalysis(images=two_path_images, n_frames=5)


@pytest.fixture(autouse=True)
def close_figures():
    """Close all matplotlib figures after each test."""
    yield
    plt.close("all")


@pytest.mark.unit
def test_init_single_path(neb):
    assert len(neb.paths) == 1
    assert len(neb.reaction_groups) == 1


@pytest.mark.unit
def test_init_multi_path(neb_two_paths):
    assert len(neb_two_paths.paths) == 2


@pytest.mark.unit
def test_init_invalid_n_frames(single_path):
    with pytest.raises(ValueError, match="is not a multiple"):
        NEBAnalysis(images=single_path, n_frames=3)


@pytest.mark.unit
def test_from_file_configset(single_path):
    cs = ConfigSet(single_path)
    neb_from_cs = NEBAnalysis.from_file(cs)
    assert len(neb_from_cs.paths) == 1


@pytest.mark.unit
def test_from_file_xyz(single_path, tmp_path):
    from ase.io import write

    filepath = tmp_path / "test.xyz"
    write(filepath, single_path, format="extxyz")
    neb_from_xyz = NEBAnalysis.from_file(filepath)
    assert len(neb_from_xyz.paths) == 1


@pytest.mark.unit
def test_from_file_missing():
    with pytest.raises(FileNotFoundError):
        NEBAnalysis.from_file("/nonexistent/file.xyz")


@pytest.mark.unit
def test_from_file_type_error():
    with pytest.raises(TypeError):
        NEBAnalysis.from_file(12345)


@pytest.mark.unit
def test_get_force_components_shape(neb, single_path):
    fmax_list, f_para, f_perp = neb.get_force_components(single_path, prefix="MACE")
    n = len(single_path)
    assert len(fmax_list) == n
    assert len(f_para) == n
    assert len(f_perp) == n


@pytest.mark.unit
def test_get_force_components_too_short(single_path):
    with pytest.raises(ValueError, match="at least 3 images"):
        NEBAnalysis(single_path).get_force_components(single_path[:2], prefix="MACE")


@pytest.mark.unit
def test_get_barrier_returns_floats(neb):
    bf, br, de = neb.get_barrier(path_index=0, prefix="MACE")
    # get_barrier returns numpy scalars from fit_raw; accept both float and np.floating
    assert isinstance(bf, float | np.floating)
    assert isinstance(br, float | np.floating)
    assert isinstance(de, float | np.floating)


@pytest.mark.unit
def test_get_reaction_string(neb):
    rs = neb.get_reaction_string(path_index=0)
    assert "->" in rs or " -> " in rs


@pytest.mark.unit
def test_plot_band_no_show(neb):
    with patch("matplotlib.pyplot.show") as mock_show:
        ax = neb.plot_band()
        assert ax is not None
        mock_show.assert_not_called()


@pytest.mark.unit
def test_plot_comparison_no_show(neb):
    with patch("matplotlib.pyplot.show") as mock_show:
        res = neb.plot_comparison()
        assert res is not None
        mock_show.assert_not_called()


@pytest.mark.unit
def test_plot_multiple_pathways(neb_two_paths):
    res = neb_two_paths.plot_multiple_pathways()
    assert len(res) == 1
    key = next(iter(res.keys()))
    assert isinstance(res[key], tuple)
    assert len(res[key]) == 2
    assert hasattr(neb_two_paths, "mep_indices")
    assert key in neb_two_paths.mep_indices


@pytest.mark.unit
def test_plot_mep_pathways_requires_prior_call(neb_two_paths):
    with pytest.raises(ValueError, match="MEP indices not found"):
        neb_two_paths.plot_mep_pathways()


@pytest.mark.unit
def test_plot_fmax_distribution(neb):
    with patch("matplotlib.pyplot.show") as mock_show:
        fig, axes = neb.plot_fmax_distribution()
        assert fig is not None
        assert len(axes) == 2
        mock_show.assert_not_called()


@pytest.mark.unit
def test_save_plots(neb, tmp_path):
    saved = neb.save_plots(tmp_path)
    assert "multiple_pathways" in saved
    assert "mep_pathways" in saved
    assert "fmax_distribution" in saved
    for paths in saved.values():
        assert len(paths) > 0
        for p in paths:
            assert Path(p).exists()


@pytest.mark.unit
def test_save_plots_creates_dir(neb, tmp_path):
    new_dir = tmp_path / "new_dir"
    neb.save_plots(new_dir)
    assert new_dir.exists()


@pytest.mark.unit
def test_constraint_aware_fmax():
    img1 = _make_image(0.0, fix_first=True, offset=0.0)
    img2 = _make_image(0.5, fix_first=True, offset=0.1)
    img3 = _make_image(1.0, fix_first=True, offset=0.2)
    images = [img1, img2, img3]
    neb_c = NEBAnalysis(images)
    fmax_list, _, _ = neb_c.get_force_components(images, prefix="MACE")
    assert len(fmax_list) == 3


@pytest.mark.unit
def test_no_print_statements(neb, single_path):
    with patch.object(builtins, "print") as mock_print:
        # Pass ax to analyse_neb_force_decomposition to ensure it generates plot
        neb.analyse_neb_force_decomposition(single_path, ax=plt.subplots()[1])
        neb.plot_fmax_distribution()
        mock_print.assert_not_called()


def _attach_mace_uq(
    path: list[Atoms],
    max_uq_vals: list[float | None],
    p90_vals: list[float | None] | None = None,
) -> list[Atoms]:
    """Copy a path and populate MACE_max_uq / optional MACE_max_uq_p90 on images."""
    out = [at.copy() for at in path]
    for i, at in enumerate(out):
        if max_uq_vals[i] is not None:
            at.info["MACE_max_uq"] = max_uq_vals[i]
        if p90_vals is not None and p90_vals[i] is not None:
            at.info["MACE_max_uq_p90"] = p90_vals[i]
    return out


@pytest.mark.unit
def test_extract_uq_normalization_partial_and_missing(single_path):
    """Verify _extract_uq normalizes trailing underscores, handles absent keys, and maps partial/non-finite to NaN."""
    neb_legacy = NEBAnalysis(single_path)
    assert neb_legacy._extract_uq(single_path, "MACE") is None
    assert neb_legacy._extract_uq(single_path, "DFT") is None

    uq_path = _attach_mace_uq(
        single_path,
        [0.04, float("nan"), 0.12, float("inf"), None],
        [0.06, 0.08, 0.18, float("nan"), 0.07],
    )
    neb_uq = NEBAnalysis(uq_path)
    assert neb_uq._extract_uq(uq_path, "DFT") is None

    res_plain = neb_uq._extract_uq(uq_path, "MACE")
    res_under = neb_uq._extract_uq(uq_path, "MACE_")
    assert res_plain is not None
    assert res_under is not None
    max_uq, p90_uq = res_plain
    assert max_uq.shape == (5,)
    assert np.isfinite(max_uq[0])
    assert max_uq[0] == pytest.approx(0.04)
    assert np.isnan(max_uq[1])
    assert max_uq[2] == pytest.approx(0.12)
    assert np.isnan(max_uq[3])
    assert np.isnan(max_uq[4])
    assert p90_uq is not None
    assert p90_uq[2] == pytest.approx(0.18)
    assert np.isnan(p90_uq[3])
    np.testing.assert_allclose(res_under[0], max_uq, equal_nan=True)


@pytest.mark.unit
def test_plot_band_and_comparison_uq_annotations(single_path):
    """Verify plot_band annotates discrete points when UQ is present without twinx, and degrades cleanly."""
    uq_path = _attach_mace_uq(single_path, [0.03, 0.07, 0.14, 0.06, 0.02])
    neb_uq = NEBAnalysis(uq_path)

    # show_uq=True on MACE -> 5 annotations
    ax_mace = neb_uq.plot_band(path_index=0, prefix="MACE", show_uq=True)
    assert len(ax_mace.texts) == 5
    assert any("0.14" in t.get_text() for t in ax_mace.texts)
    assert all("eV/Å" in t.get_text() for t in ax_mace.texts)
    assert not any(t.get_text().startswith("±") for t in ax_mace.texts)

    # show_uq=False on MACE -> 0 annotations
    ax_no_uq = neb_uq.plot_band(path_index=0, prefix="MACE", show_uq=False)
    assert len(ax_no_uq.texts) == 0

    # DFT lacks UQ keys -> degrades silently (0 annotations)
    ax_dft = neb_uq.plot_band(path_index=0, prefix="DFT", show_uq=True)
    assert len(ax_dft.texts) == 0

    # plot_comparison with mixed MACE-with-UQ + DFT-without-UQ keeps single axis (no twinx)
    fig = neb_uq.plot_comparison(path_index=0, prefixes=("MACE", "DFT"), show_uq=True)
    assert len(fig.axes) == 1
    assert len(fig.axes[0].texts) == 5


@pytest.mark.unit
def test_plot_mep_pathways_adaptive_three_panel_vs_legacy_two_panel(single_path):
    """Verify adaptive 3-panel MEP figure with UQ & force_tol_eVA vs legacy 2-panel when absent or disabled."""
    # 1. Legacy path without UQ -> exact 2-panel layout
    neb_legacy = NEBAnalysis(single_path)
    neb_legacy.plot_multiple_pathways(prefixes=("MACE", "DFT"))
    figs_legacy = neb_legacy.plot_mep_pathways(prefixes=("MACE", "DFT"))
    fig_leg = next(iter(figs_legacy.values()))
    assert len(fig_leg.axes) == 2

    # 2. Mixed MACE-with-UQ (max_uq + p90) + DFT-without-UQ -> 3-panel shared-x layout
    uq_path = _attach_mace_uq(
        single_path, [0.03, 0.07, 0.14, 0.06, 0.02], [0.05, 0.11, 0.21, 0.09, 0.04]
    )
    neb_uq = NEBAnalysis(uq_path)
    neb_uq.plot_multiple_pathways(prefixes=("MACE", "DFT"))
    figs_uq = neb_uq.plot_mep_pathways(
        prefixes=("MACE", "DFT"), show_uq=True, force_tol_eVA=0.10
    )
    fig_3 = next(iter(figs_uq.values()))
    assert len(fig_3.axes) == 3
    ax_e, _ax_f, ax_uq = fig_3.axes
    # Duplicate text annotations suppressed on top energy panel
    assert len(ax_e.texts) == 0
    # Bottom UQ panel has max_uq line, p90 line, tolerance line, and shaded fill_between band
    assert len(ax_uq.lines) >= 3
    assert len(ax_uq.collections) >= 1
    assert any("0.10" in lbl for lbl in ax_uq.get_legend_handles_labels()[1])

    # 3. show_uq=False forces legacy 2-panel layout even when UQ keys are present
    figs_off = neb_uq.plot_mep_pathways(prefixes=("MACE", "DFT"), show_uq=False)
    fig_off = next(iter(figs_off.values()))
    assert len(fig_off.axes) == 2


@pytest.mark.unit
def test_save_plots_forwards_uq_kwargs(single_path, tmp_path):
    """Verify save_plots forwards show_uq and force_tol_eVA to plot_mep_pathways."""
    uq_path = _attach_mace_uq(
        single_path, [0.03, 0.07, 0.14, 0.06, 0.02], [0.05, 0.11, 0.21, 0.09, 0.04]
    )
    neb_uq = NEBAnalysis(uq_path)
    saved = neb_uq.save_plots(
        tmp_path / "plots", prefixes=("MACE", "DFT"), show_uq=True, force_tol_eVA=0.10
    )
    assert len(saved["mep_pathways"]) == 1
    assert Path(saved["mep_pathways"][0]).exists()


@pytest.mark.unit
def test_extract_uq_all_nan_and_maced3_fallback(single_path):
    """Verify all-NaN UQ returns None (keeps 2-panel MEP) and MACED3 falls back to MACE_max_uq."""
    all_nan_path = _attach_mace_uq(
        single_path, [float("nan"), float("inf"), None, float("nan"), None]
    )
    neb_nan = NEBAnalysis(all_nan_path)
    assert neb_nan._extract_uq(all_nan_path, "MACE") is None
    neb_nan.plot_multiple_pathways(prefixes=("MACE", "DFT"))
    fig_nan = next(iter(neb_nan.plot_mep_pathways(prefixes=("MACE", "DFT")).values()))
    assert len(fig_nan.axes) == 2

    uq_path = _attach_mace_uq(
        single_path, [0.03, 0.07, 0.14, 0.06, 0.02], [0.05, 0.11, 0.21, 0.09, 0.04]
    )
    neb_uq = NEBAnalysis(uq_path)
    fb_res = neb_uq._extract_uq(uq_path, "MACED3", allow_base_fallback=True)
    assert fb_res is not None
    np.testing.assert_allclose(fb_res[0], [0.03, 0.07, 0.14, 0.06, 0.02])
    assert neb_uq._extract_uq(uq_path, "MACED3", allow_base_fallback=False) is None


@pytest.mark.unit
def test_neb_maced3_and_mace_deduplicates_uq_in_comparison_and_mep(single_path):
    """Verify MACED3+DFT shows UQ via fallback while MACED3+MACE+DFT deduplicates UQ in both comparison and MEP."""
    dual_path = _attach_mace_uq(
        single_path, [0.03, 0.07, 0.14, 0.06, 0.02], [0.05, 0.11, 0.21, 0.09, 0.04]
    )
    for at in dual_path:
        at.info["MACED3_energy"] = at.info["MACE_energy"] - 0.5
        at.arrays["MACED3_forces"] = at.arrays["MACE_forces"] * 1.1

    neb_dual = NEBAnalysis(dual_path)

    # 1. plot_comparison: MACED3+DFT annotates 5 points; MACED3+MACE+DFT still annotates 5 (not 10)
    fig_cmp_d3 = neb_dual.plot_comparison(
        path_index=0, prefixes=("MACED3", "DFT"), show_uq=True
    )
    assert len(fig_cmp_d3.axes[0].texts) == 5

    fig_cmp_both = neb_dual.plot_comparison(
        path_index=0, prefixes=("MACED3", "MACE", "DFT"), show_uq=True
    )
    assert len(fig_cmp_both.axes[0].texts) == 5

    # 2. plot_mep_pathways: MACED3+DFT renders 3 panels; MACED3+MACE+DFT plots UQ band once (no duplicate)
    neb_dual.plot_multiple_pathways(prefixes=("MACED3", "DFT"))
    fig_mep_d3 = next(
        iter(
            neb_dual.plot_mep_pathways(
                prefixes=("MACED3", "DFT"), show_uq=True, force_tol_eVA=0.10
            ).values()
        )
    )
    assert len(fig_mep_d3.axes) == 3
    assert len(fig_mep_d3.axes[2].collections) == 1

    neb_dual.plot_multiple_pathways(prefixes=("MACED3", "MACE", "DFT"))
    fig_mep_both = next(
        iter(
            neb_dual.plot_mep_pathways(
                prefixes=("MACED3", "MACE", "DFT"), show_uq=True, force_tol_eVA=0.10
            ).values()
        )
    )
    assert len(fig_mep_both.axes) == 3
    ax_uq = fig_mep_both.axes[2]
    # Single shaded band + 3 lines (MACE max UQ, MACE p90 UQ, tol) — NOT duplicated for MACED3
    assert len(ax_uq.collections) == 1
    assert len(ax_uq.lines) == 3


def test_neb_analysis_real_mace_llpr_roundtrip(tmp_path):
    """Real Cu(100) + mace_test.model -> MACELLPRCalculator(dispersion=True) -> extxyz -> NEBAnalysis dual MACE/MACED3/DFT 3-panel MEP plot."""
    data_dir = Path(__file__).resolve().parent / "data"
    model_path = data_dir / "mace_test.model"
    all_frames = read(data_dir / "test_data.xyz", ":")
    atom_slice = slice(48, None)

    ref_mace = MACECalculator(
        model_paths=str(model_path), device="cpu", default_dtype="float32"
    )
    train_frames = all_frames[:5]
    val_frames = [at.copy() for at in all_frames[5:8]]
    rng = np.random.default_rng(17)
    for at in val_frames:
        ac = at.copy()
        ac.calc = ref_mace
        f_m = ac.get_forces()
        at.arrays["MACE_forces"] = f_m
        at.arrays["DFT_forces"] = f_m + rng.normal(0.0, 0.03, size=f_m.shape)

    llpr = PerElementLLPR(invariants_only=True, device="cpu")
    llpr.fit(train_frames, ref_mace, atom_indices=atom_slice, exclude_fixed=False)
    llpr.calibrate(
        val_frames,
        ref_mace,
        atom_indices=atom_slice,
        exclude_fixed=False,
        deltas=(0.50, 0.20, 0.10),
        tune_lambdas=(1e-4,),
    )
    uq_file = tmp_path / "mace_test_llpr.pt"
    llpr.save(uq_file)

    llpr_calc = MACELLPRCalculator(
        model_paths=str(model_path),
        uq_file=str(uq_file),
        dispersion=True,
        dtype="float32",
        device="cpu",
        atom_indices=atom_slice,
        exclude_fixed=False,
    )

    # Single-pass dual recording: MACELLPRCalculator(dispersion=True) populates BOTH MACE_* and MACED3_* + UQ!
    base = all_frames[0].copy()
    neb_images = []
    for idx in range(5):
        img = base.copy()
        pos = img.get_positions()
        pos[64:] += np.array([0.08 * idx, 0.0, 0.02 * np.sin(np.pi * idx / 4.0)])
        img.set_positions(pos)
        img.calc = llpr_calc
        img.get_forces()
        img.calc = None
        assert "MACE_energy" in img.info
        assert "MACED3_energy" in img.info
        assert "MACE_forces" in img.arrays
        assert "MACED3_forces" in img.arrays
        assert abs(img.info["MACED3_energy"] - img.info["MACE_energy"]) > 1e-2
        img.info["DFT_energy"] = img.info["MACE_energy"] + 0.05 * np.sin(
            np.pi * idx / 4.0
        )
        img.arrays["DFT_forces"] = img.arrays["MACE_forces"] * 1.02
        img.info["species"] = "tFUR+2H" if idx == 0 else "tFURao+H"
        neb_images.append(img)

    neb_xyz = tmp_path / "neb_mace_llpr.xyz"
    write(neb_xyz, neb_images, format="extxyz")

    analyzer = NEBAnalysis.from_file(neb_xyz)
    analyzer.plot_multiple_pathways(prefixes=("MACED3", "MACE", "DFT"))
    mep_figs = analyzer.plot_mep_pathways(
        prefixes=("MACED3", "MACE", "DFT"), show_uq=True, force_tol_eVA=0.10
    )
    fig = next(iter(mep_figs.values()))
    assert len(fig.axes) == 3
    assert len(fig.axes[2].collections) == 1

    saved = analyzer.save_plots(
        tmp_path / "neb_plots",
        prefixes=("MACED3", "MACE", "DFT"),
        show_uq=True,
        force_tol_eVA=0.10,
    )
    for files in saved.values():
        assert len(files) == 1
        assert Path(files[0]).exists()
        assert Path(files[0]).stat().st_size > 0
