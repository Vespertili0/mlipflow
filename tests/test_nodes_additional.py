from __future__ import annotations

import logging
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read, write

from mlipflow.adapters.wflio import MACELLPRCalculator
from mlipflow.data.io import setup_logging
from mlipflow.data.llpr import PerElementLLPR
from mlipflow.graphflow.nodes import (
    EnsembleState,
    analyse_neb_pathways,
    merge_configs,
    run_convergence_check,
    run_dft_sp,
    run_dft_sp_chunked,
    run_generate_neb_pairs,
    run_mace_fit,
    run_mlip_sp,
    run_mlip_structure_generation,
    run_post_fit_calibration,
    run_rattle_perturbation,
    run_topology_relabel,
    switch_to_neb_generation,
    switch_to_pathmd_generation,
    validate_llpr_artefact,
)
from mlipflow.strategies.mlip import MACEModel
from mlipflow.strategies.structure_generators import MDGen, NEBGen, OPTGen


def test_merge_configs_value_error():
    """Test merge_configs raises ValueError if original_configs is missing."""
    state = EnsembleState(configs=["c1.xyz"])
    with pytest.raises(
        ValueError,
        match="No original or pre-collapsed configurations provided in state",
    ):
        merge_configs(state)


def test_switch_to_neb_generation():
    """Test switch_to_neb_generation correctly updates strategy and parameters."""
    state = EnsembleState(
        configs=["c1.xyz"],
        structure_gen_strategy=MDGen(params={"steps": 10}, uncertainty_thrs=0.1),
        calculation_kwargs={
            "mlip_gen": {"dispersion": True},
            "neb__mlip_gen": {"dispersion": False},
            "neb__structure_gen_params": {"dt": 0.5},
        },
    )

    new_state = switch_to_neb_generation(state)
    assert isinstance(new_state["structure_gen_strategy"], NEBGen)
    assert new_state["calculation_kwargs"]["mlip_gen"] == {"dispersion": False}
    assert new_state["structure_gen_strategy"].params == {"dt": 0.5}


@patch("mlipflow.graphflow.nodes.run_single_point")
@patch("mlipflow.graphflow.nodes.resolve_step_path")
def test_run_dft_sp_idempotency(mock_resolve, mock_run, tmp_path):
    """Test run_dft_sp skip execution when outputs exist (idempotency)."""
    out_file = tmp_path / "mocked_out.xyz"
    out_file.write_text("dummy xyz content")

    mock_resolve.return_value = str(out_file)

    state = EnsembleState(configs=["input.xyz"], iteration=2)

    new_state = run_dft_sp(state)
    # Check that it returns expected state without running
    assert new_state["configs"] == [str(out_file)]
    assert new_state["outfile"] is None
    mock_run.assert_not_called()
    mock_resolve.assert_called_once_with(
        step_suffix="dft_sp", iteration=2, step_counter=1
    )


@patch("mlipflow.graphflow.nodes.run_chunked_qe_sp")
@patch("mlipflow.graphflow.nodes.resolve_step_path")
def test_run_dft_sp_chunked_idempotency(mock_resolve, mock_run_chunked, tmp_path):
    """Test run_dft_sp_chunked skip execution when outputs exist (idempotency)."""
    out_file = tmp_path / "mocked_out.xyz"
    out_file.write_text("dummy xyz content")

    mock_resolve.return_value = str(out_file)

    state = EnsembleState(configs=["input.xyz"], iteration=2)

    new_state = run_dft_sp_chunked(state)
    # Check that it returns expected state without running
    assert new_state["configs"] == [str(out_file)]
    assert new_state["outfile"] is None
    mock_run_chunked.assert_not_called()
    mock_resolve.assert_called_once_with(
        step_suffix="dft_sp", iteration=2, step_counter=1
    )


@patch("mlipflow.graphflow.nodes.run_single_point")
@patch("mlipflow.graphflow.nodes.resolve_step_path")
def test_run_mlip_sp_idempotency(mock_resolve, mock_run, tmp_path):
    """Test run_mlip_sp skip execution when outputs exist (idempotency)."""
    out_file = tmp_path / "mocked_out.xyz"
    out_file.write_text("dummy xyz content")

    mock_resolve.return_value = str(out_file)
    mlip_mock = MagicMock()
    mlip_mock.mlip_prefix = "MACE_"

    state = EnsembleState(configs=["input.xyz"], mlip_strategy=mlip_mock, iteration=1)

    new_state = run_mlip_sp(state)
    assert new_state["configs"] == [str(out_file)]
    assert new_state["outfile"] is None
    mock_run.assert_not_called()
    mock_resolve.assert_called_once_with(
        step_suffix="mace_sp", iteration=1, step_counter=1
    )


@patch("mlipflow.graphflow.nodes.resolve_step_path")
def test_run_mlip_structure_generation_idempotency(mock_resolve, tmp_path):
    """Test structure generation skip execution when outputs exist (idempotency)."""
    out_file = tmp_path / "mocked_out.xyz"
    out_file.write_text("dummy xyz content")

    mock_resolve.return_value = str(out_file)

    mlip_mock = MagicMock()
    strategy_mock = MagicMock()
    strategy_mock.calc_prefix = "md"
    strategy_mock.params = {}

    state = EnsembleState(
        configs=["input.xyz"],
        mlip_strategy=mlip_mock,
        structure_gen_strategy=strategy_mock,
        iteration=3,
    )

    new_state = run_mlip_structure_generation(state)
    assert new_state["configs"] == [str(out_file)]
    assert new_state["outfile"] is None
    strategy_mock.generate_new_structures.assert_not_called()
    mock_resolve.assert_called_once_with(
        step_suffix="structure_md", iteration=3, step_counter=1
    )


def test_run_generate_neb_pairs_missing_neb_config():
    """Test run_generate_neb_pairs raises ValueError when neb_config is missing."""
    state = EnsembleState(
        configs=["input.xyz"],
        structure_gen_strategy=NEBGen(params={}),
        calculation_kwargs={},
    )
    with pytest.raises(
        ValueError,
        match="neb_config with 'rxn_constraints_dict' is required for NEB pair generation.",
    ):
        run_generate_neb_pairs(state)


def test_run_topology_relabel_missing_reference_configs():
    """Test run_topology_relabel raises ValueError when reference_configs is missing."""
    state = EnsembleState(
        configs=["input.xyz"], calculation_kwargs={"relabel_check": {}}
    )
    with pytest.raises(ValueError, match="reference_configs not found in gcml_kwargs"):
        run_topology_relabel(state)


@patch("mlipflow.graphflow.nodes.relabel_configs")
@patch("mlipflow.graphflow.nodes.OutputSpec")
@patch("mlipflow.graphflow.nodes.resolve_step_path")
def test_run_topology_relabel_basic(
    mock_resolve, mock_output_spec, mock_relabel, tmp_path
):
    """Test run_topology_relabel normal path logic."""
    ref_file = tmp_path / "ref.xyz"
    ref_file.touch()

    # Mock resolve_step_path to return simple file names for testing
    mock_resolve.side_effect = lambda *args, **kwargs: (
        f"{kwargs.get('step_suffix')}.xyz"
    )

    # Mock relabel_configs to return list of Atoms
    atoms1 = Atoms("H")
    atoms2 = Atoms("He")
    mock_relabel.return_value = ([atoms1], [atoms2])

    state = EnsembleState(
        configs=["input.xyz"],
        calculation_kwargs={
            "relabel_check": {
                "reference_configs": str(ref_file),
                "idx_org": slice(0, None),
                "idx_h": [0],
            }
        },
    )

    new_state = run_topology_relabel(state)
    assert new_state["configs"] == ["known_configs.xyz"]
    assert new_state["unknown_configs"] == ["unknown_configs.xyz"]
    assert new_state["step_counter"] == 2

    # Check that OutputSpec was called to write the output configurations
    mock_output_spec.assert_any_call("known_configs.xyz")
    mock_output_spec.assert_any_call("unknown_configs.xyz")


def test_run_rattle_perturbation_respects_fixatoms_and_seed(tmp_path):
    """Test rattle perturbation displaces active atoms while keeping FixAtoms fixed."""
    src_xyz = Path(__file__).resolve().parent / "data" / "test_data.xyz"
    orig_atoms = read(src_xyz, ":4")
    fixed_indices = list(range(48))
    for at in orig_atoms:
        at.set_constraint(FixAtoms(indices=fixed_indices))

    in_file = tmp_path / "input.xyz"
    write(in_file, orig_atoms)

    cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        state_a = EnsembleState(
            configs=[str(in_file)],
            iteration=1,
            step_counter=1,
            calculation_kwargs={"thermal_perturb": {"sigma": 0.15, "seed": 42}},
        )
        res_a = run_rattle_perturbation(state_a)
        assert res_a["step_counter"] == 2
        out_a = Path(res_a["configs"][0])
        assert out_a.exists()
        assert "rattle_perturb" in out_a.name

        perturbed_a = read(out_a, ":")
        assert len(perturbed_a) == len(orig_atoms)

        for orig, pert in zip(orig_atoms, perturbed_a, strict=False):
            disp = np.linalg.norm(pert.get_positions() - orig.get_positions(), axis=1)
            # Fixed slab atoms must have exact zero displacement
            assert np.all(disp[:48] == 0.0)
            # Active atoms must be displaced
            assert np.all(disp[48:] > 0.0)
            # FixAtoms must survive extxyz serialization for downstream OPTGen
            assert len(pert.constraints) > 0
            assert set(pert.constraints[0].get_indices()) == set(fixed_indices)

        # Same iteration + seed reproduces bit-for-bit
        out_a.unlink()
        res_a_repeat = run_rattle_perturbation(state_a)
        perturbed_repeat = read(res_a_repeat["configs"][0], ":")
        for p1, p2 in zip(perturbed_a, perturbed_repeat, strict=False):
            np.testing.assert_allclose(p1.get_positions(), p2.get_positions())

        # Subsequent iteration uses offset seed -> distinct perturbation
        state_iter2 = EnsembleState(
            configs=[str(in_file)],
            iteration=2,
            step_counter=1,
            calculation_kwargs={"thermal_perturb": {"sigma": 0.15, "seed": 42}},
        )
        res_iter2 = run_rattle_perturbation(state_iter2)
        perturbed_iter2 = read(res_iter2["configs"][0], ":")
        assert not np.allclose(
            perturbed_a[0].get_positions()[48:], perturbed_iter2[0].get_positions()[48:]
        )
    finally:
        os.chdir(cwd)


def test_run_rattle_perturbation_basin_constraints_fallback(tmp_path):
    """Test mandatory fallback to initial_sampling.basin_constraints when frames have no constraints."""
    src_xyz = Path(__file__).resolve().parent / "data" / "test_data.xyz"
    orig_atoms = read(src_xyz, ":3")
    assert all(len(at.constraints) == 0 for at in orig_atoms)

    in_file = tmp_path / "unconstrained.xyz"
    write(in_file, orig_atoms)

    fixed_indices = list(range(48))
    cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        state = EnsembleState(
            configs=[str(in_file)],
            iteration=1,
            step_counter=1,
            calculation_kwargs={
                "initial_sampling": {
                    "basin_constraints": [FixAtoms(indices=fixed_indices)]
                }
            },
        )
        res = run_rattle_perturbation(state)
        perturbed = read(res["configs"][0], ":")

        for orig, pert in zip(orig_atoms, perturbed, strict=False):
            disp = np.linalg.norm(pert.get_positions() - orig.get_positions(), axis=1)
            assert np.all(disp[:48] == 0.0)
            assert np.all(disp[48:] > 0.0)
            assert len(pert.constraints) > 0
            assert set(pert.constraints[0].get_indices()) == set(fixed_indices)
    finally:
        os.chdir(cwd)


def test_run_rattle_perturbation_idempotency_and_validation(tmp_path):
    """Test idempotency guard and input validation on run_rattle_perturbation."""
    with pytest.raises(ValueError, match="No configurations provided in state"):
        run_rattle_perturbation(EnsembleState(configs=[]))

    src_xyz = Path(__file__).resolve().parent / "data" / "test_data.xyz"
    cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        with pytest.raises(ValueError, match="sigma"):
            run_rattle_perturbation(
                EnsembleState(
                    configs=[str(src_xyz)],
                    calculation_kwargs={"thermal_perturb": {"sigma": -0.1}},
                )
            )

        out_dir = tmp_path / "iterations" / "iter_1"
        out_dir.mkdir(parents=True, exist_ok=True)
        existing_file = out_dir / "01_rattle_perturb.xyz"
        existing_file.write_text("existing perturbed content", encoding="utf-8")

        res = run_rattle_perturbation(
            EnsembleState(configs=[str(src_xyz)], iteration=1, step_counter=1)
        )
        assert res["configs"] == [str(Path("iterations/iter_1/01_rattle_perturb.xyz"))]
        assert res["step_counter"] == 2
        assert existing_file.read_text(encoding="utf-8") == "existing perturbed content"
    finally:
        os.chdir(cwd)


def test_run_topology_relabel_preserves_and_accumulates_unknown_configs(tmp_path):
    """Test real GaussianCMLabeller routes rearranged unknown frames to state['unknown_configs']."""
    src_xyz = Path(__file__).resolve().parent / "data" / "test_data.xyz"
    ref_atoms = read(src_xyz, ":")

    # Take 2 known frames + 1 rearranged frame (H-H < 1.0 A -> H2_gas -> 'unknown')
    known_1 = ref_atoms[0].copy()
    known_2 = ref_atoms[1].copy()
    unknown_frame = ref_atoms[0].copy()
    pos = unknown_frame.get_positions()
    pos[76] = pos[75] + np.array([0.74, 0.0, 0.0])
    unknown_frame.set_positions(pos)
    unknown_frame.info["tag_id"] = "novel_h2"

    in_file = tmp_path / "mixed_input.xyz"
    write(in_file, [known_1, known_2, unknown_frame])

    cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        state = EnsembleState(
            configs=[str(in_file)],
            iteration=1,
            step_counter=1,
            calculation_kwargs={
                "relabel_check": {
                    "reference_configs": str(src_xyz),
                    "idx_org": slice(64, None),
                    "idx_h": [75, 76],
                    "sigma_isomer": 50,
                    "sigma_reaction": 10,
                    "threshold_reaction": 0.85,
                }
            },
        )
        res_1 = run_topology_relabel(state)

        known_out = read(res_1["configs"][0], ":")
        assert len(known_out) == 2
        assert all(at.info["species"] != "unknown" for at in known_out)

        assert len(res_1["unknown_configs"]) == 1
        unknown_out = read(res_1["unknown_configs"][0], ":")
        assert len(unknown_out) == 1
        assert unknown_out[0].info["species"] == "unknown"
        assert unknown_out[0].info["tag_id"] == "novel_h2"

        # Second relabel pass in same iteration accumulates rather than overwriting
        res_2 = run_topology_relabel({**res_1, "configs": [str(in_file)]})
        assert len(res_2["unknown_configs"]) == 2
        assert res_2["unknown_configs"][0] != res_2["unknown_configs"][1]
    finally:
        os.chdir(cwd)


def test_merge_configs_includes_unknown_configs_and_handles_empty(tmp_path):
    """Test merge_configs includes non-empty unknown_configs and skips empty files gracefully."""
    src_xyz = Path(__file__).resolve().parent / "data" / "test_data.xyz"
    frames = read(src_xyz, ":4")

    known_a = tmp_path / "pre_collapsed.xyz"
    neb_b = tmp_path / "neb_out.xyz"
    unknown_c = tmp_path / "unknown_nonempty.xyz"
    unknown_empty = tmp_path / "unknown_empty.xyz"

    frames[0].info["origin"] = "pre_0"
    frames[1].info["origin"] = "pre_1"
    frames[2].info["origin"] = "neb_0"
    frames[3].info["origin"] = "unknown_0"
    frames[3].info["species"] = "unknown"

    write(known_a, frames[:2])
    write(neb_b, [frames[2]])
    write(unknown_c, [frames[3]])
    unknown_empty.write_text("", encoding="utf-8")

    cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        # Case 1: Mix of non-empty and empty unknown_configs files
        state = EnsembleState(
            pre_collapsed_configs=[str(known_a)],
            configs=[str(neb_b)],
            unknown_configs=[str(unknown_c), str(unknown_empty)],
            iteration=1,
            step_counter=5,
        )
        merged_state = merge_configs(state)
        merged_atoms = read(merged_state["configs"][0], ":")
        assert len(merged_atoms) == 4
        assert {at.info["origin"] for at in merged_atoms} == {
            "pre_0",
            "pre_1",
            "neb_0",
            "unknown_0",
        }
        assert any(at.info["species"] == "unknown" for at in merged_atoms)

        # Case 2: Only empty unknown_configs file (must not fail)
        state_empty = EnsembleState(
            original_configs=[str(known_a)],
            configs=[str(neb_b)],
            unknown_configs=[str(unknown_empty)],
            iteration=1,
            step_counter=6,
        )
        merged_empty = merge_configs(state_empty)
        merged_empty_atoms = read(merged_empty["configs"][0], ":")
        assert len(merged_empty_atoms) == 3
    finally:
        os.chdir(cwd)


def test_run_mace_fit_requires_nonempty_model_file(tmp_path):
    """Verify run_mace_fit clears result['model_file'] to None unless a non-empty model exists."""
    model_path = tmp_path / "pot_v0.model"
    mock_strategy = MagicMock()
    mock_strategy.model_file = str(model_path)

    # Missing model file after failed fit -> model_file must be explicitly cleared
    state_missing = EnsembleState(
        configs=["train.xyz"],
        outfile=["test.xyz"],
        mlip_strategy=mock_strategy,
        model_file="stale.model",
    )
    res_missing = run_mace_fit(state_missing)
    assert res_missing["model_file"] is None

    # Empty 0-byte model file -> model_file must be explicitly cleared
    model_path.write_text("", encoding="utf-8")
    res_empty = run_mace_fit(
        EnsembleState(
            configs=["train.xyz"], outfile=["test.xyz"], mlip_strategy=mock_strategy
        )
    )
    assert res_empty["model_file"] is None

    # Non-empty model file -> model_file is propagated
    model_path.write_text("trained weights", encoding="utf-8")
    res_ok = run_mace_fit(
        EnsembleState(
            configs=["train.xyz"], outfile=["test.xyz"], mlip_strategy=mock_strategy
        )
    )
    assert res_ok["model_file"] == str(model_path)


def test_structure_generation_compute_uq_defaults(tmp_path):
    """Verify OPTGen/NEBGen default to compute_uq=False (overridable) and MDGen defaults to True."""
    src_xyz = Path(__file__).resolve().parent / "data" / "test_data.xyz"
    in_file = tmp_path / "in.xyz"
    write(in_file, read(src_xyz, ":1"))

    cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        for step_idx, (gen_strat, mlip_gen_kw, expected_compute_uq) in enumerate(
            [
                (OPTGen(params={"steps": 1}), {}, False),
                (NEBGen(params={"steps": 1}), {}, False),
                (OPTGen(params={"steps": 1}), {"compute_uq": True}, True),
                (MDGen(uncertainty_thrs=10.0, params={"steps": 1}), {}, True),
            ],
            start=1,
        ):
            mlip = MACEModel(mlip_name="pot_v0", run_mode="local")
            captured_kw: dict = {}

            def _spy_get_calc(job_name, _captured=captured_kw, **kw):
                _captured.clear()
                _captured.update(kw)
                return ("dummy_calc", [], {})

            mlip.get_calculator = MagicMock(side_effect=_spy_get_calc)
            gen_strat.generate_new_structures = MagicMock(
                side_effect=lambda in_file, out_file, **_kw: write(
                    out_file[0] if isinstance(out_file, list) else out_file,
                    read(in_file[0] if isinstance(in_file, list) else in_file, ":"),
                )
            )

            state = EnsembleState(
                configs=[str(in_file)],
                iteration=1,
                step_counter=step_idx,
                mlip_strategy=mlip,
                structure_gen_strategy=gen_strat,
                uq_file="pot_v0_llpr.pt",
                calculation_kwargs={
                    "mlip_gen": mlip_gen_kw,
                    "uncertainty_selection": {
                        "atom_indices": slice(48, None),
                        "exclude_fixed": False,
                    },
                },
            )
            run_mlip_structure_generation(state)
            assert captured_kw["compute_uq"] is expected_compute_uq
            if expected_compute_uq:
                assert captured_kw["uq_file"] == "pot_v0_llpr.pt"
                assert captured_kw["atom_indices"] == slice(48, None)
                assert captured_kw["exclude_fixed"] is False
    finally:
        os.chdir(cwd)


def test_run_convergence_check_skips_missing_model_and_evaluates_metrics(
    tmp_path, caplog
):
    """Verify run_convergence_check skips on missing model_file (retry-safe) and evaluates metrics otherwise."""
    metrics = {
        6: {"n_atoms": 40, "mae": 0.05, "p90": 0.09, "max_err": 0.14},
        29: {"n_atoms": 120, "mae": 0.02, "p90": 0.04, "max_err": 0.08},
    }

    # 1. Missing model_file with require_model_file=True -> skips without setting converged
    state_missing = EnsembleState(
        configs=["train.xyz"],
        iteration=1,
        element_metrics=metrics,
        calculation_kwargs={"convergence": {"max_element_mae": 0.08}},
    )
    out_skip = run_convergence_check(state_missing)
    assert "converged" not in out_skip
    assert "convergence_report" not in out_skip

    # 2. Existing non-empty model_file -> evaluates and logs table
    model_file = tmp_path / "pot_v1.model"
    model_file.write_text("weights", encoding="utf-8")
    state_pass = EnsembleState(
        configs=["train.xyz"],
        iteration=1,
        model_file=str(model_file),
        element_metrics=metrics,
        calculation_kwargs={
            "convergence": {"max_element_mae": 0.08, "max_element_p90": 0.10}
        },
    )
    caplog.clear()
    with caplog.at_level("INFO"):
        out_pass = run_convergence_check(state_pass)
    assert out_pass["converged"] is True
    assert out_pass["convergence_report"]["failing_elements"] == []
    assert "CONVERGED" in "\n".join(r.message for r in caplog.records)

    # 3. require_model_file=False (zero-selection shortcut) evaluates latest metrics even without model_file
    state_zero_sel_fail = EnsembleState(
        configs=["sel.xyz"],
        iteration=2,
        selected_count=0,
        element_metrics=metrics,
        calculation_kwargs={
            "convergence": {"max_element_p90": {"C": 0.05, "Cu": 0.05}}
        },
    )
    out_fail = run_convergence_check(state_zero_sel_fail, require_model_file=False)
    assert out_fail["converged"] is False
    assert out_fail["convergence_report"]["failing_elements"] == ["C"]


def test_switch_to_pathmd_generation_forwards_uq_threshold_and_key():
    """Verify switch_to_pathmd_generation preserves default None/MACE_max_uq_p90 and forwards configured UQ settings."""
    # Default: uq_threshold=None, uq_key="MACE_max_uq_p90"
    state_default = EnsembleState(configs=["in.xyz"], calculation_kwargs={})
    res_default = switch_to_pathmd_generation(state_default)
    strat_default = res_default["structure_gen_strategy"]
    assert isinstance(strat_default, MDGen)
    assert strat_default.uq_threshold is None
    assert strat_default.uq_key == "MACE_max_uq_p90"

    # Configured in initial_sampling
    state_init = EnsembleState(
        configs=["in.xyz"],
        calculation_kwargs={
            "initial_sampling": {
                "uq_threshold": 0.25,
                "uq_key": "MACE_max_uq",
                "neb__structure_gen_params": {"steps": 10},
            }
        },
    )
    res_init = switch_to_pathmd_generation(state_init)
    strat_init = res_init["structure_gen_strategy"]
    assert isinstance(strat_init, MDGen)
    assert strat_init.uq_threshold == 0.25
    assert strat_init.uq_key == "MACE_max_uq"


def test_analyse_neb_pathways_forwards_show_uq_and_force_tol_fallback(tmp_path):
    """Verify analyse_neb_pathways forwards show_uq and falls back to uncertainty_selection.force_tol_eVA."""
    dummy_xyz = tmp_path / "neb_path.xyz"
    dummy_xyz.write_text("", encoding="utf-8")

    mock_analyzer = MagicMock()
    mock_analyzer.save_plots.return_value = {
        "multiple_pathways": [],
        "mep_pathways": [],
        "fmax_distribution": [],
    }

    cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        # 1. Default show_uq=True and force_tol_eVA fallback from uncertainty_selection
        state_fb = EnsembleState(
            configs=[str(dummy_xyz)],
            iteration=1,
            step_counter=5,
            calculation_kwargs={
                "uncertainty_selection": {"force_tol_eVA": 0.12},
                "neb_analysis": {"prefixes": ("MACE", "DFT")},
            },
        )
        with patch("mlipflow.core.NEBAnalysis.from_file", return_value=mock_analyzer):
            analyse_neb_pathways(state_fb)
        kw_fb = mock_analyzer.save_plots.call_args.kwargs
        assert kw_fb["show_uq"] is True
        assert kw_fb["force_tol_eVA"] == 0.12

        # 2. Explicit overrides in neb_analysis take precedence
        mock_analyzer.save_plots.reset_mock()
        state_exp = EnsembleState(
            configs=[str(dummy_xyz)],
            iteration=1,
            step_counter=6,
            calculation_kwargs={
                "uncertainty_selection": {"force_tol_eVA": 0.12},
                "neb_analysis": {"show_uq": False, "force_tol_eVA": 0.08},
            },
        )
        with patch("mlipflow.core.NEBAnalysis.from_file", return_value=mock_analyzer):
            analyse_neb_pathways(state_exp)
        kw_exp = mock_analyzer.save_plots.call_args.kwargs
        assert kw_exp["show_uq"] is False
        assert kw_exp["force_tol_eVA"] == 0.08
    finally:
        os.chdir(cwd)


def test_structure_generation_dual_mace_d3_tags_and_stale_d3_cleanup(tmp_path):
    """Verify OPTGen with dispersion=True renames last_op__* to MACED3_* preserving MACE_*, while dispersion=False strips stale MACED3_*."""
    in_at = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]])
    in_file = tmp_path / "in.xyz"
    write(in_file, [in_at])

    cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        # 1. dispersion=True -> MACELLPRCalculator recipe -> last_op__* renamed to MACED3_*, raw MACE_* preserved
        mlip_d3 = MACEModel(mlip_name=str(tmp_path / "pot_v0"), run_mode="local")
        gen_d3 = OPTGen(params={"steps": 1})

        def _fake_opt_d3(in_file, out_file, **_kw):
            at = read(in_file[0] if isinstance(in_file, list) else in_file)
            at.info["MACE_energy"] = -10.0
            at.arrays["MACE_forces"] = np.full((2, 3), 0.5)
            at.info["last_op__optimize_energy"] = -10.6
            at.arrays["last_op__optimize_forces"] = np.full((2, 3), 0.8)
            write(out_file[0] if isinstance(out_file, list) else out_file, [at])

        gen_d3.generate_new_structures = MagicMock(side_effect=_fake_opt_d3)
        state_d3 = EnsembleState(
            configs=[str(in_file)],
            iteration=1,
            step_counter=1,
            mlip_strategy=mlip_d3,
            structure_gen_strategy=gen_d3,
            calculation_kwargs={"mlip_gen": {"dispersion": True}},
        )
        res_d3 = run_mlip_structure_generation(state_d3)
        out_d3 = read(res_d3["configs"][0])
        assert out_d3.info["MACE_energy"] == pytest.approx(-10.0)
        assert out_d3.info["MACED3_energy"] == pytest.approx(-10.6)
        assert "last_op__optimize_energy" not in out_d3.info
        np.testing.assert_allclose(out_d3.arrays["MACE_forces"], 0.5)
        np.testing.assert_allclose(out_d3.arrays["MACED3_forces"], 0.8)

        # 2. dispersion=False -> raw MACECalculator recipe -> last_op__* renamed to MACE_* AND stale MACED3_* stripped
        mlip_nod3 = MACEModel(mlip_name=str(tmp_path / "pot_v0"), run_mode="local")
        gen_nod3 = OPTGen(params={"steps": 1})

        def _fake_opt_nod3(in_file, out_file, **_kw):
            at = read(in_file[0] if isinstance(in_file, list) else in_file)
            at.info["MACED3_energy"] = -999.0
            at.arrays["MACED3_forces"] = np.full((2, 3), 9.0)
            at.info["last_op__optimize_energy"] = -10.1
            at.arrays["last_op__optimize_forces"] = np.full((2, 3), 0.3)
            write(out_file[0] if isinstance(out_file, list) else out_file, [at])

        gen_nod3.generate_new_structures = MagicMock(side_effect=_fake_opt_nod3)
        state_nod3 = EnsembleState(
            configs=[str(in_file)],
            iteration=1,
            step_counter=2,
            mlip_strategy=mlip_nod3,
            structure_gen_strategy=gen_nod3,
            calculation_kwargs={"mlip_gen": {"dispersion": False}},
        )
        res_nod3 = run_mlip_structure_generation(state_nod3)
        out_nod3 = read(res_nod3["configs"][0])
        assert out_nod3.info["MACE_energy"] == pytest.approx(-10.1)
        assert "MACED3_energy" not in out_nod3.info
        assert "MACED3_forces" not in out_nod3.arrays
        np.testing.assert_allclose(out_nod3.arrays["MACE_forces"], 0.3)
    finally:
        os.chdir(cwd)


def test_run_post_fit_calibration_dispersion_defaults_and_single_loader(tmp_path):
    """Verify run_post_fit_calibration defaults dispersion to dft_scf.dftd3 (False) and loads a single MACELLPRCalculator when dispersion=True."""
    model_file = tmp_path / "pot_v0.model"
    model_file.write_text("weights", encoding="utf-8")
    train_xyz = tmp_path / "train.xyz"
    test_xyz = tmp_path / "test.xyz"
    at = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]])
    at.arrays["DFT_forces"] = np.zeros((2, 3))
    write(train_xyz, [at])
    write(test_xyz, [at])

    mlip = MACEModel(mlip_name=str(tmp_path / "pot_v0"), run_mode="local")
    captured: list[tuple[object, object]] = []

    def _fake_fit(self, *args, **kwargs):
        _ = args, kwargs

    def _fake_cal(self, *args, **kwargs):
        _ = args
        captured.append((kwargs.get("mace_calc"), kwargs.get("force_calc")))
        return {
            "per_element": {
                1: {
                    "n_atoms": 2,
                    "mae": 0.01,
                    "p90": 0.02,
                    "max_err": 0.03,
                    "spearman": 1.0,
                }
            }
        }

    def _fake_save(self, path):
        Path(path).write_text("pt", encoding="utf-8")

    # 1. Default (dft_scf.dftd3 absent -> dispersion=False): uses MACECalculator, not MACELLPRCalculator
    state_default = EnsembleState(
        configs=[str(train_xyz)],
        last_training_configs=[str(train_xyz)],
        last_test_configs=[str(test_xyz)],
        model_file=str(model_file),
        mlip_strategy=mlip,
        calculation_kwargs={"mlip_sp": {"dispersion": True}},
    )
    with (
        patch(
            "mlipflow.graphflow.nodes.MACECalculator", return_value="raw_mace_calc"
        ) as mock_mace,
        patch.object(PerElementLLPR, "fit", new=_fake_fit),
        patch.object(PerElementLLPR, "calibrate", new=_fake_cal),
        patch.object(PerElementLLPR, "save", new=_fake_save),
    ):
        run_post_fit_calibration(state_default)
    mock_mace.assert_called_once()
    assert captured[-1] == ("raw_mace_calc", "raw_mace_calc")

    # 2. dft_scf.dftd3=True -> dispersion=True -> single MACELLPRCalculator instance for both mace_calc and force_calc
    captured.clear()
    state_d3 = EnsembleState(
        configs=[str(train_xyz)],
        last_training_configs=[str(train_xyz)],
        last_test_configs=[str(test_xyz)],
        model_file=str(model_file),
        mlip_strategy=mlip,
        calculation_kwargs={"dft_scf": {"dftd3": True}},
    )
    with (
        patch("mlipflow.graphflow.nodes.MACECalculator") as mock_mace_unused,
        patch.object(PerElementLLPR, "fit", new=_fake_fit),
        patch.object(PerElementLLPR, "calibrate", new=_fake_cal),
        patch.object(PerElementLLPR, "save", new=_fake_save),
    ):
        run_post_fit_calibration(state_d3)
    mock_mace_unused.assert_not_called()
    m_calc, f_calc = captured[-1]
    assert isinstance(m_calc, MACELLPRCalculator)
    assert m_calc is f_calc
    assert m_calc.dispersion is True
    assert m_calc.compute_uq is False
    assert m_calc.record_raw_mace is False


def test_run_mlip_sp_raises_on_empty_output_and_warns_on_partial(tmp_path, caplog):
    """Verify run_mlip_sp fails fast when 0 configs are produced and warns on partial drop."""
    in_xyz = tmp_path / "in.xyz"
    write(in_xyz, [Atoms("H"), Atoms("H")])
    mlip = MACEModel(mlip_name=str(tmp_path / "pot_v0"), run_mode="local")
    mlip.remote_info = None
    mlip.get_calculator = MagicMock(return_value=("dummy_calc", [], {}))

    cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        # 1. Total failure: run_single_point writes nothing -> RuntimeError
        state_empty = EnsembleState(
            configs=[str(in_xyz)], iteration=1, step_counter=1, mlip_strategy=mlip
        )
        with (
            patch("mlipflow.graphflow.nodes.run_single_point"),
            pytest.raises(RuntimeError, match="0 of 2"),
        ):
            run_mlip_sp(state_empty)

        # 2. Partial drop: 1 of 2 configs written -> logs warning and continues
        def _partial_sp(out_file, **_kw):
            target = out_file[0] if isinstance(out_file, list) else out_file
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            write(target, [Atoms("H")])

        state_partial = EnsembleState(
            configs=[str(in_xyz)], iteration=1, step_counter=2, mlip_strategy=mlip
        )
        with (
            caplog.at_level(logging.WARNING, logger="mlipflow.graphflow.nodes"),
            patch("mlipflow.graphflow.nodes.run_single_point", side_effect=_partial_sp),
        ):
            res = run_mlip_sp(state_partial)
        assert Path(res["configs"][0]).exists()
        assert any("1 of 2" in rec.message for rec in caplog.records)
    finally:
        os.chdir(cwd)


def test_run_post_fit_calibration_falls_back_to_mlip_strategy_model_file(tmp_path):
    """Verify run_post_fit_calibration uses mlip_strategy.model_file when state['model_file'] is unset."""
    model_file = tmp_path / "pot_v0.model"
    model_file.write_text("weights", encoding="utf-8")
    train_xyz = tmp_path / "train.xyz"
    test_xyz = tmp_path / "test.xyz"
    at = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]])
    at.arrays["DFT_forces"] = np.zeros((2, 3))
    write(train_xyz, [at])
    write(test_xyz, [at])

    mlip = MACEModel(mlip_name=str(tmp_path / "pot_v0"), run_mode="local")
    state = EnsembleState(
        configs=[str(train_xyz)], outfile=[str(test_xyz)], mlip_strategy=mlip
    )
    with (
        patch("mlipflow.graphflow.nodes.MACECalculator", return_value="raw_mace"),
        patch.object(PerElementLLPR, "fit", return_value=None),
        patch.object(
            PerElementLLPR,
            "calibrate",
            return_value={
                "per_element": {
                    1: {"n_atoms": 2, "mae": 0.01, "p90": 0.02, "max_err": 0.03}
                }
            },
        ),
        patch.object(
            PerElementLLPR,
            "save",
            side_effect=lambda p: Path(p).write_text("pt", encoding="utf-8"),
        ),
    ):
        res = run_post_fit_calibration(state)
    assert res["uq_file"] == mlip.uq_file
    assert Path(res["uq_file"]).exists()


def _run_post_fit_with_stubs(state):
    with (
        patch("mlipflow.graphflow.nodes.MACECalculator", return_value="raw_mace"),
        patch.object(PerElementLLPR, "fit", return_value=None),
        patch.object(
            PerElementLLPR,
            "calibrate",
            return_value={
                "per_element": {
                    1: {"n_atoms": 2, "mae": 0.01, "p90": 0.02, "max_err": 0.03}
                }
            },
        ),
        patch.object(
            PerElementLLPR,
            "save",
            side_effect=lambda p: Path(p).write_text("pt", encoding="utf-8"),
        ),
    ):
        return run_post_fit_calibration(state)


def _post_fit_inputs(tmp_path, name):
    model_file = tmp_path / f"{name}.model"
    model_file.write_text("weights", encoding="utf-8")
    xyz = tmp_path / "data.xyz"
    at = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]])
    at.arrays["DFT_forces"] = np.zeros((2, 3))
    write(xyz, [at])
    return xyz, MACEModel(mlip_name=str(tmp_path / name), run_mode="local")


def test_run_post_fit_calibration_ignores_carried_forward_state_uq_file(tmp_path):
    """Verify a new model saves to its own calibration path, not the previous iteration's."""
    xyz, mlip = _post_fit_inputs(tmp_path, "pot_v1")
    stale = tmp_path / "pot_v0_llpr.pt"
    stale.write_text("old", encoding="utf-8")
    state = EnsembleState(
        configs=[str(xyz)], outfile=[str(xyz)], mlip_strategy=mlip, uq_file=str(stale)
    )
    res = _run_post_fit_with_stubs(state)
    assert res["uq_file"] == mlip.uq_file
    assert Path(res["uq_file"]).name == "pot_v1_llpr.pt"
    assert stale.read_text(encoding="utf-8") == "old"


def test_run_post_fit_calibration_refreshes_explicit_override(tmp_path):
    """Verify an explicit uncertainty_selection uq_file override receives the new calibration."""
    xyz, mlip = _post_fit_inputs(tmp_path, "pot_v1")
    override = tmp_path / "override_llpr.pt"
    override.write_text("old", encoding="utf-8")
    state = EnsembleState(
        configs=[str(xyz)],
        outfile=[str(xyz)],
        mlip_strategy=mlip,
        calculation_kwargs={"uncertainty_selection": {"uq_file": str(override)}},
    )
    res = _run_post_fit_with_stubs(state)
    assert res["uq_file"] == str(override)
    assert override.read_text(encoding="utf-8") == "pt"
    assert mlip.uq_file == str(override)


def test_setup_logging_switches_to_requested_file(tmp_path):
    """Verify an explicit log_file replaces a handler writing elsewhere."""
    pkg_logger = logging.getLogger("mlipflow")
    orig_handlers = list(pkg_logger.handlers)
    first, second = tmp_path / "a.log", tmp_path / "b.log"
    try:
        for h in list(pkg_logger.handlers):
            pkg_logger.removeHandler(h)
        setup_logging(log_file=first)
        setup_logging(log_file=second)
        targets = [
            h.baseFilename
            for h in pkg_logger.handlers
            if getattr(h, "_mlipflow_file_handler", False)
        ]
        assert targets == [str(second.resolve())]
    finally:
        for h in list(pkg_logger.handlers):
            if getattr(h, "_mlipflow_file_handler", False) or getattr(
                h, "_mlipflow_stream_handler", False
            ):
                h.close()
            pkg_logger.removeHandler(h)
        for h in orig_handlers:
            pkg_logger.addHandler(h)


def test_run_convergence_check_hydrates_metrics_from_artefact(tmp_path):
    """Verify zero-selection iterations read element_metrics from the saved calibration."""
    from mlipflow.graphflow.nodes import run_convergence_check

    uq_pt = tmp_path / "pot_v0_llpr.pt"
    uq_pt.write_text("pt", encoding="utf-8")
    metrics = {1: {"n_atoms": 2, "mae": 0.01, "p90": 0.02, "max_err": 0.03}}
    stub = MagicMock()
    stub.element_metrics = metrics
    state = EnsembleState(
        configs=["in.xyz"], calculation_kwargs={}, selected_count=0, uq_file=str(uq_pt)
    )
    with patch.object(PerElementLLPR, "load", return_value=stub):
        res = run_convergence_check(state, require_model_file=False)
    assert res["element_metrics"] == metrics
    assert "missing or empty" not in str(res["convergence_report"])


def test_run_convergence_check_without_artefact_reports_missing_metrics():
    """Verify absent metrics and artefact still degrade to a non-converged report."""
    from mlipflow.graphflow.nodes import run_convergence_check

    res = run_convergence_check(
        EnsembleState(configs=["in.xyz"], calculation_kwargs={}),
        require_model_file=False,
    )
    assert res["converged"] is False
    assert "element_metrics" not in res


def test_rematch_passes_active_prefix_to_cleanup(tmp_path):
    """Verify rematch cleanup targets the active prefix so raw MACE_* keys survive."""
    from mlipflow.graphflow.nodes import run_rematch_basin_collapse

    mlip = MACEModel(mlip_name=str(tmp_path / "pot_v0"), run_mode="local")
    state = EnsembleState(configs=["in.xyz"], mlip_strategy=mlip)
    with (
        patch("mlipflow.graphflow.nodes.ConfigSet", return_value=[]),
        patch(
            "mlipflow.graphflow.nodes.check_maxforce_and_cleanarrays", return_value=[]
        ) as clean,
    ):
        run_rematch_basin_collapse(state)
    assert clean.call_args.kwargs["target_prefix"] == "MACED3_"


def test_setup_logging_implicit_file_oserror_and_host_logging(tmp_path, monkeypatch):
    """Verify implicit file logging never raises and yields to host root handlers."""
    pkg_logger = logging.getLogger("mlipflow")
    orig_handlers = list(pkg_logger.handlers)
    root = logging.getLogger()
    try:
        for h in list(pkg_logger.handlers):
            pkg_logger.removeHandler(h)

        bad_log = tmp_path / "missing_dir" / "LOG.log"
        monkeypatch.setenv("MLIPFLOW_LOG_FILE", str(bad_log))
        setup_logging()  # implicit: must not raise
        assert not any(
            getattr(h, "_mlipflow_file_handler", False) for h in pkg_logger.handlers
        )
        with pytest.raises(FileNotFoundError, match="missing_dir"):
            setup_logging(log_file=bad_log)  # explicit: still raises
        monkeypatch.delenv("MLIPFLOW_LOG_FILE")

        host = logging.StreamHandler()
        root.addHandler(host)
        try:
            for h in list(pkg_logger.handlers):
                pkg_logger.removeHandler(h)
            monkeypatch.chdir(tmp_path)
            setup_logging()
            assert not any(
                getattr(h, "_mlipflow_file_handler", False) for h in pkg_logger.handlers
            )
        finally:
            root.removeHandler(host)
    finally:
        for h in list(pkg_logger.handlers):
            h.close()
            pkg_logger.removeHandler(h)
        for h in orig_handlers:
            pkg_logger.addHandler(h)


def test_validate_llpr_artefact(tmp_path):
    """Verify validate_llpr_artefact resolves uq_file and rejects missing or 0-byte artefacts."""
    mlip = MACEModel(mlip_name=str(tmp_path / "pot_v0"), run_mode="local")

    # Missing default .pt -> FileNotFoundError
    with pytest.raises(FileNotFoundError, match="pot_v0_llpr.pt"):
        validate_llpr_artefact(EnsembleState(configs=["in.xyz"], mlip_strategy=mlip))

    # Empty (0-byte) .pt -> FileNotFoundError
    empty_pt = tmp_path / "empty_llpr.pt"
    empty_pt.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="empty_llpr.pt"):
        validate_llpr_artefact(
            EnsembleState(
                configs=["in.xyz"],
                mlip_strategy=mlip,
                calculation_kwargs={
                    "uncertainty_selection": {"uq_file": str(empty_pt)}
                },
            )
        )

    # Valid non-empty .pt via uncertainty_selection override -> succeeds and populates state['uq_file']
    valid_pt = tmp_path / "valid_llpr.pt"
    valid_pt.write_text("calibrated", encoding="utf-8")
    out_state = validate_llpr_artefact(
        EnsembleState(
            configs=["in.xyz"],
            mlip_strategy=mlip,
            calculation_kwargs={"uncertainty_selection": {"uq_file": str(valid_pt)}},
        )
    )
    assert out_state["uq_file"] == str(valid_pt)


def test_setup_logging_idempotent_and_caplog_compatible(tmp_path, caplog):
    """Verify setup_logging configures mlipflow logger idempotently and preserves caplog."""
    pkg_logger = logging.getLogger("mlipflow")
    orig_handlers = list(pkg_logger.handlers)
    orig_level = pkg_logger.level
    orig_propagate = pkg_logger.propagate

    log_path = tmp_path / "mlipflow_test.log"
    try:
        for h in list(pkg_logger.handlers):
            pkg_logger.removeHandler(h)

        # Simulate a third-party library already installing a root handler
        root_logger = logging.getLogger()
        dummy_root_handler = logging.NullHandler()
        root_logger.addHandler(dummy_root_handler)
        try:
            configured = setup_logging(log_file=log_path)
            setup_logging(log_file=log_path)
            assert configured is pkg_logger
            assert pkg_logger.propagate is True

            file_handlers = [
                h
                for h in pkg_logger.handlers
                if getattr(h, "_mlipflow_file_handler", False)
            ]
            assert len(file_handlers) == 1

            test_logger = logging.getLogger("mlipflow.test_setup_logging")
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="mlipflow"):
                test_logger.info("observability_check_message")

            assert "observability_check_message" in log_path.read_text(encoding="utf-8")
            assert any(
                "observability_check_message" in rec.message for rec in caplog.records
            )
        finally:
            root_logger.removeHandler(dummy_root_handler)
    finally:
        for h in list(pkg_logger.handlers):
            if getattr(h, "_mlipflow_file_handler", False) or getattr(
                h, "_mlipflow_stream_handler", False
            ):
                h.close()
            pkg_logger.removeHandler(h)
        for h in orig_handlers:
            pkg_logger.addHandler(h)
        pkg_logger.setLevel(orig_level)
        pkg_logger.propagate = orig_propagate


def test_switch_to_generation_does_not_mutate_input_state():
    """Verify switch_to_*_generation shallow-copies calculation_kwargs without in-place mutation."""
    from mlipflow.graphflow.nodes import (
        switch_to_opt_generation,
        switch_to_pathmd_generation,
    )

    orig_calc_kwargs = {
        "mlip_gen": {"dispersion": False, "tag": "orig"},
        "neb__mlip_gen": {"dispersion": True, "tag": "neb"},
        "opt__mlip_gen": {"dispersion": False, "tag": "opt"},
    }
    state = EnsembleState(configs=["in.xyz"], calculation_kwargs=orig_calc_kwargs)

    neb_state = switch_to_neb_generation(state)
    assert orig_calc_kwargs["mlip_gen"] == {"dispersion": False, "tag": "orig"}
    assert neb_state["calculation_kwargs"] is not orig_calc_kwargs
    assert neb_state["calculation_kwargs"]["mlip_gen"] == {
        "dispersion": True,
        "tag": "neb",
    }

    opt_state = switch_to_opt_generation(neb_state)
    assert neb_state["calculation_kwargs"]["mlip_gen"] == {
        "dispersion": True,
        "tag": "neb",
    }
    assert opt_state["calculation_kwargs"]["mlip_gen"] == {
        "dispersion": False,
        "tag": "opt",
    }

    md_state = switch_to_pathmd_generation(opt_state)
    assert opt_state["calculation_kwargs"]["mlip_gen"] == {
        "dispersion": False,
        "tag": "opt",
    }
    assert md_state["calculation_kwargs"]["mlip_gen"] == {
        "dispersion": True,
        "tag": "neb",
    }


def test_count_configs_and_xyz_header_scan(tmp_path):
    """Verify lightweight XYZ frame counting and conflict-key header scanning."""
    from mlipflow.core.single_point import _xyz_file_may_have_keys
    from mlipflow.utils._helpers import count_configs

    clean_xyz = tmp_path / "clean.xyz"
    at1 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.8]])
    at2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.9]])
    write(clean_xyz, [at1, at2])

    assert count_configs(str(clean_xyz)) == 2
    assert count_configs([str(clean_xyz), str(clean_xyz)]) == 4
    assert (
        _xyz_file_may_have_keys(
            clean_xyz, ("MACE_energy", "MACE_stress", "MACE_forces")
        )
        is False
    )

    dirty_xyz = tmp_path / "dirty.xyz"
    at2.info["MACE_energy"] = -1.23
    write(dirty_xyz, [at1, at2])
    assert count_configs(str(dirty_xyz)) == 2
    assert (
        _xyz_file_may_have_keys(
            dirty_xyz, ("MACE_energy", "MACE_stress", "MACE_forces")
        )
        is True
    )
