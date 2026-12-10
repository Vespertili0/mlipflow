from __future__ import annotations

import os

from mlipflow.core.md_nvt import _get_temperature
from mlipflow.core.single_point import run_single_point
from mlipflow.strategies.mlip import MACEModel


def test_get_temperature_profiles():
    """Verify _get_temperature handles scalars, list/tuple ramps, and stage dicts."""
    # Scalar constant temperature
    res_scalar = _get_temperature(300.0, temperature_tau=100.0, steps=100)
    assert len(res_scalar) == 1
    assert res_scalar[0]["T_i"] == 300.0
    assert res_scalar[0]["T_f"] == 300.0

    # List / tuple ramp must not be double-wrapped
    res_ramp = _get_temperature([300.0, 600.0], temperature_tau=100.0, steps=100)
    assert len(res_ramp) == 1
    assert res_ramp[0]["T_i"] == 300.0
    assert res_ramp[0]["T_f"] == 600.0
    assert res_ramp[0]["n_stages"] == 10

    res_tuple = _get_temperature((300.0, 600.0, 5), temperature_tau=100.0, steps=100)
    assert res_tuple[0]["T_i"] == 300.0
    assert res_tuple[0]["T_f"] == 600.0
    assert res_tuple[0]["n_stages"] == 5

    # Single dict stage should be wrapped into a 1-element list
    single_dict = {"T_i": 300.0, "T_f": 500.0, "traj_frac": 1.0}
    res_dict = _get_temperature(single_dict, temperature_tau=100.0, steps=100)
    assert isinstance(res_dict, list)
    assert len(res_dict) == 1
    assert res_dict[0]["T_i"] == 300.0
    assert res_dict[0]["n_stages"] == 10


def test_mace_for_single_point_energy(tmp_path):
    """Test MACEModel's single_point_energy method."""
    test_dir = os.path.dirname(os.path.abspath(__file__))
    in_file = os.path.join(test_dir, "data", "test_data.xyz")
    mlip_name = os.path.join(test_dir, "data", "mace_test")
    mace_model = MACEModel(mlip_name=mlip_name, run_mode="local")
    out_file = tmp_path / "test_output.xyz"
    run_single_point(
        in_file=in_file,
        out_file=str(out_file),
        output_prefix=mace_model.mlip_prefix,
        calculator=mace_model.get_calculator(job_name="MP_"),
    )
    assert out_file.exists()


def test_subselect_from_traj_last_converged():
    """Verify subselect_from_traj('last_converged') handles current and legacy keys."""
    from ase import Atoms

    from mlipflow.core.relaxation_fire import subselect_from_traj

    a_conv = Atoms("H")
    a_conv.info["optimize_last_status"] = "converged"
    a_unconv = Atoms("H")
    a_unconv.info["optimize_last_status"] = "unconverged"
    a_exc = Atoms("H")
    a_exc.info["optimize_last_status"] = "exception"
    a_legacy = Atoms("H")
    a_legacy.info["optimize_config_type"] = "optimize_last_converged"

    assert subselect_from_traj([Atoms("H"), a_conv], "last_converged") is a_conv
    assert subselect_from_traj([Atoms("H"), a_unconv], "last_converged") is None
    assert subselect_from_traj([Atoms("H"), a_exc], "last_converged") is None
    assert subselect_from_traj([Atoms("H"), a_legacy], "last_converged") is a_legacy


def test_gaussian_cm_labeller_subblock_and_single_mic_call():
    """Verify sub-block CM matches full NxN CM and computes MIC distances once per frame."""
    import numpy as np
    from ase import Atoms

    from mlipflow.data.labeller import GaussianCMLabeller

    def _make_slab_frame(h_z: float, c_shift: float = 0.0) -> Atoms:
        # 4 Cu slab atoms + 2 C organic atoms + 2 H atoms
        positions = [
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [0.0, 2.5, 0.0],
            [2.5, 2.5, 0.0],
            [1.0 + c_shift, 1.0, 2.0],
            [2.2 + c_shift, 1.0, 2.0],
            [1.0 + c_shift, 1.0, 2.0 + h_z],
            [4.0, 4.0, 4.0],
        ]
        return Atoms("Cu4C2H2", positions=positions, cell=[6.0, 6.0, 12.0], pbc=True)

    ref_a = _make_slab_frame(h_z=1.1, c_shift=0.0)
    ref_b = _make_slab_frame(h_z=1.1, c_shift=0.8)
    refs = {"iso_A": ref_a, "iso_B": ref_b}
    idx_org = slice(4, 6)
    idx_h = slice(6, 8)

    labeller = GaussianCMLabeller(refs, idx_org=idx_org, idx_h=idx_h)

    # Full NxN CM reference calculation
    def _full_cm(atoms: Atoms) -> np.ndarray:
        nums = atoms.get_atomic_numbers()
        d = atoms.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        cm = (nums[:, None] * nums[None, :]) / d
        np.fill_diagonal(cm, 0.5 * (nums**2.4))
        return cm

    for label, ref_at in refs.items():
        cm_ref = _full_cm(ref_at)
        np.testing.assert_allclose(
            labeller.ref_blocks[label]["isomer_block"],
            cm_ref[4:6, 4:6],
            rtol=0,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            labeller.ref_blocks[label]["reaction_block"],
            cm_ref[4:6, 6:8],
            rtol=0,
            atol=1e-15,
        )

    probe = _make_slab_frame(h_z=1.12, c_shift=0.02)
    probe_h2 = _make_slab_frame(h_z=1.1, c_shift=0.0)
    probe_h2.positions[7] = probe_h2.positions[6] + [0.0, 0.0, 0.74]

    # Single MIC distance call per match_by_topology / evaluate_frame
    orig_get_all_distances = Atoms.get_all_distances
    mic_calls = 0

    def _counting_distances(self, mic=False, vector=False):
        nonlocal mic_calls
        if mic:
            mic_calls += 1
        return orig_get_all_distances(self, mic=mic, vector=vector)

    orig_fn = Atoms.get_all_distances
    Atoms.get_all_distances = _counting_distances
    try:
        mic_calls = 0
        assert labeller.match_by_topology(probe) == "iso_A"
        assert mic_calls == 1

        mic_calls = 0
        eval_topo = labeller.evaluate_frame(probe, use_topology=True)
        assert mic_calls == 1

        mic_calls = 0
        eval_full = labeller.evaluate_frame(probe, use_topology=False)
        assert mic_calls == 1
    finally:
        Atoms.get_all_distances = orig_fn

    assert labeller.match_config(probe) == "iso_A"
    assert labeller.match_by_topology(probe_h2) == "unknown"

    # Exact probability and similarity equivalence against full NxN CM
    cm_probe = _full_cm(probe)
    iso_p = cm_probe[4:6, 4:6]
    rxn_p = cm_probe[4:6, 6:8]
    expected_sims = {}
    for label, ref_at in refs.items():
        cm_r = _full_cm(ref_at)
        s_iso = float(
            np.exp(-np.sum((iso_p - cm_r[4:6, 4:6]) ** 2) / labeller._denom_isomer)
        )
        s_rxn = float(
            np.exp(-np.sum((rxn_p - cm_r[4:6, 6:8]) ** 2) / labeller._denom_reaction)
        )
        expected_sims[label] = s_iso * s_rxn
    tot = sum(expected_sims.values()) + 1e-12
    for label in refs:
        assert eval_full["similarities"][label] == expected_sims[label]
        assert eval_full["probabilities"][label] == expected_sims[label] / tot
    assert eval_topo["topology"] == (4,)
