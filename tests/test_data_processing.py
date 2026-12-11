from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.io import read, write

from mlipflow.data.processing import (
    check_maxforce_and_cleanarrays,
    split_success_failed_configs,
    update_configset_tag,
)


def test_check_maxforce_and_cleanarrays(tmp_path):
    """Test check_maxforce_and_cleanarrays."""
    # Create dummy atoms
    atoms_low = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
    atoms_low.info["DFT_energy"] = -10.0
    atoms_low.arrays["DFT_forces"] = np.array([[0.1, 0.1, 0.1], [-0.1, -0.1, -0.1]])
    # Add dummy keys that are expected to be present or filtered
    atoms_low.arrays["last_op__md_forces"] = np.array(
        [[0.1, 0.1, 0.1], [-0.1, -0.1, -0.1]]
    )
    atoms_low.info["last_op__md_energy"] = -10.0
    atoms_low.set_tags([0, 0])

    atoms_high = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
    atoms_high.info["DFT_energy"] = -5.0
    atoms_high.set_tags([0, 0])
    atoms_high.arrays["DFT_forces"] = np.array([[100.0, 0.0, 0.0], [-100.0, 0.0, 0.0]])
    atoms_high.arrays["last_op__md_forces"] = np.array(
        [[0.1, 0.1, 0.1], [-0.1, -0.1, -0.1]]
    )
    atoms_high.info["last_op__md_energy"] = -5.0

    in_file = tmp_path / "test_maxforce.xyz"
    out_file = tmp_path / "cleaned.xyz"

    write(in_file, [atoms_low, atoms_high])

    check_maxforce_and_cleanarrays(
        in_file=str(in_file),
        out_file=str(out_file),
        mlip_prefix="MACE",
        calc="md",
        max_force=10.0,
    )

    cleaned_atoms = read(str(out_file), ":")
    assert len(cleaned_atoms) == 1
    assert cleaned_atoms[0].info["DFT_energy"] == -10.0
    # Check if keys are renamed
    assert "MACE_forces" in cleaned_atoms[0].arrays
    assert "MACE_energy" in cleaned_atoms[0].info


def test_check_maxforce_and_cleanarrays_dual_d3_priority_and_safe_rename(tmp_path):
    """Verify MACED3_forces takes priority over MACE_forces, safe rename avoids mislabeling dispersion-free re-opts, and drop_keys removes stale keys."""
    # 1. MACED3_forces > max_force drops frame even if raw MACE_forces <= max_force
    at_d3_high = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
    at_d3_high.info["MACE_energy"] = -10.0
    at_d3_high.info["MACED3_energy"] = -10.5
    at_d3_high.arrays["MACE_forces"] = np.full((2, 3), 0.5)
    at_d3_high.arrays["MACED3_forces"] = np.full((2, 3), 25.0)

    # 2. Dual-recorded frame with last_op__optimize_* AND existing MACED3_* preserves raw MACE_*
    at_dual = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
    at_dual.info["MACE_energy"] = -10.0
    at_dual.info["MACED3_energy"] = -10.5
    at_dual.info["last_op__optimize_energy"] = -10.5
    at_dual.arrays["MACE_forces"] = np.full((2, 3), 0.5)
    at_dual.arrays["MACED3_forces"] = np.full((2, 3), 0.7)
    at_dual.arrays["last_op__optimize_forces"] = np.full((2, 3), 0.7)

    # 3. Dispersion-free re-optimization carrying older MACE_energy + last_op__optimize_energy (NO MACED3_*)
    # must NOT mislabel last_op__optimize_* as MACED3_*!
    at_reopt = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
    at_reopt.info["MACE_energy"] = -9.0
    at_reopt.info["last_op__optimize_energy"] = -9.2
    at_reopt.arrays["MACE_forces"] = np.full((2, 3), 0.4)
    at_reopt.arrays["last_op__optimize_forces"] = np.full((2, 3), 0.2)

    cleaned = check_maxforce_and_cleanarrays(
        in_file=[at_d3_high, at_dual, at_reopt],
        mlip_prefix="MACE",
        calc="opt",
        max_force=10.0,
    )
    assert len(cleaned) == 2

    got_dual, got_reopt = cleaned
    assert got_dual.info["MACE_energy"] == -10.0
    assert got_dual.info["MACED3_energy"] == -10.5
    assert "last_op__optimize_energy" not in got_dual.info
    np.testing.assert_allclose(got_dual.arrays["MACE_forces"], 0.5)
    np.testing.assert_allclose(got_dual.arrays["MACED3_forces"], 0.7)

    assert got_reopt.info["MACE_energy"] == -9.2
    assert "MACED3_energy" not in got_reopt.info
    assert "MACED3_forces" not in got_reopt.arrays
    np.testing.assert_allclose(got_reopt.arrays["MACE_forces"], 0.2)

    # 4. update_configset_tag drop_keys removes stale MACED3_* keys cleanly
    xyz = tmp_path / "drop_test.xyz"
    write(xyz, [got_dual])
    update_configset_tag(
        in_config=str(xyz),
        out_file=str(xyz),
        tag_dict={},
        tag_type="info",
        drop_keys=["MACED3_energy"],
    )
    update_configset_tag(
        in_config=str(xyz),
        out_file=str(xyz),
        tag_dict={},
        tag_type="array",
        drop_keys=["MACED3_forces"],
    )
    reloaded = read(xyz)
    assert "MACE_energy" in reloaded.info
    assert "MACED3_energy" not in reloaded.info
    assert "MACED3_forces" not in reloaded.arrays


def test_split_success_failed_configs():
    """Test split_success_failed_configs."""
    atoms_success = Atoms("H")
    atoms_success.info["DFT_energy"] = -1.0

    atoms_failed = Atoms("H")
    # Missing DFT_energy

    configs = [atoms_success, atoms_failed, atoms_success]

    success, failed = split_success_failed_configs(configs, key="DFT_energy")

    assert len(success) == 2
    assert len(failed) == 1
    assert success[0] == atoms_success
    assert failed[0] == atoms_failed
