from __future__ import annotations

import sys

from ase.optimize import FIRE
from wfl.autoparallelize import autoparallelize, autoparallelize_docstring
from wfl.generate.utils import save_config_type
from wfl.utils.misc import atoms_to_list
from wfl.utils.parallel import construct_calculator_picklesafe
from wfl.utils.save_calc_results import at_copy_save_calc_results


def _run_autopara_wrappable(
    atoms,
    calculator,
    fmax=1.0e-3,
    _smax=None,
    steps=1000,
    traj_step_interval=1,
    traj_subselect=None,
    skip_failures=True,
    results_prefix="last_op__optimize_",
    verbose=False,
    update_config_type="append",
    _rng=None,
    _autopara_per_item_info=None,
    **_opt_kwargs,
):
    """Run a structure optimisation.

    By default calculator properties are stored in keys prefixed with
    ``"last_op__optimize_"``, which may be overwritten by the next operation.

    Parameters
    ----------
    atoms : list of ase.Atoms
        Input configurations.
    calculator : Calculator or tuple
        ASE calculator or pickle-safe ``(initialiser, args, kwargs)`` recipe.
    fmax : float, default=1e-3
        Force convergence tolerance (eV/A).
    _smax : float or None, optional
        Reserved stress convergence tolerance.
    steps : int, default=1000
        Maximum number of optimisation steps.
    traj_step_interval : int, default=1
        Interval between stored trajectory snapshots.
    traj_subselect : {"last", "last_converged"} or None, optional
        Rule for sub-selecting configurations from the full trajectory.
    skip_failures : bool, default=True
        Skip optimisations that raise an exception instead of aborting.
    results_prefix : str, default="last_op__optimize_"
        Prefix for ``atoms.info`` / ``atoms.arrays`` keys where calculator
        properties are stored.
    verbose : bool, default=False
        If ``True``, write ASE optimiser logs to stdout.
    update_config_type : {"append", "overwrite"} or bool, default="append"
        Whether and how to add ``optimize_config_type`` to ``config_type``.
    _rng : numpy.random.Generator or None, optional
        Unused placeholder for autoparallelisation compatibility.
    _autopara_per_item_info : dict or None, optional
        Internally used by ``wfl`` autoparallelisation.
    **_opt_kwargs : Any
        Reserved extra keyword arguments.

    Returns
    -------
    list of list of ase.Atoms
        Optimisation trajectories (or sub-selected frames).
    """
    calculator = construct_calculator_picklesafe(calculator)

    all_trajs = []

    for _at_i, at in enumerate(atoms_to_list(atoms)):
        # original constraints
        org_constraints = at.constraints
        at.calc = calculator
        opt = FIRE(at, logfile=sys.stdout if verbose else None)

        # default status, will be overwritten for first and last configs in traj
        at.info["optimize_config_type"] = "optimize_mid"
        traj = []

        def process_step(traj=traj, at=at, org_constraints=org_constraints):
            if len(traj) > 0 and traj[-1] == at:
                # Some optimization algorithms sometimes seem to repeat, perhaps
                # only in weird circumstances, e.g. bad gradients near breakdown.
                # Do not store those duplicate configs.
                return

            new_config = at_copy_save_calc_results(at, prefix=results_prefix)
            new_config.set_constraint(org_constraints)
            traj.append(new_config)

        opt.attach(process_step, interval=traj_step_interval)

        # preliminary value
        final_status = "unconverged"

        try:
            if opt.run(fmax=fmax, steps=steps):  # smax=smax,
                final_status = "converged"
        except Exception as exc:
            # label actual failed optimizations
            # when this happens, the atomic config somehow ends up with a 6-vector stress, which can't be
            # read by xyz reader.
            # that should probably never happen
            final_status = "exception"
            if skip_failures:
                sys.stderr.write(
                    f"Structure optimization failed with exception '{exc}'\n"
                )
                sys.stderr.flush()
            else:
                raise

        if len(traj) == 0 or traj[-1] != at:
            new_config = at_copy_save_calc_results(at, prefix=results_prefix)
            new_config.set_constraint(org_constraints)
            traj.append(new_config)

        # set for first config, to be overwritten if it's also last config
        traj[0].info["optimize_config_type"] = "optimize_initial"

        traj[-1].info["optimize_last_status"] = final_status
        traj[-1].info["optimize_n_steps"] = opt.get_number_of_steps()

        for _at in traj:
            save_config_type(_at, update_config_type, _at.info["optimize_config_type"])

        # Note that if resampling doesn't include original last config, later
        # steps won't be able to identify those configs as the (perhaps unconverged) minima.
        # Perhaps status should be set after resampling?
        traj = subselect_from_traj(traj, subselect=traj_subselect)

        all_trajs.append(traj)

    return all_trajs


def optimise(*args, **kwargs):
    """Run autoparallelised geometry optimisations using ASE ``FIRE``.

    Other Parameters
    ----------------
    inputs : ConfigSet or list of ase.Atoms
        Input configurations to relax. Existing ASE constraints are preserved.
    outputs : OutputSpec
        Output specification receiving the relaxed structures or trajectories.
    calculator : Calculator or tuple
        ASE calculator or pickle-safe ``(cls, args, kwargs)`` recipe.
    fmax : float, default=1e-3
        Force convergence tolerance (eV/A).
    steps : int, default=1000
        Maximum number of FIRE optimisation steps.
    traj_step_interval : int, default=1
        Interval between stored trajectory frames.
    traj_subselect : {"last", "last_converged"} or None, optional
        Sub-selection rule applied after relaxation.
    skip_failures : bool, default=True
        If ``True``, skip optimisations that raise exceptions.
    results_prefix : str, default="last_op__optimize_"
        Prefix for saved calculator properties on output frames.
    verbose : bool, default=False
        If ``True``, write optimiser logs to stdout.
    update_config_type : {"append", "overwrite"} or bool, default="append"
        Whether and how to update ``atoms.info["config_type"]``.
    autopara_info : AutoparaInfo or None, optional
        Optional ``wfl`` autoparallelisation settings.

    Returns
    -------
    ConfigSet
        Relaxed configurations or optimisation trajectories.
    """
    default_autopara_info = {"num_inputs_per_python_subprocess": 10}

    return autoparallelize(
        _run_autopara_wrappable,
        *args,
        default_autopara_info=default_autopara_info,
        **kwargs,
    )


autoparallelize_docstring(optimise, _run_autopara_wrappable, "Atoms")


# Just a placeholder for now. Could perhaps include:
#    equispaced in energy
#    equispaced in Cartesian path length
#    equispaced in some other kind of distance (e.g. SOAP)
# also, should it also have max distance instead of number of samples?
def subselect_from_traj(traj, subselect=None):
    """Sub-select configurations from an optimisation trajectory.

    Parameters
    ----------
    traj : list of ase.Atoms
        Optimisation trajectory frames.
    subselect : {"last", "last_converged"} or None, optional
        Selection rule:

        - ``None``: return the full trajectory.
        - ``"last"``: return the final frame.
        - ``"last_converged"``: return the final frame if converged, else ``None``.

    Returns
    -------
    list of ase.Atoms or ase.Atoms or None
        Full trajectory, selected final frame, or ``None`` when unconverged.

    Raises
    ------
    RuntimeError
        If ``subselect`` is not a supported rule.
    """
    if subselect is None:
        return traj
    elif subselect == "last":
        return traj[-1]
    elif subselect == "last_converged":
        info = traj[-1].info
        is_converged = (
            info.get("optimize_last_status") == "converged"
            or info.get("optimize_config_type") == "optimize_last_converged"
        )
        return traj[-1] if is_converged else None

    raise RuntimeError(
        f"Subselecting confgs from trajectory with rule "
        f'"subselect={subselect}" is not yet implemented'
    )
