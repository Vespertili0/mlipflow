from __future__ import annotations

import logging

from langgraph.graph import END, START, StateGraph

from mlipflow.graphflow.nodes import (
    EnsembleState,
    assess_n_select,
    merge_configs,
    run_apply_basin_constraints,
    run_config_fps_selection,
    run_config_uncertainty_selection,
    run_convergence_check,
    run_dft_sp_chunked,
    run_generate_neb_pairs,
    run_mace_fit,
    run_mlip_sp,
    run_mlip_structure_generation,
    run_post_fit_calibration,
    run_rattle_perturbation,
    run_rematch_basin_collapse,
    run_topology_relabel,
    switch_to_neb_generation,
    switch_to_opt_generation,
    switch_to_pathmd_generation,
    validate_llpr_artefact,
)

logger = logging.getLogger(__name__)


def execute_dft_single_point_block():
    """Compile the DFT single-point calculation and train/test splitting subgraph.

    Node sequence: ``dft_sp`` -> ``assess&select``.

    Returns
    -------
    langgraph.graph.state.CompiledStateGraph
        Compiled LangGraph subgraph operating on ``EnsembleState``.
    """
    logger.info("...Executing DFT single-point block...")
    graph = StateGraph(EnsembleState)

    graph.add_node("dft_sp", run_dft_sp_chunked)
    graph.add_node("assess&select", assess_n_select)

    graph.add_edge(START, "dft_sp")
    graph.add_edge("dft_sp", "assess&select")
    graph.add_edge("assess&select", END)

    return graph.compile()


def execute_mlip_training_block():
    """Compile the MLIP fitting, LLPR calibration, and convergence-check subgraph.

    Node sequence: ``train_mace`` -> ``calibrate_llpr`` -> ``check_convergence``.

    Returns
    -------
    langgraph.graph.state.CompiledStateGraph
        Compiled LangGraph subgraph operating on ``EnsembleState``.
    """
    logger.info("...Executing MLIP training block...")
    graph = StateGraph(EnsembleState)

    graph.add_node("train_mace", run_mace_fit)
    graph.add_node("calibrate_llpr", run_post_fit_calibration)
    graph.add_node("check_convergence", run_convergence_check)

    graph.add_edge(START, "train_mace")
    graph.add_edge("train_mace", "calibrate_llpr")
    graph.add_edge("calibrate_llpr", "check_convergence")
    graph.add_edge("check_convergence", END)

    return graph.compile()


def execute_initial_basin_pathsampling_md_block():
    """Compile the iteration-0 basin MD, optimisation, collapse, path-MD, and FPS subgraph.

    Constraints are applied in-memory and forwarded directly to generation.
    Node sequence: ``apply_and_run_basin`` -> ``check_md_config_labels`` ->
    ``switch_to_opt`` -> ``run_optimisation`` -> ``check_opt_config_labels`` ->
    ``basin_collapse`` -> ``switch_to_pathmd`` -> ``gen_and_run_neb`` ->
    ``merge_configs`` -> ``mlip_sp`` -> ``select_configs``.

    Returns
    -------
    langgraph.graph.state.CompiledStateGraph
        Compiled LangGraph subgraph operating on ``EnsembleState``.
    """
    logger.info("...Executing initial basin pathsampling MD block...")

    graph = StateGraph(EnsembleState)
    graph.add_node("apply_and_run_basin", run_apply_basin_constraints)
    graph.add_node("check_md_config_labels", run_topology_relabel)
    graph.add_node("switch_to_opt", switch_to_opt_generation)
    graph.add_node("run_optimisation", run_mlip_structure_generation)
    graph.add_node("check_opt_config_labels", run_topology_relabel)
    graph.add_node("basin_collapse", run_rematch_basin_collapse)
    graph.add_node("switch_to_pathmd", switch_to_pathmd_generation)
    graph.add_node("gen_and_run_neb", run_generate_neb_pairs)
    graph.add_node("merge_configs", merge_configs)
    graph.add_node("mlip_sp", run_mlip_sp)
    graph.add_node("select_configs", run_config_fps_selection)

    graph.add_edge(START, "apply_and_run_basin")
    graph.add_edge("apply_and_run_basin", "check_md_config_labels")
    graph.add_edge("check_md_config_labels", "switch_to_opt")
    graph.add_edge("switch_to_opt", "run_optimisation")
    graph.add_edge("run_optimisation", "check_opt_config_labels")
    graph.add_edge("check_opt_config_labels", "basin_collapse")
    graph.add_edge("basin_collapse", "switch_to_pathmd")
    graph.add_edge("switch_to_pathmd", "gen_and_run_neb")
    graph.add_edge("gen_and_run_neb", "merge_configs")
    graph.add_edge("merge_configs", "mlip_sp")
    graph.add_edge("mlip_sp", "select_configs")
    graph.add_edge("select_configs", END)

    return graph.compile()


def execute_opt_neb_combination_block():
    """Compile the iteration >= 1 rattle, OPT, collapse, CI-NEB, and LLPR UQ subgraph.

    Node sequence: ``validate_llpr`` -> ``rattle_perturb`` ->
    ``run_optimisation`` -> ``check_config_labels`` -> ``basin_collapse`` ->
    ``switch_to_neb`` -> ``gen_and_run_neb`` -> ``merge_configs`` ->
    ``mlip_sp`` -> ``select_configs``.

    Returns
    -------
    langgraph.graph.state.CompiledStateGraph
        Compiled LangGraph subgraph operating on ``EnsembleState``.
    """
    logger.info("...Executing opt-neb combination block...")
    graph = StateGraph(EnsembleState)

    graph.add_node("validate_llpr", validate_llpr_artefact)
    graph.add_node("rattle_perturb", run_rattle_perturbation)
    graph.add_node("run_optimisation", run_mlip_structure_generation)
    graph.add_node("check_config_labels", run_topology_relabel)
    graph.add_node("basin_collapse", run_rematch_basin_collapse)
    graph.add_node("switch_to_neb", switch_to_neb_generation)
    graph.add_node("gen_and_run_neb", run_generate_neb_pairs)
    graph.add_node("merge_configs", merge_configs)
    graph.add_node("mlip_sp", run_mlip_sp)
    graph.add_node("select_configs", run_config_uncertainty_selection)

    graph.add_edge(START, "validate_llpr")
    graph.add_edge("validate_llpr", "rattle_perturb")
    graph.add_edge("rattle_perturb", "run_optimisation")
    graph.add_edge("run_optimisation", "check_config_labels")
    graph.add_edge("check_config_labels", "basin_collapse")
    graph.add_edge("basin_collapse", "switch_to_neb")
    graph.add_edge("switch_to_neb", "gen_and_run_neb")
    graph.add_edge("gen_and_run_neb", "merge_configs")
    graph.add_edge("merge_configs", "mlip_sp")
    graph.add_edge("mlip_sp", "select_configs")
    graph.add_edge("select_configs", END)

    return graph.compile()
