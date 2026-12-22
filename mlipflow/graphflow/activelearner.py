from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import NotRequired

from mlipflow.graphflow.graphs import (
    execute_dft_single_point_block,
    execute_initial_basin_pathsampling_md_block,
    execute_mlip_training_block,
    execute_opt_neb_combination_block,
)
from mlipflow.graphflow.nodes import EnsembleState, run_convergence_check
from mlipflow.utils._helpers import _as_path_list

logger = logging.getLogger(__name__)


class ActiveLearningFlow(TypedDict):
    """Top-level state for the active learning loop.

    Attributes
    ----------
    reaction_data : list[str]
        Paths to reaction data files.
    training_data : list[str]
        Accumulated training data file paths.
    test_data : list[str], optional
        Accumulated held-out ``dft_test`` file paths across iterations.
    iteration : int
        Current active-learning iteration index.
    model_name : str or None
        Base name of the MLIP model being trained.
    converged : bool, optional
        Whether the active-learning stopping criterion was satisfied.
    element_metrics : dict[int, dict[str, Any]], optional
        Latest calibrated per-element force error metrics on the held-out test set.
    ensemble_state : EnsembleState
        Nested state dictionary passed to subgraph invocations.
    """

    reaction_data: list[str]
    training_data: list[str]
    test_data: NotRequired[list[str]]
    iteration: int
    model_name: str | None
    converged: NotRequired[bool]
    element_metrics: NotRequired[dict[int, dict[str, Any]]]
    ensemble_state: EnsembleState


def _propagate_iteration(state: ActiveLearningFlow) -> EnsembleState:
    """Copy the outer iteration index into the ensemble_state payload."""
    es = copy.deepcopy(state["ensemble_state"])
    current_iter = state.get("iteration", 0)
    if es.get("iteration") != current_iter:
        es["step_counter"] = 1
        es.pop("model_file", None)
        es.pop("unknown_configs", None)
        es.pop("selected_count", None)
        es.pop("converged", None)
        es.pop("convergence_report", None)
    es["iteration"] = current_iter
    return es


def generate_new_structures(state: ActiveLearningFlow) -> ActiveLearningFlow:
    """Run the structure generation subgraph for the current iteration.

    Uses ``execute_initial_basin_pathsampling_md_block`` on iteration 0 and
    ``execute_opt_neb_combination_block`` on subsequent iterations.

    Parameters
    ----------
    state : ActiveLearningFlow
        Top-level active-learning workflow state.

    Returns
    -------
    ActiveLearningFlow
        Updated state containing the generation subgraph output.
    """
    es = _propagate_iteration(state)
    if state.get("iteration", 0) == 0:
        subgraph_out = execute_initial_basin_pathsampling_md_block().invoke(es)
    else:
        subgraph_out = execute_opt_neb_combination_block().invoke(es)
    return {**state, "ensemble_state": subgraph_out}


def route_after_generation(state: ActiveLearningFlow) -> str:
    """Short-circuit straight to convergence check when zero structures were selected.

    Parameters
    ----------
    state : ActiveLearningFlow
        Top-level active-learning workflow state after generation.

    Returns
    -------
    str
        ``"DONE"`` if zero candidates were selected (or all files are empty),
        otherwise ``"run_dft"``.
    """
    es = state.get("ensemble_state", {})
    if es.get("selected_count") == 0:
        logger.info(
            "Zero structures selected in iteration %s; skipping DFT and MLIP retraining.",
            state.get("iteration", 0),
        )
        return "DONE"
    configs = _as_path_list(es.get("configs"))
    if configs and all(
        Path(p).exists() and Path(p).stat().st_size == 0 for p in configs
    ):
        logger.info(
            "All selected configuration files are empty in iteration %s; skipping DFT and MLIP retraining.",
            state.get("iteration", 0),
        )
        return "DONE"
    return "run_dft"


def calculate_dft_level(state: ActiveLearningFlow) -> ActiveLearningFlow:
    """Run the chunked DFT single-point and splitting subgraph.

    Parameters
    ----------
    state : ActiveLearningFlow
        Top-level active-learning workflow state.

    Returns
    -------
    ActiveLearningFlow
        Updated state containing the DFT subgraph output.
    """
    es = _propagate_iteration(state)
    subgraph_out = execute_dft_single_point_block().invoke(es)
    return {**state, "ensemble_state": subgraph_out}


def train_new_mlip_model(state: ActiveLearningFlow) -> ActiveLearningFlow:
    """Run the MLIP training subgraph and synchronise model/dataset state.

    Parameters
    ----------
    state : ActiveLearningFlow
        Top-level active-learning workflow state.

    Returns
    -------
    ActiveLearningFlow
        Updated state with accumulated training/test sets, versioned model
        paths, and optional ``element_metrics`` / ``converged`` fields.
    """
    ensemble_state = _propagate_iteration(state)

    # Accumulate training configs without duplicates or empty files
    new_training_data = list(state.get("training_data", []))
    for path in _as_path_list(state["ensemble_state"].get("configs")):
        if Path(path).exists() and Path(path).stat().st_size == 0:
            logger.warning("Skipping empty training split file: %s", path)
            continue
        if path not in new_training_data:
            new_training_data.append(path)

    # Accumulate held-out dft_test paths without empty files or leaking into training_data
    new_test_data = _as_path_list(
        state.get("test_data") or ensemble_state.get("last_test_configs")
    )
    for path in _as_path_list(state["ensemble_state"].get("outfile")):
        if Path(path).exists() and Path(path).stat().st_size == 0:
            logger.warning("Skipping empty test split file: %s", path)
            continue
        if path not in new_test_data and path not in new_training_data:
            new_test_data.append(path)

    # Synchronize model name, model_file, and uq_file on mlip_strategy
    versioned_name = f"{state['model_name']}_v{state['iteration']}"
    strategy = ensemble_state["mlip_strategy"]
    if hasattr(strategy, "set_model_name"):
        strategy.set_model_name(versioned_name)
    else:
        strategy.mlip_name = versioned_name

    # Pass full accumulated training/test sets and record both for post-fit UQ calibration
    ensemble_state["configs"] = list(new_training_data)
    ensemble_state["outfile"] = list(new_test_data)
    ensemble_state["last_training_configs"] = list(new_training_data)
    ensemble_state["last_test_configs"] = list(new_test_data)

    subgraph_out = execute_mlip_training_block().invoke(ensemble_state)
    subgraph_out = {
        **subgraph_out,
        "last_training_configs": list(new_training_data),
        "last_test_configs": list(new_test_data),
    }

    updated: dict[str, Any] = {
        **state,
        "training_data": new_training_data,
        "test_data": new_test_data,
        "ensemble_state": subgraph_out,
    }
    if "element_metrics" in subgraph_out:
        updated["element_metrics"] = subgraph_out["element_metrics"]
    if "converged" in subgraph_out:
        updated["converged"] = subgraph_out["converged"]
    return updated


def check_mlip_training_completion(state: ActiveLearningFlow) -> ActiveLearningFlow:
    """Passthrough node for inspecting MLIP training completion.

    Parameters
    ----------
    state : ActiveLearningFlow
        Top-level active-learning workflow state.

    Returns
    -------
    ActiveLearningFlow
        Unchanged workflow state.
    """
    return state


# Gate function checking MLIP training completion
def route_mlip_training(state: ActiveLearningFlow):
    """Route based on whether a trained model file exists.

    Parameters
    ----------
    state : ActiveLearningFlow
        Top-level active-learning workflow state.

    Returns
    -------
    str
        ``"DONE"`` if ``model_file`` is present, otherwise ``"loop"``.
    """
    if state.get("model_file") or state.get("ensemble_state", {}).get("model_file"):
        return "DONE"
    return "loop"


def check_convergence(state: ActiveLearningFlow) -> ActiveLearningFlow:
    """Evaluate or lift per-element convergence status before loop finalisation.

    Parameters
    ----------
    state : ActiveLearningFlow
        Top-level active-learning workflow state.

    Returns
    -------
    ActiveLearningFlow
        Updated state with ``converged`` and optional ``element_metrics`` lifted.
    """
    es = state["ensemble_state"]
    if "convergence_report" in es:
        updated: dict[str, Any] = {**state}
        if "converged" in es:
            updated["converged"] = es["converged"]
        if "element_metrics" in es:
            updated["element_metrics"] = es["element_metrics"]
        return updated

    es_for_check = es
    if not es.get("element_metrics") and state.get("element_metrics"):
        es_for_check = {**es, "element_metrics": state["element_metrics"]}

    updated_es = run_convergence_check(es_for_check, require_model_file=False)
    updated = {
        **state,
        "ensemble_state": updated_es,
        "converged": updated_es["converged"],
    }
    if "element_metrics" in updated_es:
        updated["element_metrics"] = updated_es["element_metrics"]
    return updated


def finalising_learning_loop(state: ActiveLearningFlow) -> ActiveLearningFlow:
    """Terminal node for active-learning loop finalisation.

    Parameters
    ----------
    state : ActiveLearningFlow
        Top-level active-learning workflow state.

    Returns
    -------
    ActiveLearningFlow
        Final workflow state.
    """
    return state


def run_active_learning_loop(
    initial_state: dict, storage_db_path: str = "governance_state.db"
):
    """Compile and invoke the active learning StateGraph with persistence.

    Parameters
    ----------
    initial_state : dict
        Initial state dictionary conforming to ``ActiveLearningFlow``.
    storage_db_path : str, optional
        File path for the SQLite checkpointer database.
        Defaults to ``"governance_state.db"``.

    Returns
    -------
    dict
        Final state after completing or resuming the learning loop.
    """
    graph = StateGraph(ActiveLearningFlow)
    graph.add_node("gen_new", generate_new_structures)
    graph.add_node("run_dft", calculate_dft_level)
    graph.add_node("train_model", train_new_mlip_model)
    graph.add_node("check_training", check_mlip_training_completion)
    graph.add_node("check_convergence", check_convergence)
    graph.add_node("finalise", finalising_learning_loop)

    graph.add_edge(START, "gen_new")
    graph.add_conditional_edges(
        "gen_new",
        route_after_generation,
        {"run_dft": "run_dft", "DONE": "check_convergence"},
    )
    graph.add_edge("run_dft", "train_model")
    graph.add_edge("train_model", "check_training")
    graph.add_conditional_edges(
        "check_training",
        route_mlip_training,
        {"DONE": "check_convergence", "loop": "train_model"},
    )
    graph.add_edge("check_convergence", "finalise")
    graph.add_edge("finalise", END)

    # Establish durable local persistence with timeout for concurrent access
    serde = JsonPlusSerializer(pickle_fallback=True)
    if storage_db_path == "memory":
        from langgraph.checkpoint.memory import MemorySaver

        memory_layer = MemorySaver(serde=serde)
        runtime_graph = graph.compile(checkpointer=memory_layer)
        thread_id = f"workflow_{initial_state.get('model_name', 'unnamed_pot')}"
        execution_config = {"configurable": {"thread_id": thread_id}}
        logger.info("Invoking active learning loop with thread_id=%s", thread_id)
        return runtime_graph.invoke(initial_state, config=execution_config)
    else:
        with SqliteSaver.from_conn_string(storage_db_path) as memory_layer:
            if memory_layer is not None:
                memory_layer.serde = serde
            runtime_graph = graph.compile(checkpointer=memory_layer)
            thread_id = f"workflow_{initial_state.get('model_name', 'unnamed_pot')}"
            execution_config = {"configurable": {"thread_id": thread_id}}
            logger.info("Invoking active learning loop with thread_id=%s", thread_id)
            return runtime_graph.invoke(initial_state, config=execution_config)
