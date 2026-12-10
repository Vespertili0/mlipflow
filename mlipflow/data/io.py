# ruff: noqa: A005
from __future__ import annotations

import logging
import os
import shutil
import sys
from pathlib import Path

from ase.io import read, write


def _make_file_handler(
    target_log: Path, formatter: logging.Formatter, *, explicit: bool
) -> logging.FileHandler | None:
    """Create the ``mlipflow`` file handler, tolerating unusable implicit defaults.

    An implicit (default) log file is skipped when the host application already
    configured root logging or when the location is not writable. Explicit paths
    always raise on failure.
    """
    if not explicit:
        if logging.getLogger().handlers and not any(
            type(h).__name__ == "LogCaptureHandler"
            for h in logging.getLogger().handlers
        ):
            return None
        try:
            handler = logging.FileHandler(str(target_log), mode="a")
        except OSError as exc:
            print(  # noqa: T201
                f"mlipflow: log file {str(target_log)!r} unavailable ({exc}); "
                "continuing without file logging.",
                file=sys.stderr,
            )
            return None
    else:
        handler = logging.FileHandler(str(target_log), mode="a")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(formatter)
    handler._mlipflow_file_handler = True  # type: ignore[attr-defined]
    return handler


def setup_logging(
    log_file: str | Path | None = None, console_level: int = logging.INFO
) -> logging.Logger:
    """Configure idempotent file and console logging on the ``mlipflow`` logger."""
    pkg_logger = logging.getLogger("mlipflow")
    pkg_logger.setLevel(logging.DEBUG)
    pkg_logger.propagate = True

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")

    existing_file_handlers = [
        h for h in pkg_logger.handlers if getattr(h, "_mlipflow_file_handler", False)
    ]
    target_log = (
        Path(log_file)
        if log_file is not None
        else Path(os.environ.get("MLIPFLOW_LOG_FILE", "LOG.log"))
    )
    if log_file is not None:
        # An explicit request replaces handlers writing elsewhere.
        target_abs = target_log.resolve()
        for handler in list(existing_file_handlers):
            if Path(getattr(handler, "baseFilename", "")).resolve() != target_abs:
                pkg_logger.removeHandler(handler)
                handler.close()
                existing_file_handlers.remove(handler)
    if not existing_file_handlers:
        file_handler = _make_file_handler(
            target_log, formatter, explicit=log_file is not None
        )
        if file_handler is not None:
            pkg_logger.addHandler(file_handler)

    has_stream_handler = any(
        getattr(h, "_mlipflow_stream_handler", False) for h in pkg_logger.handlers
    )
    root_has_stream = any(
        isinstance(h, logging.StreamHandler)
        and not isinstance(h, logging.FileHandler)
        and type(h).__name__ != "LogCaptureHandler"
        for h in logging.getLogger().handlers
    )
    if not has_stream_handler and not root_has_stream:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(console_level)
        stream_handler.setFormatter(formatter)
        stream_handler._mlipflow_stream_handler = True  # type: ignore[attr-defined]
        pkg_logger.addHandler(stream_handler)

    return pkg_logger


def get_model_name(mlip_dir: str, fit_idx: int, mlip_prefix: str) -> str:
    """Get the model name based on the MLIP prefix and fit index."""
    model_fmt = {"MACE": "model", "GAP": "xml"}.get(mlip_prefix)
    return str(Path(mlip_dir) / f"{mlip_prefix}_{fit_idx}.{model_fmt}")


def initialise_ensembles(ensemble_traj: str, files: dict) -> None:
    """Initialise ensemble from trajectory file."""
    if not Path(ensemble_traj).exists():
        raise FileNotFoundError(f"Ensemble trajectory file {ensemble_traj} not found")
    try:
        shutil.copy2(ensemble_traj, files.get("ensemble_traj"))
        configs = read(files.get("ensemble_traj"), ":")
        write(files.get("ensemble_xyz"), configs)
    except Exception as e:
        raise RuntimeError(f"Failed to Initialise ensembles: {e!s}") from e


def move_mace_model_file(mlip_dir: str, file_prefix: str) -> None:
    """Move the compiled MACE model file to the MLIP directory."""
    shutil.copy2(
        Path(mlip_dir) / "MACE_model" / f"{file_prefix}_compiled.model",
        Path(mlip_dir) / f"{file_prefix}.model",
    )


def clean_up(key: str = "_chunk_") -> None:
    """
    Clean up directories and files matching the key.

    Args:
        key (str): Substring to identify files/directories to remove.
    Raises:
        RuntimeError: If an error occurs during removal.
    Returns:
        None
    """
    try:
        run_dirs = [rd for rd in Path().iterdir() if key in rd.name]
        for rd in run_dirs:
            if rd.is_dir():
                shutil.rmtree(rd)
            elif rd.is_file():
                rd.unlink()
    except Exception as e:
        raise RuntimeError(f"Error removing {rd}: {e}") from e
