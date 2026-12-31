"""Unified experiment runner with automatic dispatch and checkpointing.

This module provides the :class:`ExperimentRunner` which:

1. Reads a stage configuration (via :mod:`experiments.config`).
2. Builds a task list by expanding encoding parameter sweeps.
3. Skips tasks that are already checkpointed (unless ``resume=False``).
4. Dispatches each task to the appropriate ``encoding_atlas.analysis``
   function based on the stage name.
5. Persists results via :class:`experiments.checkpoint.CheckpointManager`.
6. Reports progress to stdout and the Python logger.

Supported Stages
----------------
- ``resources``: Calls :func:`count_resources` and :func:`estimate_execution_time`.
- ``simulability``: Calls :func:`check_simulability`.
- ``expressibility``: Calls :func:`compute_expressibility`.
- ``entanglement``: Calls :func:`compute_entanglement_capability`.
- ``trainability``: Calls :func:`estimate_trainability`.
- ``noise``: Computes ideal vs noisy expressibility, entanglement, and fidelity.
- ``vqc``: Trains VQC classifiers and runs classical baselines (SVM-RBF,
  Random Forest, MLP) for comparison. All methods share the same
  encoding-independent CV fold seed (``config.cv_fold_seed``) to ensure
  identical train/test splits for paired statistical comparison.
- ``kernel``: Computes quantum kernel matrices and evaluates kernel-SVM
  classification.

Usage
-----
::

    from experiments.runner import ExperimentRunner

    runner = ExperimentRunner("experiments/configs/stage1_resources.json")
    summary = runner.run()
    print(summary)
"""

from __future__ import annotations

import logging
import os
import sys
import time
import traceback
from typing import Any

from experiments.checkpoint import CheckpointManager
from experiments.config import ExperimentConfig, config_to_dict, load_config
from experiments.results import ResultStore, TaskResult

logger = logging.getLogger(__name__)

# Maximum number of qubits before we skip simulation-heavy stages.
# Statevector simulation uses 2^n complex numbers × 16 bytes.
_MAX_SIMULATION_QUBITS = 10


class ExperimentRunner:
    """Run a full experiment stage with checkpointing and error handling.

    Parameters
    ----------
    config_path : str
        Path to a JSON configuration file.
    resume : bool, optional
        If ``True`` (default), skip tasks that already appear in the
        checkpoint log. Set to ``False`` to force re-execution.
    quick : bool, optional
        If ``True``, apply quick-mode overrides to reduce sample
        counts and sweep sizes (default ``False``).
    smoke : bool, optional
        If ``True``, apply quick-mode overrides **plus** cap dataset
        sizes to 20 samples for fast end-to-end validation
        (default ``False``). Mutually exclusive with ``quick``.
    workers : int, optional
        Number of worker processes for the stage's tasks (default ``1``,
        sequential). Results do not depend on it.

    Attributes
    ----------
    config : ExperimentConfig
        The loaded and expanded configuration.
    checkpoint : CheckpointManager
        Checkpoint manager for this run.
    store : ResultStore
        In-memory result store, populated as tasks complete.
    """

    def __init__(
        self,
        config_path: str,
        *,
        resume: bool = True,
        quick: bool = False,
        smoke: bool = False,
        workers: int = 1,
    ) -> None:
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError(f"workers must be a positive integer, got {workers!r}")
        self.config: ExperimentConfig = load_config(
            config_path, quick=quick, smoke=smoke,
        )
        self.workers: int = workers

        # Checkpoints live inside the output directory.
        ckpt_dir = os.path.join(self.config.output_dir, "checkpoints")
        self.checkpoint: CheckpointManager = CheckpointManager(ckpt_dir)
        self.resume: bool = resume
        self.store: ResultStore = ResultStore()

        # Save the effective config for reproducibility.
        os.makedirs(self.config.output_dir, exist_ok=True)
        effective_path = os.path.join(self.config.output_dir, "effective_config.json")
        import json
        with open(effective_path, "w", encoding="utf-8") as fh:
            json.dump(config_to_dict(self.config), fh, indent=2)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Execute all tasks in the stage.

        Iterates over every encoding spec in the config, dispatches
        to the appropriate analysis function, and checkpoints results.
        Tasks that fail are recorded with ``status="failed"`` and
        execution continues.

        With ``workers > 1`` pending tasks run in a process pool. A task's
        result depends only on the configuration and its position in the
        task list (its seed), never on scheduling, so the results — and the
        order of ``summary.json``, which follows the task list — are the same
        for every worker count.

        Returns
        -------
        dict[str, Any]
            Summary with keys ``total``, ``completed``, ``skipped``,
            ``failed``, ``wall_time``.
        """
        stage = self.config.stage
        specs = self.config.encoding_specs
        total = len(specs)

        _print_header(stage, total, self.resume)

        completed = 0
        skipped = 0
        failed = 0
        t_start = time.monotonic()

        records: dict[int, TaskResult] = {}
        pending: list[tuple[int, Any, str]] = []
        for idx, spec in enumerate(specs):
            exp_id = self._experiment_id(spec)

            # Resume: skip already-completed tasks.
            if self.resume and self.checkpoint.is_completed(exp_id):
                cached = self.checkpoint.get_result(exp_id)
                if cached is not None:
                    records[idx] = self._task_result(exp_id, spec, cached)
                skipped += 1
                _print_progress("SKIP", exp_id, idx + 1, total)
                continue
            pending.append((idx, spec, exp_id))

        def finish(idx: int, spec: Any, exp_id: str, result: dict[str, Any], *, persist: bool = True) -> None:
            nonlocal completed, skipped, failed
            status = result["status"]
            if status == "success":
                completed += 1
                _print_progress("DONE", exp_id, idx + 1, total)
            elif status == "skipped":
                skipped += 1
                logger.warning("Task skipped: %s — %s", exp_id, result.get("reason"))
                _print_progress("SKIP", exp_id, idx + 1, total, note=str(result.get("reason")))
            else:
                failed += 1
                logger.error("Task failed: %s — %s", exp_id, result.get("error"))
                _print_progress("FAIL", exp_id, idx + 1, total, note=str(result.get("error")))
            if persist:
                self.checkpoint.mark_completed(exp_id, result)
            records[idx] = self._task_result(exp_id, spec, result)

        if self.workers <= 1 or len(pending) <= 1:
            for idx, spec, exp_id in pending:
                _print_progress("RUN ", exp_id, idx + 1, total)
                finish(idx, spec, exp_id, _run_task(self.config, spec, idx))
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            from concurrent.futures.process import BrokenProcessPool

            logger.info("Running %d task(s) on %d worker processes.", len(pending), self.workers)
            with ProcessPoolExecutor(max_workers=self.workers) as pool:
                futures = {
                    pool.submit(_run_task, self.config, spec, idx): (idx, spec, exp_id)
                    for idx, spec, exp_id in pending
                }
                for future in as_completed(futures):
                    idx, spec, exp_id = futures[future]
                    try:
                        result = future.result()
                    except BrokenProcessPool as exc:
                        # The worker died (not the analysis): leave the task
                        # uncheckpointed so a resumed run retries it.
                        finish(
                            idx, spec, exp_id,
                            {
                                "status": "failed",
                                "error": f"worker process terminated: {exc}",
                                "encoding_params": spec.params,
                                "wall_time": 0.0,
                            },
                            persist=False,
                        )
                        continue
                    finish(idx, spec, exp_id, result)

        # Results follow the task list, whatever order tasks finished in.
        for idx in sorted(records):
            self.store.add(records[idx])

        # Run classical baselines for the VQC stage.
        baseline_counts = self._run_classical_baselines(
            completed, skipped, failed, total,
        )
        completed += baseline_counts["completed"]
        skipped += baseline_counts["skipped"]
        failed += baseline_counts["failed"]
        total += baseline_counts["total"]

        total_wall = time.monotonic() - t_start

        summary = {
            "stage": stage,
            "total": total,
            "completed": completed,
            "skipped": skipped,
            "failed": failed,
            "wall_time": round(total_wall, 2),
        }

        _print_footer(summary)

        # Save summary JSON.
        summary_path = os.path.join(self.config.output_dir, "summary.json")
        self.store.save_summary_json(summary_path)

        return summary

    def _experiment_id(self, spec: Any) -> str:
        """Checkpoint identifier of a task (its input range included when set)."""
        return self.checkpoint.get_experiment_id(
            stage=self.config.stage,
            encoding_name=spec.name,
            encoding_params=spec.params,
            metric=self.config.stage,
            input_range=spec.input_range,
        )

    def _baseline_task_result(self, exp_id: str, bl_name: str, result: dict[str, Any]) -> TaskResult:
        """Wrap a classical baseline's result dictionary for the result store."""
        return TaskResult(
            experiment_id=exp_id,
            stage=self.config.stage,
            encoding_name=f"classical_{bl_name}",
            encoding_params={},
            metric=self.config.stage,
            result=result,
            status=result.get("status", "success"),
            wall_time=result.get("wall_time", 0.0),
        )

    def _task_result(self, exp_id: str, spec: Any, result: dict[str, Any]) -> TaskResult:
        """Wrap a task's result dictionary for the result store."""
        return TaskResult(
            experiment_id=exp_id,
            stage=self.config.stage,
            encoding_name=spec.name,
            encoding_params=spec.params,
            metric=self.config.stage,
            result=result,
            status=result.get("status", "success"),
            wall_time=result.get("wall_time", 0.0),
            input_range=result.get("input_range"),
        )

    # ------------------------------------------------------------------
    # Classical baselines
    # ------------------------------------------------------------------

    def _run_classical_baselines(
        self,
        completed: int,
        skipped: int,
        failed: int,
        current_total: int,
    ) -> dict[str, int]:
        """Run classical baselines for the VQC stage.

        Classical baselines (SVM-RBF, Random Forest, MLP) are run once
        per dataset using ``config.cv_fold_seed(dataset_idx, run)`` — the
        same encoding-independent fold seeds used by ``_handle_vqc`` —
        enabling paired statistical comparison.  Each
        baseline is checkpointed independently so it is not re-run on
        resume.

        This method is a no-op for non-VQC stages and when no baselines
        are configured.

        Parameters
        ----------
        completed, skipped, failed : int
            Running counters from the main task loop (used for progress
            display offsets).
        current_total : int
            Total task count so far (used for progress display).

        Returns
        -------
        dict[str, int]
            Counts with keys ``total``, ``completed``, ``skipped``,
            ``failed`` for baseline tasks only.
        """
        counts = {"total": 0, "completed": 0, "skipped": 0, "failed": 0}

        if self.config.stage != "vqc":
            return counts

        baseline_names: list[str] = self.config.analysis_params.get(
            "classical_baselines", [],
        )
        if not baseline_names:
            return counts

        counts["total"] = len(baseline_names)
        display_total = current_total + len(baseline_names)
        display_offset = current_total

        logger.info(
            "Running %d classical baseline(s): %s",
            len(baseline_names),
            baseline_names,
        )

        # Use stage_seed as the base seed (same as task_seed(0) minus 0).
        seed = self.config.stage_seed
        stage = self.config.stage

        records: dict[int, TaskResult] = {}
        pending: list[tuple[int, str, str]] = []
        for bl_idx, bl_name in enumerate(baseline_names):
            # Baselines use empty params — the classifier name is the
            # encoding_name in checkpoint terminology.
            exp_id = self.checkpoint.get_experiment_id(
                stage=stage,
                encoding_name=f"classical_{bl_name}",
                encoding_params={},
                metric=stage,
            )
            display_num = display_offset + bl_idx + 1

            # Resume: skip already-completed baselines.
            if self.resume and self.checkpoint.is_completed(exp_id):
                cached = self.checkpoint.get_result(exp_id)
                if cached is not None:
                    records[bl_idx] = self._baseline_task_result(exp_id, bl_name, cached)
                counts["skipped"] += 1
                _print_progress("SKIP", exp_id, display_num, display_total)
                continue
            pending.append((bl_idx, bl_name, exp_id))

        def finish(bl_idx: int, bl_name: str, exp_id: str, result: dict[str, Any], *, persist: bool = True) -> None:
            display_num = display_offset + bl_idx + 1
            if result["status"] == "success":
                counts["completed"] += 1
                _print_progress("DONE", exp_id, display_num, display_total)
            else:
                counts["failed"] += 1
                logger.error("Classical baseline failed: %s — %s", exp_id, result.get("error"))
                _print_progress(
                    "FAIL", exp_id, display_num, display_total, note=str(result.get("error")),
                )
            if persist:
                self.checkpoint.mark_completed(exp_id, result)
            records[bl_idx] = self._baseline_task_result(exp_id, bl_name, result)

        if self.workers <= 1 or len(pending) <= 1:
            for bl_idx, bl_name, exp_id in pending:
                _print_progress("RUN ", exp_id, display_offset + bl_idx + 1, display_total)
                finish(bl_idx, bl_name, exp_id, _run_baseline_task(self.config, bl_name, seed))
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            from concurrent.futures.process import BrokenProcessPool

            with ProcessPoolExecutor(max_workers=min(self.workers, len(pending))) as pool:
                futures = {
                    pool.submit(_run_baseline_task, self.config, bl_name, seed): (bl_idx, bl_name, exp_id)
                    for bl_idx, bl_name, exp_id in pending
                }
                for future in as_completed(futures):
                    bl_idx, bl_name, exp_id = futures[future]
                    try:
                        result = future.result()
                    except BrokenProcessPool as exc:
                        finish(
                            bl_idx, bl_name, exp_id,
                            {"status": "failed", "error": f"worker process terminated: {exc}", "wall_time": 0.0},
                            persist=False,
                        )
                        continue
                    finish(bl_idx, bl_name, exp_id, result)

        for bl_idx in sorted(records):
            self.store.add(records[bl_idx])

        return counts

    # ------------------------------------------------------------------
    # Task dispatch
    # ------------------------------------------------------------------

    def _execute_task(self, spec: Any, task_index: int) -> dict[str, Any]:
        """Instantiate the encoding and dispatch to the stage handler.

        See :func:`_execute_task`.
        """
        return _execute_task(self.config, spec, task_index)


def _task_config(config: ExperimentConfig, spec: Any) -> ExperimentConfig:
    """The configuration a task runs under: its own input range, when it has one."""
    if spec.input_range is None:
        return config
    import dataclasses

    return dataclasses.replace(
        config,
        analysis_params={**config.analysis_params, "input_range": list(spec.input_range)},
    )


def _effective_input_range(config: ExperimentConfig, spec: Any) -> list[float] | None:
    """``[low, high]`` a range-aware task samples from; ``None`` for other stages."""
    from experiments.config import DEFAULT_INPUT_RANGE, RANGE_AWARE_STAGES

    if config.stage not in RANGE_AWARE_STAGES:
        return None
    if spec.input_range is not None:
        return [float(v) for v in spec.input_range]
    return [float(v) for v in config.analysis_params.get("input_range", DEFAULT_INPUT_RANGE)]


def _run_task(config: ExperimentConfig, spec: Any, task_index: int) -> dict[str, Any]:
    """Run one task and return its result dictionary, never raising.

    Module-level so worker processes can execute it. The dictionary always
    carries ``status`` (``"success"``, ``"skipped"`` or ``"failed"``),
    ``wall_time``, ``encoding_params`` and ``input_range``.
    """
    t_task = time.monotonic()
    try:
        result = _execute_task(config, spec, task_index)
        result["status"] = "success"
    except _SkipTask as exc:
        result = {"status": "skipped", "reason": str(exc)}
    except Exception as exc:
        result = {
            "status": "failed",
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    result["wall_time"] = round(time.monotonic() - t_task, 3)
    result["encoding_params"] = spec.params
    result["input_range"] = _effective_input_range(config, spec)
    return result


def _run_baseline_task(config: ExperimentConfig, bl_name: str, seed: int) -> dict[str, Any]:
    """Run one classical baseline and return its result dictionary, never raising."""
    t_task = time.monotonic()
    try:
        result = _handle_classical_baseline(bl_name, config, seed)
        result["status"] = "success"
    except Exception as exc:
        result = {
            "status": "failed",
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    result["wall_time"] = round(time.monotonic() - t_task, 3)
    return result


def _execute_task(config: ExperimentConfig, spec: Any, task_index: int) -> dict[str, Any]:
    """Instantiate encoding and dispatch to the stage-specific handler.

    Parameters
    ----------
    config : ExperimentConfig
        Stage configuration.
    spec : EncodingSpec
        The encoding name, parameters and (optionally) input range.
    task_index : int
        Zero-based index used for deterministic seed computation.

    Returns
    -------
    dict[str, Any]
        Raw result dictionary from the analysis function.

    Raises
    ------
    _SkipTask
        If the task should be skipped (e.g. too many qubits).
    Exception
        Any exception from encoding instantiation or analysis.
    """
    stage = config.stage
    dispatch = _STAGE_HANDLERS.get(stage)
    if dispatch is None:
        raise ValueError(
            f"No handler registered for stage '{stage}'. "
            f"Available: {sorted(_STAGE_HANDLERS.keys())}"
        )
    seed = config.task_seed(task_index)

    # Stages 7-8 use dummy encodings — skip instantiation.
    if spec.name in ("__tradeoff__", "__report__"):
        return dispatch(None, config, seed)

    from encoding_atlas import get_encoding

    # Instantiate the encoding.
    try:
        encoding = get_encoding(spec.name, **spec.params)
    except Exception as exc:
        raise _SkipTask(
            f"Could not instantiate {spec.name}({spec.params}): {exc}"
        ) from exc

    # Guard: skip simulation-heavy stages for large qubit counts.
    if stage in ("expressibility", "entanglement", "trainability"):
        if encoding.n_qubits > _MAX_SIMULATION_QUBITS:
            raise _SkipTask(
                f"Skipping {spec.name} with {encoding.n_qubits} qubits "
                f"(max {_MAX_SIMULATION_QUBITS} for {stage} stage)."
            )
    # Noise stage has stricter limit due to density matrix memory
    if stage == "noise":
        max_noisy_qubits = 8
        if encoding.n_qubits > max_noisy_qubits:
            raise _SkipTask(
                f"Skipping {spec.name} with {encoding.n_qubits} qubits "
                f"(max {max_noisy_qubits} for noise stage due to density matrix memory)."
            )

    return dispatch(encoding, _task_config(config, spec), seed)


# ======================================================================
# Stage handlers
# ======================================================================
# Each handler receives (encoding, config, seed) and returns a dict.
# They import analysis functions locally to keep startup fast and to
# avoid import errors if optional backends are missing.
# ======================================================================

def _handle_resources(
    encoding: Any,
    config: ExperimentConfig,
    seed: int,
) -> dict[str, Any]:
    """Stage handler: resource profiling (no simulation)."""
    from encoding_atlas.analysis import count_resources, estimate_execution_time
    from encoding_atlas.core.exceptions import ValidationError

    # Some encodings (e.g., BasisEncoding) are data-dependent.
    # For those, count_resources requires input data or we use properties.
    try:
        summary = count_resources(encoding)
    except (ValueError, ValidationError) as exc:
        if "data-dependent" in str(exc).lower():
            # Fall back to properties-based resource counting.
            props = encoding.properties
            summary = {
                "n_qubits": props.n_qubits,
                "depth": props.depth,
                "gate_count": props.gate_count,
                "single_qubit_gates": props.single_qubit_gates,
                "two_qubit_gates": props.two_qubit_gates,
                "parameter_count": props.parameter_count,
                "is_data_dependent": True,
                "note": "Worst-case estimates from properties (data-dependent encoding)",
            }
        else:
            raise

    timing = estimate_execution_time(encoding)

    # count_resources returns a TypedDict — convert to plain dict.
    result: dict[str, Any] = dict(summary)
    result["estimated_time_us"] = timing.get("estimated_time_us", timing)
    result["encoding_name"] = type(encoding).__name__
    return result


def _handle_simulability(
    encoding: Any,
    config: ExperimentConfig,
    seed: int,
) -> dict[str, Any]:
    """Stage handler: simulability classification."""
    from encoding_atlas.analysis import check_simulability, is_clifford_circuit, is_matchgate_circuit

    sim_result = check_simulability(encoding, detailed=True)
    result: dict[str, Any] = dict(sim_result)
    result["is_clifford"] = is_clifford_circuit(encoding)
    result["is_matchgate"] = is_matchgate_circuit(encoding)
    result["encoding_name"] = type(encoding).__name__
    return result


def _handle_expressibility(
    encoding: Any,
    config: ExperimentConfig,
    seed: int,
) -> dict[str, Any]:
    """Stage handler: expressibility via fidelity sampling."""
    from encoding_atlas.analysis import compute_expressibility

    ap = config.analysis_params
    expr_result = compute_expressibility(
        encoding,
        n_samples=ap.get("n_samples", 5000),
        n_bins=ap.get("n_bins", 75),
        input_range=tuple(ap.get("input_range", (0.0, 6.283185307179586))),
        seed=seed,
        backend=config.backend,
        return_distributions=True,
        verbose=False,
    )

    # expr_result is a TypedDict when return_distributions=True.
    result: dict[str, Any] = dict(expr_result)
    result["encoding_name"] = type(encoding).__name__

    # Remove large array fields to keep checkpoint files small.
    # The full distributions can be recomputed if needed.
    for key in ("fidelity_distribution", "haar_distribution", "bin_edges"):
        result.pop(key, None)

    return result


def _handle_entanglement(
    encoding: Any,
    config: ExperimentConfig,
    seed: int,
) -> dict[str, Any]:
    """Stage handler: entanglement capability via Meyer-Wallach."""
    from encoding_atlas.analysis import compute_entanglement_capability

    # Non-entangling encodings have zero entanglement by definition.
    if not encoding.properties.is_entangling:
        return {
            "entanglement_capability": 0.0,
            "std_error": 0.0,
            "measure": "meyer_wallach",
            "per_qubit_entanglement": [0.0] * encoding.n_qubits,
            "note": "Non-entangling encoding; entanglement is zero by definition.",
            "encoding_name": type(encoding).__name__,
        }

    ap = config.analysis_params
    ent_result = compute_entanglement_capability(
        encoding,
        n_samples=ap.get("n_samples", 1000),
        input_range=tuple(ap.get("input_range", (0.0, 6.283185307179586))),
        seed=seed,
        backend=config.backend,
        measure=ap.get("measure", "meyer_wallach"),
        return_details=True,
        verbose=False,
    )

    result: dict[str, Any] = dict(ent_result)
    result["encoding_name"] = type(encoding).__name__

    # Convert numpy arrays to lists for JSON serialization.
    for key in ("per_qubit_entanglement", "entanglement_samples"):
        if key in result and hasattr(result[key], "tolist"):
            result[key] = result[key].tolist()

    return result


def _handle_trainability(
    encoding: Any,
    config: ExperimentConfig,
    seed: int,
) -> dict[str, Any]:
    """Stage handler: trainability via gradient variance analysis.

    Measures ``Var[∂C/∂θ]`` of the Stage 6a variational classifier built on
    the encoding. ``n_var_layers`` (``None``: one layer per qubit, at least
    two) and ``observable`` default to that classifier's own architecture and
    read-out, so the trainability column describes the model whose accuracy
    the atlas reports.
    """
    from encoding_atlas.analysis import estimate_trainability

    ap = config.analysis_params
    train_result = estimate_trainability(
        encoding,
        n_samples=ap.get("n_samples", 500),
        input_range=tuple(ap.get("input_range", (0.0, 6.283185307179586))),
        observable=ap.get("observable", "pauli_z"),
        seed=seed,
        backend=config.backend,
        return_details=True,
        verbose=False,
        n_var_layers=ap.get("n_var_layers"),
    )

    result: dict[str, Any] = dict(train_result)
    result["encoding_name"] = type(encoding).__name__

    # Convert numpy arrays (per-parameter variances, live-parameter mask) to
    # lists for JSON serialization.
    for key in ("per_parameter_variance", "live_parameter_mask"):
        if key in result and hasattr(result[key], "tolist"):
            result[key] = result[key].tolist()

    return result


def _handle_noise(
    encoding: Any,
    config: ExperimentConfig,
    seed: int,
) -> dict[str, Any]:
    """Stage handler: noise resilience analysis (Stage 5b).

    This handler computes:
    1. Ideal (noiseless) expressibility and entanglement baselines
    2. Noisy expressibility for each noise level
    3. Noisy entanglement for each noise level (entangling encodings only)
    4. Fidelity decay for each noise level
    5. Relative change metrics from ideal to noisy

    Parameters
    ----------
    encoding : BaseEncoding
        The encoding instance to analyze.
    config : ExperimentConfig
        Configuration containing noise_levels and sample counts.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict[str, Any]
        Results dictionary containing ideal and noisy metrics.
        For each noise level ``lvl``, the following change fields
        are included:

        - ``noisy_{lvl}_expressibility_change``: Relative change in
          expressibility, defined as
          ``(ideal - noisy) / ideal``.  Positive values indicate
          noise-induced degradation; **negative** values indicate
          that noise increased expressibility (noise can push the
          fidelity distribution closer to Haar-random).
        - ``noisy_{lvl}_entanglement_change``: Same convention for
          entanglement capability.
    """
    from experiments.noisy_analysis import (
        compute_noisy_expressibility,
        compute_noisy_entanglement,
        compute_fidelity_decay,
    )
    from encoding_atlas.analysis import (
        compute_expressibility,
        compute_entanglement_capability,
    )

    # Maximum qubits for noisy simulation (density matrices are 4^n)
    MAX_NOISY_QUBITS = 8

    ap = config.analysis_params
    noise_levels = ap.get("noise_levels", ["medium"])
    n_samples_expr = ap.get("n_samples_expressibility", 1000)
    n_samples_ent = ap.get("n_samples_entanglement", 500)
    n_samples_fid = ap.get("n_samples_fidelity", 100)
    input_range = tuple(ap.get("input_range", (0.0, 6.283185307179586)))

    result: dict[str, Any] = {
        "encoding_name": type(encoding).__name__,
        "n_qubits": encoding.n_qubits,
        "n_features": encoding.n_features,
        "is_entangling": encoding.properties.is_entangling,
    }

    # Check qubit count for noisy simulation
    if encoding.n_qubits > MAX_NOISY_QUBITS:
        result["status"] = "skipped"
        result["reason"] = (
            f"Encoding has {encoding.n_qubits} qubits, exceeds maximum "
            f"{MAX_NOISY_QUBITS} for noisy simulation."
        )
        logger.warning(
            "Skipping noisy analysis for %s: %d qubits exceeds max %d",
            type(encoding).__name__,
            encoding.n_qubits,
            MAX_NOISY_QUBITS,
        )
        return result

    # Compute ideal (noiseless) baselines using the library functions
    try:
        ideal_expr_result = compute_expressibility(
            encoding,
            n_samples=n_samples_expr,
            input_range=input_range,
            seed=seed,
            backend=config.backend,
            return_distributions=True,
        )
        result["ideal_expressibility"] = ideal_expr_result["expressibility"]
        result["ideal_kl_divergence"] = ideal_expr_result["kl_divergence"]
        result["ideal_mean_fidelity"] = ideal_expr_result["mean_fidelity"]
    except Exception as e:
        logger.warning("Failed to compute ideal expressibility: %s", e)
        result["ideal_expressibility"] = None
        result["ideal_expressibility_error"] = str(e)

    # Ideal entanglement (only for entangling encodings)
    if encoding.properties.is_entangling and encoding.n_qubits >= 2:
        try:
            ideal_ent_result = compute_entanglement_capability(
                encoding,
                n_samples=n_samples_ent,
                input_range=input_range,
                seed=seed,
                backend=config.backend,
                return_details=True,
            )
            result["ideal_entanglement"] = ideal_ent_result["entanglement_capability"]
            result["ideal_entanglement_std_error"] = ideal_ent_result["std_error"]
        except Exception as e:
            logger.warning("Failed to compute ideal entanglement: %s", e)
            result["ideal_entanglement"] = None
            result["ideal_entanglement_error"] = str(e)
    else:
        result["ideal_entanglement"] = 0.0
        result["ideal_entanglement_note"] = "Non-entangling encoding or single qubit"

    # Compute noisy metrics for each noise level
    for noise_level in noise_levels:
        prefix = f"noisy_{noise_level}"

        # Noisy expressibility
        try:
            noisy_expr = compute_noisy_expressibility(
                encoding,
                noise_level=noise_level,
                n_samples=n_samples_expr,
                seed=seed + 100,  # Offset seed for noisy computation
                input_range=input_range,
            )
            result[f"{prefix}_expressibility"] = noisy_expr["noisy_expressibility"]
            result[f"{prefix}_kl_divergence"] = noisy_expr["noisy_kl_divergence"]
            result[f"{prefix}_mean_fidelity"] = noisy_expr["noisy_mean_fidelity"]
            result[f"{prefix}_expr_status"] = noisy_expr["status"]

            # Relative change: (ideal - noisy) / ideal.
            # Positive means noise degraded the metric; negative
            # means noise *increased* expressibility (randomness
            # pushing the distribution closer to Haar).
            if (
                result.get("ideal_expressibility") is not None
                and result["ideal_expressibility"] > 0
            ):
                change = (
                    result["ideal_expressibility"] - noisy_expr["noisy_expressibility"]
                ) / result["ideal_expressibility"]
                result[f"{prefix}_expressibility_change"] = change
            else:
                result[f"{prefix}_expressibility_change"] = None

        except Exception as e:
            logger.warning(
                "Failed to compute noisy expressibility at %s: %s", noise_level, e
            )
            result[f"{prefix}_expressibility"] = None
            result[f"{prefix}_expr_error"] = str(e)
            result[f"{prefix}_expr_status"] = "failed"

        # Noisy entanglement (only for entangling encodings with >= 2 qubits)
        if encoding.properties.is_entangling and encoding.n_qubits >= 2:
            try:
                noisy_ent = compute_noisy_entanglement(
                    encoding,
                    noise_level=noise_level,
                    n_samples=n_samples_ent,
                    seed=seed + 200,
                    input_range=input_range,
                )
                result[f"{prefix}_entanglement"] = noisy_ent["noisy_entanglement"]
                result[f"{prefix}_linear_entropy"] = noisy_ent["noisy_linear_entropy_avg"]
                result[f"{prefix}_ent_status"] = noisy_ent["status"]

                # Relative change: (ideal - noisy) / ideal.
                # Same sign convention as expressibility_change.
                if (
                    result.get("ideal_entanglement") is not None
                    and result["ideal_entanglement"] > 0
                ):
                    change = (
                        result["ideal_entanglement"] - noisy_ent["noisy_entanglement"]
                    ) / result["ideal_entanglement"]
                    result[f"{prefix}_entanglement_change"] = change
                else:
                    result[f"{prefix}_entanglement_change"] = None

            except Exception as e:
                logger.warning(
                    "Failed to compute noisy entanglement at %s: %s", noise_level, e
                )
                result[f"{prefix}_entanglement"] = None
                result[f"{prefix}_ent_error"] = str(e)
                result[f"{prefix}_ent_status"] = "failed"
        else:
            result[f"{prefix}_entanglement"] = 0.0
            result[f"{prefix}_ent_status"] = "skipped_non_entangling"

        # Fidelity decay
        try:
            fidelity_result = compute_fidelity_decay(
                encoding,
                noise_level=noise_level,
                n_samples=n_samples_fid,
                seed=seed + 300,
                input_range=input_range,
            )
            result[f"{prefix}_fidelity_mean"] = fidelity_result["mean_fidelity"]
            result[f"{prefix}_fidelity_std"] = fidelity_result["std_fidelity"]
            result[f"{prefix}_fidelity_decay"] = fidelity_result["fidelity_decay"]
            result[f"{prefix}_fidelity_status"] = fidelity_result["status"]

        except Exception as e:
            logger.warning(
                "Failed to compute fidelity decay at %s: %s", noise_level, e
            )
            result[f"{prefix}_fidelity_mean"] = None
            result[f"{prefix}_fidelity_error"] = str(e)
            result[f"{prefix}_fidelity_status"] = "failed"

    # Overall status
    has_failures = any(
        result.get(f"noisy_{nl}_expr_status") == "failed"
        or result.get(f"noisy_{nl}_expr_status") == "noise_failure"
        for nl in noise_levels
    )
    result["status"] = "partial" if has_failures else "success"

    return result


def _nested_protocol(config: ExperimentConfig) -> tuple[tuple[Any, ...], int]:
    """The stage's candidate feature ranges and inner fold count."""
    from experiments.nested_cv import (
        DEFAULT_FEATURE_RANGES,
        DEFAULT_INNER_FOLDS,
        normalize_feature_ranges,
    )

    ap = config.analysis_params
    ranges = normalize_feature_ranges(ap.get("feature_ranges", DEFAULT_FEATURE_RANGES))
    return ranges, int(ap.get("n_inner_folds", DEFAULT_INNER_FOLDS))


def _run_nested_classification(
    config: ExperimentConfig,
    *,
    n_features: int | None,
    evaluate: Any,
    run_metadata: Any,
    loss_curve: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run the nested cross-validation protocol on every configured dataset.

    Shared by the VQC, kernel and classical-baseline handlers so every model
    sees the same datasets, splits, transforms and candidate ranges. Every run
    repeats the cross-validation with its own split, so runs are repetitions
    also for models without randomness.

    Parameters
    ----------
    config : ExperimentConfig
        Stage configuration.
    n_features : int or None
        Feature count the model accepts; datasets of another width are
        recorded as skipped. ``None`` accepts every dataset.
    evaluate : callable
        ``(dataset_index, runs) -> Outcomes`` where ``runs`` holds one
        :class:`experiments.classification.NestedFeatures` per run.
    run_metadata : callable
        ``(dataset_index, run) -> dict`` of model seeds recorded with each run
        next to its ``cv_fold_seed``.
    loss_curve : bool
        Forwarded to :func:`experiments.classification.assemble_nested_result`.

    Returns
    -------
    dict
        Dataset name to dataset result.
    """
    from experiments.classification import assemble_nested_result, build_nested_features
    from experiments.datasets import DATASET_N_FEATURES, load_raw_dataset
    from experiments.nested_cv import REFERENCE_RANGE

    ap = config.analysis_params
    datasets = ap.get("datasets", ["moons"])
    n_runs = ap.get("n_runs", 10)
    n_folds = ap.get("n_folds", 5)
    max_samples = ap.get("max_samples")
    ranges, n_inner = _nested_protocol(config)

    results: dict[str, dict[str, Any]] = {}
    for dataset_idx, dataset_name in enumerate(datasets):
        dataset_n_features = DATASET_N_FEATURES.get(dataset_name)
        if dataset_n_features is None:
            results[dataset_name] = {
                "status": "skipped",
                "reason": f"Unknown dataset: {dataset_name}",
            }
            continue
        if n_features is not None and dataset_n_features != n_features:
            results[dataset_name] = {
                "status": "skipped",
                "reason": (
                    f"Feature mismatch: dataset has {dataset_n_features}, "
                    f"encoding needs {n_features}"
                ),
            }
            continue

        # Split seeds depend on (base_seed, dataset, run) only — NOT on the
        # encoding, the model or the stage — so every model of every stage
        # is evaluated on identical data, splits and inner splits. The data
        # are the same for every run.
        t_dataset = time.monotonic()
        try:
            X_raw, y = load_raw_dataset(
                dataset_name, seed=config.cv_fold_seed(dataset_idx), max_samples=max_samples,
            )
        except Exception as e:
            results[dataset_name] = {
                "status": "failed",
                "reason": f"Failed to load dataset: {str(e)}",
            }
            continue

        try:
            runs = [
                build_nested_features(
                    dataset_name,
                    X_raw,
                    y,
                    ranges=ranges,
                    n_outer=n_folds,
                    outer_seed=config.cv_fold_seed(dataset_idx, run),
                    n_inner=n_inner,
                    inner_seed=lambda o, d=dataset_idx, r=run: config.inner_cv_seed(d, o, r),
                )
                for run in range(n_runs)
            ]
            dataset_result = assemble_nested_result(
                runs,
                evaluate(dataset_idx, runs),
                reference_range=REFERENCE_RANGE,
                run_metadata=lambda run, d=dataset_idx: {
                    "cv_fold_seed": config.cv_fold_seed(d, run),
                    **run_metadata(d, run),
                },
                loss_curve=loss_curve,
            )
        except Exception as e:
            logger.error("Dataset %s failed: %s", dataset_name, e)
            dataset_result = {
                "status": "failed",
                "reason": str(e),
                "traceback": traceback.format_exc(),
            }
        dataset_result["wall_time_seconds"] = round(time.monotonic() - t_dataset, 3)
        results[dataset_name] = dataset_result
    return results


def _handle_vqc(
    encoding: Any,
    config: ExperimentConfig,
    seed: int,
) -> dict[str, Any]:
    """Stage handler: VQC classification benchmark (Stage 6a).

    For each dataset whose width matches the encoding, the feature range is
    selected by nested cross-validation (:mod:`experiments.nested_cv`):

    1. Outer stratified folds; inside each outer training set, inner
       stratified folds. PCA and min-max scaling are fitted on each split's
       training rows.
    2. For every run, split and candidate range, a VQC is trained
       (:func:`experiments.vqc.train_vqc_batch`, which reproduces
       :meth:`experiments.vqc.VQCClassifier.fit` exactly) and scored on the
       split's evaluation rows.
    3. Each (run, outer fold) selects the range with the best mean inner
       accuracy; its headline metrics are those of the outer model trained
       at that range. The outer accuracy at every range is reported too
       (``range_sensitivity``).

    Seed strategy (see ``PHASE_4_EXPERIMENT_PLAN.md §Seed Strategy``):

    - **CV fold generation** uses ``config.cv_fold_seed(dataset_idx, run)`` and
      **inner folds** ``config.inner_cv_seed(dataset_idx, outer_fold, run)``;
      both depend only on (base seed, dataset, run), so all encodings and
      classical baselines are evaluated on identical splits.
    - **VQC weight initialisation** uses
      ``config.fold_init_seed(config.vqc_run_seed(encoding_index, dataset_idx,
      run_idx), fold_idx)`` for outer models, as before, and
      ``config.inner_init_seed(...)`` of that for inner models. A model's
      seed never depends on the candidate range, so ranges are compared from
      identical initial angles.

    .. note::
       TrainableEncoding (E13) has learnable parameters in the encoding
       layer itself.  The VQC pipeline only optimises the variational-layer
       parameters (``params_``), not the encoding parameters.  This is by
       design: all encodings are evaluated under a standardised protocol
       where the encoding acts as a fixed feature map.  Joint optimisation
       of encoding and variational parameters is left to future work.

    .. note::
       ``vqc_params["n_var_layers"]`` of ``None`` (the published
       configuration) uses one variational layer per qubit, and at least two.
       With fewer layers than qubits ``⟨Z₀⟩`` does not depend on the remaining
       qubits, and the accuracy would describe an encoding of part of the
       data. The number used is recorded with the result.

    Parameters
    ----------
    encoding : BaseEncoding
        The encoding instance to benchmark.
    config : ExperimentConfig
        Configuration containing datasets, n_runs, n_folds, n_inner_folds,
        feature_ranges and vqc_params.
    seed : int
        ``task_seed(task_index)`` — equals ``stage_seed + encoding_index``.

    Returns
    -------
    dict[str, Any]
        Per-dataset results; see
        :func:`experiments.classification.assemble_nested_result`.
    """
    from encoding_atlas.analysis._variational import resolve_n_var_layers
    from experiments.classification import encode_nested_features, evaluate_vqc

    ap = config.analysis_params
    vqc_params = ap.get("vqc_params", {})
    n_var_layers = resolve_n_var_layers(vqc_params.get("n_var_layers"), encoding.n_qubits)

    # Derive encoding_index from the task seed:
    #   seed == stage_seed + encoding_index  (set by _execute_task)
    encoding_index = seed - config.stage_seed

    def evaluate(dataset_idx: int, runs: Any) -> Any:
        return evaluate_vqc(
            runs,
            encode_nested_features(encoding, runs, config.backend),
            outer_seed=lambda run, fold: config.fold_init_seed(
                config.vqc_run_seed(encoding_index, dataset_idx, run), fold
            ),
            inner_seed=config.inner_init_seed,
            n_var_layers=n_var_layers,
            lr=vqc_params.get("lr", 0.01),
            epochs=vqc_params.get("epochs", 100),
        )

    def run_metadata(dataset_idx: int, run: int) -> dict[str, Any]:
        return {"vqc_run_seed": config.vqc_run_seed(encoding_index, dataset_idx, run)}

    return {
        "schema_version": "2.0",
        "encoding_name": type(encoding).__name__,
        "n_qubits": encoding.n_qubits,
        "n_features": encoding.n_features,
        "n_var_layers": n_var_layers,
        "datasets": _run_nested_classification(
            config,
            n_features=encoding.n_features,
            evaluate=evaluate,
            run_metadata=run_metadata,
            loss_curve=True,
        ),
    }


def _handle_kernel(
    encoding: Any,
    config: ExperimentConfig,
    seed: int,
) -> dict[str, Any]:
    """Stage handler: Quantum kernel classification benchmark (Stage 6b).

    The fidelity kernel ``K[i, j] = |⟨φ(xᵢ)|φ(xⱼ)⟩|²`` is used with an SVM
    (precomputed kernel, ``C = 1``). As in Stage 6a, the feature range is
    selected by nested cross-validation and every transform is fitted on
    training rows only; see :func:`_handle_vqc`.

    Kernel-target alignment (uncentered, Cristianini 2002; centered, Cortes
    2012) is computed on each outer fold's *training* kernel — the kernel the
    SVM was fitted on — never on test rows. The dataset value is the mean
    over outer folds at each fold's selected range; ``by_range`` holds it at
    every range.

    The SVM on a precomputed kernel is deterministic; the variation between
    runs is that of their cross-validation splits.

    Seed strategy (see ``PHASE_4_EXPERIMENT_PLAN.md §Seed Strategy``):

    - **CV fold generation** and **inner folds** as in Stage 6a.
    - **SVM random state** uses ``config.fold_init_seed(
      config.kernel_run_seed(encoding_idx, dataset_idx, run), fold_idx)``. It
      has no effect on a precomputed-kernel SVM without probability
      estimates and is recorded for completeness.

    Parameters
    ----------
    encoding : BaseEncoding
        The encoding instance to benchmark.
    config : ExperimentConfig
        Configuration containing datasets, n_runs, n_folds, n_inner_folds and
        feature_ranges.
    seed : int
        ``task_seed(task_index)`` — equals ``stage_seed + encoding_index``.

    Returns
    -------
    dict[str, Any]
        Per-dataset results; see
        :func:`experiments.classification.assemble_nested_result`.
    """
    from experiments.classification import encode_nested_features, evaluate_kernel

    encoding_index = seed - config.stage_seed

    def evaluate(dataset_idx: int, runs: Any) -> Any:
        return evaluate_kernel(
            runs,
            encode_nested_features(encoding, runs, config.backend),
            svm_seed=lambda run, fold: config.fold_init_seed(
                config.kernel_run_seed(encoding_index, dataset_idx, run), fold
            ),
            compute_alignment=bool(config.analysis_params.get("compute_alignment", True)),
        )

    def run_metadata(dataset_idx: int, run: int) -> dict[str, Any]:
        return {"kernel_run_seed": config.kernel_run_seed(encoding_index, dataset_idx, run)}

    datasets = _run_nested_classification(
        config,
        n_features=encoding.n_features,
        evaluate=evaluate,
        run_metadata=run_metadata,
    )
    # Every evaluated dataset carries the alignment keys, ``None`` when
    # alignment was not computed.
    for dataset_result in datasets.values():
        if "protocol" in dataset_result:
            dataset_result.setdefault("kernel_target_alignment", None)
            dataset_result.setdefault("centered_kernel_target_alignment", None)
    return {
        "schema_version": "2.0",
        "encoding_name": type(encoding).__name__,
        "n_qubits": encoding.n_qubits,
        "n_features": encoding.n_features,
        "datasets": datasets,
    }


def _handle_classical_baseline(
    baseline_name: str,
    config: ExperimentConfig,
    seed: int,
) -> dict[str, Any]:
    """Run a classical baseline classifier across all compatible datasets.

    The baseline goes through the same nested protocol as the VQC — the same
    splits, transforms and candidate ranges, with the range selected on the
    same inner folds — so classical and quantum results stay paired fold by
    fold and every model chooses its input scale by the same procedure.

    Seed strategy (see ``PHASE_4_EXPERIMENT_PLAN.md §Seed Strategy``):

    - **CV fold generation** and **inner folds** as in Stage 6a.
    - **Classifier random state** uses
      ``config.fold_init_seed(stage_seed + 2000 + dataset_idx * 10 + run_idx,
      fold_idx)`` for outer models, as before, and
      ``config.inner_init_seed(...)`` of that for inner models.

    Parameters
    ----------
    baseline_name : str
        Name of the classical classifier (e.g. ``"svm_rbf"``).
        Must be recognised by :func:`~experiments.classical_baselines.get_classical_baseline`.
    config : ExperimentConfig
        Configuration containing datasets, n_runs, n_folds, n_inner_folds and
        feature_ranges.
    seed : int
        ``config.stage_seed`` (set by :meth:`_run_classical_baselines`).

    Returns
    -------
    dict[str, Any]
        Results dictionary keyed by dataset name; see
        :func:`experiments.classification.assemble_nested_result`.
    """
    from experiments.classification import evaluate_baseline

    # seed is config.stage_seed (encoding-independent by construction).
    stage_seed = seed

    def evaluate(dataset_idx: int, runs: Any) -> Any:
        return evaluate_baseline(
            baseline_name,
            runs,
            outer_seed=lambda run, fold: config.fold_init_seed(
                stage_seed + 2000 + dataset_idx * 10 + run, fold
            ),
            inner_seed=config.inner_init_seed,
        )

    return {
        "schema_version": "2.0",
        "method": "classical_baseline",
        "baseline_name": baseline_name,
        "datasets": _run_nested_classification(
            config,
            n_features=None,
            evaluate=evaluate,
            run_metadata=lambda dataset_idx, run: {},
        ),
    }


def _handle_tradeoff(
    encoding: Any,
    config: ExperimentConfig,
    seed: int,
) -> dict[str, Any]:
    """Stage handler: Tradeoff analysis (Stage 7).

    This handler ignores the encoding argument (which is a dummy)
    and instead loads all prior stage results for cross-stage analysis.
    """
    from experiments.tradeoff import run_tradeoff_analysis

    ap = config.analysis_params
    stage_dirs = ap.get("stage_dirs", {})
    figure_dir = ap.get("figure_dir", "experiments/results/figures")
    generate_plots = ap.get("generate_plots", True)
    sensitivity_n_samples = ap.get("sensitivity_n_samples", 1000)

    return run_tradeoff_analysis(
        stage_dirs=stage_dirs,
        output_dir=config.output_dir,
        figure_dir=figure_dir,
        seed=seed,
        generate_plots=generate_plots,
        sensitivity_n_samples=sensitivity_n_samples,
    )


def _handle_report(
    encoding: Any,
    config: ExperimentConfig,
    seed: int,
) -> dict[str, Any]:
    """Stage handler: Report generation (Stage 8).

    This handler ignores the encoding argument (which is a dummy)
    and compiles all prior stage results into publication-ready outputs.
    """
    from experiments.report import generate_report

    ap = config.analysis_params
    stage_dirs = ap.get("stage_dirs", {})
    tradeoff_dir = ap.get("tradeoff_dir", "experiments/results/raw/stage7_tradeoff")
    figure_dir = ap.get("figure_dir", "experiments/results/figures")
    sensitivity_dir = ap.get("sensitivity_dir")
    table_dir = ap.get("table_dir")
    generate_tables = ap.get("generate_tables", True)

    return generate_report(
        stage_dirs=stage_dirs,
        tradeoff_dir=tradeoff_dir,
        output_dir=config.output_dir,
        figure_dir=figure_dir,
        sensitivity_dir=sensitivity_dir,
        table_dir=table_dir,
        generate_tables=generate_tables,
    )


# Handler registry — maps stage name to handler function.
_STAGE_HANDLERS: dict[str, Any] = {
    "resources": _handle_resources,
    "simulability": _handle_simulability,
    "expressibility": _handle_expressibility,
    "entanglement": _handle_entanglement,
    "trainability": _handle_trainability,
    "noise": _handle_noise,
    "vqc": _handle_vqc,
    "kernel": _handle_kernel,
    "tradeoff": _handle_tradeoff,
    "report": _handle_report,
}


# ======================================================================
# Internal helpers
# ======================================================================

class _SkipTask(Exception):
    """Raised when a task should be skipped (not a real error)."""


def _print_header(stage: str, total: int, resume: bool) -> None:
    """Print a stage execution header to stdout."""
    mode = "RESUME" if resume else "FRESH"
    print(f"\n{'=' * 70}")
    print(f"  Stage: {stage}  |  Tasks: {total}  |  Mode: {mode}")
    print(f"{'=' * 70}")
    sys.stdout.flush()


def _print_progress(
    tag: str,
    exp_id: str,
    current: int,
    total: int,
    *,
    note: str = "",
) -> None:
    """Print a single task progress line."""
    suffix = f"  ({note})" if note else ""
    print(f"  [{tag}] ({current:>4d}/{total}) {exp_id}{suffix}")
    sys.stdout.flush()


def _print_footer(summary: dict[str, Any]) -> None:
    """Print a stage completion footer."""
    print(f"\n{'=' * 70}")
    print(
        f"  Done: {summary['completed']} completed, "
        f"{summary['skipped']} skipped, "
        f"{summary['failed']} failed  |  "
        f"Wall time: {summary['wall_time']:.1f}s"
    )
    print(f"{'=' * 70}\n")
    sys.stdout.flush()
