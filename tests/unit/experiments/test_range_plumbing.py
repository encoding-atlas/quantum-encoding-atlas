"""How input ranges travel from a stage config to a stage record.

Property stages may measure an encoding at several input ranges; each range
is its own task with its own experiment ID, and the range a task sampled from
is recorded with its result so Stage 7 can read every property at the range
the benchmark selected. Tasks that existed before ranges did keep their
position, seed and checkpoint identity.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from experiments.checkpoint import CheckpointManager
from experiments.config import (
    CLASSIFICATION_STAGES,
    DEFAULT_INPUT_RANGE,
    RANGE_AWARE_STAGES,
    EncodingSpec,
    config_to_dict,
    load_config,
)

# Tiny sample counts keep these tests fast; the estimators warn about them.
pytestmark = pytest.mark.filterwarnings("ignore:n_samples=.*:UserWarning")

PI = math.pi
GRID = [[0.0, PI / 4], [0.0, PI / 2], [0.0, PI], [0.0, 2 * PI]]


def _write(tmp_path: Path, config: dict) -> str:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def _property_config(stage: str = "trainability", **analysis: object) -> dict:
    return {
        "stage": stage,
        "seed": 42,
        "encodings": [
            {"name": "iqp", "params": {"n_features": [2, 4], "reps": [1, 2]}},
            {
                "name": "iqp",
                "params": {"n_features": [2, 4], "reps": 2},
                "input_ranges": GRID,
            },
        ],
        "analysis_params": {"n_samples": 20, "input_range": [0.0, 2 * PI], **analysis},
    }


class TestConfigExpansion:
    def test_listed_ranges_become_tasks_and_duplicates_are_dropped(
        self, tmp_path: Path
    ) -> None:
        config = load_config(_write(tmp_path, _property_config()))
        specs = [
            (s.params["n_features"], s.params["reps"], s.input_range)
            for s in config.encoding_specs
        ]
        # The four default-range tasks keep positions 0-3 (and seeds 5042-5045).
        assert specs[:4] == [(2, 1, None), (2, 2, None), (4, 1, None), (4, 2, None)]
        assert specs[4:] == [
            (2, 2, (0.0, PI / 4)),
            (2, 2, (0.0, PI / 2)),
            (2, 2, (0.0, PI)),
            (4, 2, (0.0, PI / 4)),
            (4, 2, (0.0, PI / 2)),
            (4, 2, (0.0, PI)),
        ]
        assert [config.task_seed(i) for i in range(4)] == [5042, 5043, 5044, 5045]

    def test_ranges_without_the_default(self, tmp_path: Path) -> None:
        raw = _property_config()
        raw["encodings"] = [
            {
                "name": "iqp",
                "params": {"n_features": 2},
                "input_ranges": [[0, 1.0], [0, 2.0]],
            }
        ]
        specs = load_config(_write(tmp_path, raw)).encoding_specs
        assert [s.input_range for s in specs] == [(0.0, 1.0), (0.0, 2.0)]

    def test_default_range_follows_the_stage(self, tmp_path: Path) -> None:
        raw = _property_config(input_range=[0.0, PI])
        specs = load_config(_write(tmp_path, raw)).encoding_specs
        assert (0.0, PI) not in {s.input_range for s in specs}
        assert (0.0, 2 * PI) in {s.input_range for s in specs}

    def test_input_ranges_rejected_outside_range_aware_stages(
        self, tmp_path: Path
    ) -> None:
        raw = _property_config(stage="resources")
        with pytest.raises(ValueError, match="does not sample an input range"):
            load_config(_write(tmp_path, raw))

    @pytest.mark.parametrize("bad", [[[1.0, 0.0]], [], "x", [[0, 1], [0, 1]]])
    def test_invalid_input_ranges(self, tmp_path: Path, bad: object) -> None:
        raw = _property_config()
        raw["encodings"][1]["input_ranges"] = bad
        with pytest.raises(ValueError):
            load_config(_write(tmp_path, raw))

    def test_invalid_stage_input_range(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            load_config(_write(tmp_path, _property_config(input_range=[2.0, 1.0])))

    @pytest.mark.parametrize(
        ("analysis", "message"),
        [
            ({"feature_ranges": [[0, 1], [0, 1]]}, "duplicate"),
            ({"feature_ranges": []}, "non-empty"),
            ({"n_inner_folds": 1}, "n_inner_folds"),
            ({"n_inner_folds": True}, "n_inner_folds"),
        ],
    )
    def test_classification_parameters_validated(
        self, tmp_path: Path, analysis: dict, message: str
    ) -> None:
        raw = {
            "stage": "vqc",
            "encodings": [{"name": "angle", "params": {"n_features": 2}}],
            "analysis_params": analysis,
        }
        with pytest.raises(ValueError, match=message):
            load_config(_write(tmp_path, raw))

    def test_effective_config_records_ranges(self, tmp_path: Path) -> None:
        specs = config_to_dict(load_config(_write(tmp_path, _property_config())))[
            "encoding_specs"
        ]
        assert "input_range" not in specs[0]
        assert specs[4]["input_range"] == [0.0, PI / 4]

    def test_spec_normalises_its_range(self) -> None:
        assert EncodingSpec("iqp", {}, input_range=[0, 1]).input_range == (0.0, 1.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            EncodingSpec("iqp", {}, input_range=(1.0, 0.0))

    def test_stage_sets(self) -> None:
        assert {
            "expressibility",
            "entanglement",
            "trainability",
            "noise",
        } == RANGE_AWARE_STAGES
        assert {"vqc", "kernel"} == CLASSIFICATION_STAGES
        assert pytest.approx((0.0, 2 * PI)) == DEFAULT_INPUT_RANGE


class TestSeeds:
    @pytest.fixture()
    def config(self, tmp_path: Path):
        raw = {
            "stage": "vqc",
            "seed": 42,
            "encodings": [{"name": "angle", "params": {}}],
        }
        return load_config(_write(tmp_path, raw))

    def test_inner_cv_seed_depends_on_dataset_and_fold_only(self, config) -> None:
        seeds = {config.inner_cv_seed(d, o) for d in range(8) for o in range(5)}
        assert len(seeds) == 40
        assert config.inner_cv_seed(3, 0) == config.cv_fold_seed(3) + 1000

    def test_every_run_has_its_own_outer_and_inner_splits(self, config) -> None:
        outer = {config.cv_fold_seed(d, r) for d in range(8) for r in range(20)}
        inner = {
            config.inner_cv_seed(d, o, r)
            for d in range(8)
            for o in range(10)
            for r in range(20)
        }
        assert len(outer) == 8 * 20
        assert len(inner) == 8 * 10 * 20
        assert not outer & inner

    def test_run_zero_keeps_the_seeds_of_earlier_results(self, config) -> None:
        assert config.cv_fold_seed(3) == config.cv_fold_seed(3, 0) == 45
        assert config.inner_cv_seed(3, 1) == config.inner_cv_seed(3, 1, 0) == 2045

    def test_inner_init_seeds_never_collide_with_outer_seeds(self, config) -> None:
        outer = {
            config.fold_init_seed(config.vqc_run_seed(e, d, r), f)
            for e in range(40)
            for d in range(8)
            for r in range(10)
            for f in range(5)
        }
        inner = {config.inner_init_seed(s, i) for s in outer for i in range(3)}
        assert not outer & inner
        assert len(inner) == 3 * len(outer)


class TestExperimentIds:
    def test_default_range_ids_are_unchanged(self) -> None:
        params = {"n_features": 4, "reps": 2}
        assert CheckpointManager.get_experiment_id("expressibility", "iqp", params) == (
            CheckpointManager.get_experiment_id(
                "expressibility", "iqp", params, input_range=None
            )
        )
        # The identifier the published checkpoints use.
        assert (
            CheckpointManager.get_experiment_id(
                "expressibility", "iqp", params, "expressibility"
            )
            == "expressibility/iqp/nf4_reps2_4a5f7485/expressibility"
        )

    def test_ranges_get_distinct_ids(self) -> None:
        ids = {
            CheckpointManager.get_experiment_id(
                "noise", "iqp", {"n_features": 2}, input_range=r
            )
            for r in GRID
        }
        ids.add(CheckpointManager.get_experiment_id("noise", "iqp", {"n_features": 2}))
        assert len(ids) == len(GRID) + 1
        assert "_rng0-0.7854_" in CheckpointManager.get_experiment_id(
            "noise", "iqp", {"n_features": 2}, input_range=GRID[0]
        )


class TestRunner:
    def test_records_carry_the_sampled_range(self, tmp_path: Path) -> None:
        from experiments.runner import ExperimentRunner

        raw = _property_config()
        raw["encodings"] = [
            {
                "name": "iqp",
                "params": {"n_features": 2, "reps": 1},
                "input_ranges": GRID,
            }
        ]
        raw["output_dir"] = str(tmp_path / "out")
        summary = ExperimentRunner(_write(tmp_path, raw), resume=False).run()
        assert summary["completed"] == 4
        records = json.loads((tmp_path / "out" / "summary.json").read_text())["results"]
        assert [r["input_range"] for r in records] == [
            GRID[3],
            GRID[0],
            GRID[1],
            GRID[2],
        ]
        values = [r["result"]["gradient_variance"] for r in records]
        assert len(set(values)) == 4  # the range reaches the analysis

    def test_stages_without_ranges_record_none(self, tmp_path: Path) -> None:
        from experiments.runner import ExperimentRunner

        raw = {
            "stage": "resources",
            "encodings": [{"name": "angle", "params": {"n_features": 2}}],
            "output_dir": str(tmp_path / "out"),
        }
        ExperimentRunner(_write(tmp_path, raw), resume=False).run()
        records = json.loads((tmp_path / "out" / "summary.json").read_text())["results"]
        assert records[0]["input_range"] is None

    def test_resume_restores_the_range(self, tmp_path: Path) -> None:
        from experiments.runner import ExperimentRunner

        raw = _property_config()
        raw["encodings"] = [
            {
                "name": "iqp",
                "params": {"n_features": 2, "reps": 1},
                "input_ranges": GRID[:2],
            }
        ]
        raw["output_dir"] = str(tmp_path / "out")
        path = _write(tmp_path, raw)
        ExperimentRunner(path, resume=False).run()
        first = (tmp_path / "out" / "summary.json").read_text()
        summary = ExperimentRunner(path, resume=True).run()
        assert summary["skipped"] == 2
        assert (
            json.loads(first)["results"]
            == json.loads((tmp_path / "out" / "summary.json").read_text())["results"]
        )

    def test_workers_must_be_positive(self, tmp_path: Path) -> None:
        from experiments.runner import ExperimentRunner

        path = _write(
            tmp_path, {**_property_config(), "output_dir": str(tmp_path / "o")}
        )
        for bad in (0, -1, True, 1.5):
            with pytest.raises(ValueError, match="workers"):
                ExperimentRunner(path, workers=bad)  # type: ignore[arg-type]

    def test_results_do_not_depend_on_worker_count(self, tmp_path: Path) -> None:
        from experiments.runner import ExperimentRunner

        def run(workers: int) -> list:
            raw = _property_config()
            raw["encodings"] = [
                {
                    "name": "angle",
                    "params": {"n_features": 2},
                    "input_ranges": GRID[:2],
                },
                {"name": "iqp", "params": {"n_features": 2, "reps": 1}},
                {"name": "zz_feature_map", "params": {"n_features": 2, "reps": 1}},
            ]
            raw["output_dir"] = str(tmp_path / f"w{workers}")
            ExperimentRunner(_write(tmp_path, raw), resume=False, workers=workers).run()
            records = json.loads(
                (tmp_path / f"w{workers}" / "summary.json").read_text()
            )["results"]
            for r in records:
                r.pop("wall_time")
                r["result"].pop("wall_time")
            return records

        assert run(1) == run(3)


class TestNoiseInputRange:
    def test_default_range_draws_are_unchanged(self) -> None:
        """Passing [0, 2π] explicitly reproduces the default exactly."""
        from encoding_atlas import get_encoding
        from experiments.noisy_analysis import compute_fidelity_decay

        encoding = get_encoding("angle", n_features=2)
        a = compute_fidelity_decay(encoding, "medium", n_samples=12, seed=3)
        b = compute_fidelity_decay(
            encoding, "medium", n_samples=12, seed=3, input_range=(0.0, 2 * np.pi)
        )
        assert a["mean_fidelity"] == b["mean_fidelity"]

    def test_range_is_honoured(self) -> None:
        from encoding_atlas import get_encoding
        from experiments.noisy_analysis import (
            compute_noisy_entanglement,
            compute_noisy_expressibility,
        )

        encoding = get_encoding("iqp", n_features=2, reps=1)
        wide = compute_noisy_expressibility(encoding, "medium", n_samples=60, seed=1)
        narrow = compute_noisy_expressibility(
            encoding, "medium", n_samples=60, seed=1, input_range=(0.0, 0.1)
        )
        assert narrow["noisy_mean_fidelity"] > wide["noisy_mean_fidelity"]
        ent_narrow = compute_noisy_entanglement(
            encoding, "medium", n_samples=60, seed=1, input_range=(0.0, 0.1)
        )
        ent_wide = compute_noisy_entanglement(encoding, "medium", n_samples=60, seed=1)
        assert ent_narrow["noisy_entanglement"] < ent_wide["noisy_entanglement"]

    @pytest.mark.parametrize("bad", [(1.0, 0.0), (0.0, float("inf")), (0.0,), "ab"])
    def test_invalid_range(self, bad: object) -> None:
        from encoding_atlas import get_encoding
        from experiments.noisy_analysis import compute_fidelity_decay

        with pytest.raises(ValueError, match="input_range"):
            compute_fidelity_decay(get_encoding("angle", n_features=2), "medium", n_samples=12, input_range=bad)  # type: ignore[arg-type]
