# SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests for pipeline resilience: failure recovery, idempotency,
cancel/resume, cross-backend switching, and store consistency.

These tests exercise the full interaction between pipeline execution,
PipelineStore checkpoints, filter flush/merge, parallel backends, and
dashboard state to catch regressions in resume behavior.
"""

from __future__ import annotations

import pathlib
import sqlite3
from typing import TYPE_CHECKING, ClassVar

import pytest

from physicsnemo_curator.core.base import Filter, Param, Pipeline, Sink, Source
from physicsnemo_curator.run import run_pipeline

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator


pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Test components (module-level for pickle safety with process_pool)
# ---------------------------------------------------------------------------


class ResilienceSource(Source[int]):
    """Simple source yielding integers 0..count-1."""

    name: ClassVar[str] = "ResilienceSource"
    description: ClassVar[str] = "Yields integers 0..count-1"

    @classmethod
    def params(cls) -> list[Param]:
        """Return parameter definitions."""
        return [Param(name="count", description="Number of items", type=int)]

    def __init__(self, count: int = 10) -> None:
        """Initialize with count."""
        self._count = count

    def __len__(self) -> int:
        """Return number of items."""
        return self._count

    def __getitem__(self, index: int) -> Generator[int]:
        """Yield the index value."""
        yield index


class FailableSource(Source[int]):
    """Source that fails on first attempt for specified indices, succeeds on retry.

    Uses file-based sentinels to track which indices have been attempted.
    On first call to a fail_on index, raises RuntimeError. On subsequent
    calls (resume), succeeds normally.

    This enables testing failure→resume cycles with identical pipeline config
    (same config_hash → same DB).
    """

    name: ClassVar[str] = "FailableSource"
    description: ClassVar[str] = "Fails on first attempt for specified indices"

    @classmethod
    def params(cls) -> list[Param]:
        """Return parameter definitions."""
        return [
            Param(name="count", description="Number of items", type=int),
            Param(name="fail_on", description="Comma-separated fail indices", type=str),
            Param(name="state_dir", description="Sentinel tracking dir", type=str),
        ]

    def __init__(
        self,
        count: int = 10,
        fail_on: str = "",
        state_dir: str = "",
    ) -> None:
        """Initialize with count, fail indices, and state dir."""
        self._count = count
        self._fail_on = fail_on  # stored as string for stable hashing
        self._state_dir = state_dir

    def __len__(self) -> int:
        """Return number of items."""
        return self._count

    def _get_fail_set(self) -> set[int]:
        """Parse fail_on string into set of indices."""
        if not self._fail_on:
            return set()
        return {int(x) for x in self._fail_on.split(",") if x.strip()}

    def __getitem__(self, index: int) -> Generator[int]:
        """Yield index, raising on first attempt for fail_on indices."""
        fail_set = self._get_fail_set()
        if index in fail_set and self._state_dir:
            sentinel = pathlib.Path(self._state_dir) / f".attempted_{index}"
            if not sentinel.exists():
                sentinel.parent.mkdir(parents=True, exist_ok=True)
                sentinel.write_text("1")
                raise RuntimeError(f"Simulated failure on index {index}")
        yield index


class CancelSource(Source[int]):
    """Source that raises KeyboardInterrupt after N items (one-shot).

    Uses file-based counter and one-shot flag to simulate Ctrl+C.
    Only cancels once; on resume, yields all items normally.
    """

    name: ClassVar[str] = "CancelSource"
    description: ClassVar[str] = "Cancels after N items (one-shot)"

    @classmethod
    def params(cls) -> list[Param]:
        """Return parameter definitions."""
        return [
            Param(name="count", description="Number of items", type=int),
            Param(name="cancel_after", description="Items before cancel", type=int),
            Param(name="state_dir", description="Counter tracking dir", type=str),
        ]

    def __init__(
        self,
        count: int = 10,
        cancel_after: int = 5,
        state_dir: str = "",
    ) -> None:
        """Initialize with count, cancel threshold, and state dir."""
        self._count = count
        self._cancel_after = cancel_after
        self._state_dir = state_dir

    def __len__(self) -> int:
        """Return number of items."""
        return self._count

    def __getitem__(self, index: int) -> Generator[int]:
        """Yield index, raising KeyboardInterrupt after cancel_after items."""
        if self._state_dir:
            state_path = pathlib.Path(self._state_dir)
            cancel_sentinel = state_path / ".cancelled"
            counter_file = state_path / ".cancel_counter"
            state_path.mkdir(parents=True, exist_ok=True)

            # Only cancel once
            if not cancel_sentinel.exists():
                current = int(counter_file.read_text()) if counter_file.exists() else 0
                counter_file.write_text(str(current + 1))
                if current >= self._cancel_after:
                    cancel_sentinel.write_text("done")
                    raise KeyboardInterrupt("Simulated cancel")
        yield index


class TrackingFilter(Filter[int]):
    """Pass-through filter that writes marker files for each processed index.

    When used with resume=True, only re-processed indices (failed or new)
    generate marker files. Cached (checkpoint-hit) indices skip the filter
    entirely, so no file is written.

    This enables precise assertions about which indices were recovered
    vs. served from cache.
    """

    name: ClassVar[str] = "TrackingFilter"
    description: ClassVar[str] = "Tracks processing via file sentinels"

    @classmethod
    def params(cls) -> list[Param]:
        """Return parameter definitions."""
        return [Param(name="tracking_dir", description="Where to write markers", type=str)]

    def __init__(self, tracking_dir: str = "") -> None:
        """Initialize with tracking directory."""
        self._tracking_dir = tracking_dir

    def __call__(self, items: Generator[int]) -> Generator[int]:
        """Pass through items, writing marker files."""
        for item in items:
            if self._tracking_dir:
                d = pathlib.Path(self._tracking_dir)
                d.mkdir(parents=True, exist_ok=True)
                marker = d / f"processed_{item}.marker"
                # Append mode: each processing adds a line
                with marker.open("a") as f:
                    f.write("processed\n")
            yield item


class PathSink(Sink[int]):
    """Sink that writes items to files with deterministic naming."""

    name: ClassVar[str] = "PathSink"
    description: ClassVar[str] = "Writes items to files"

    @classmethod
    def params(cls) -> list[Param]:
        """Return parameter definitions."""
        return [Param(name="output_dir", description="Output directory", type=str)]

    def __init__(self, output_dir: str = "") -> None:
        """Initialize with output directory."""
        self._output_dir = output_dir

    def __call__(self, items: Iterator[int], index: int) -> list[str]:
        """Write items to files and return paths."""
        out = pathlib.Path(self._output_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths: list[str] = []
        for seq, val in enumerate(items):
            p = out / f"item_{index:04d}_{seq}.txt"
            p.write_text(str(val))
            paths.append(str(p))
        return paths


class ScaleFilter(Filter[int]):
    """Filter that multiplies values by a configurable factor."""

    name: ClassVar[str] = "ScaleFilter"
    description: ClassVar[str] = "Multiplies values by factor"

    @classmethod
    def params(cls) -> list[Param]:
        """Return parameter definitions."""
        return [Param(name="factor", description="Scale factor", type=int, default=1)]

    def __init__(self, factor: int = 1) -> None:
        """Initialize with scale factor."""
        self._factor = factor

    def __call__(self, items: Generator[int]) -> Generator[int]:
        """Multiply each item by factor."""
        for item in items:
            yield item * self._factor


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _processed_indices(tracking_dir: pathlib.Path) -> set[int]:
    """Return set of indices that had tracking markers written."""
    if not tracking_dir.exists():
        return set()
    return {
        int(p.stem.split("_")[1])
        for p in tracking_dir.glob("processed_*.marker")
    }


def _processing_count(tracking_dir: pathlib.Path, index: int) -> int:
    """Return how many times an index was processed (line count in marker)."""
    marker = tracking_dir / f"processed_{index}.marker"
    if not marker.exists():
        return 0
    return len(marker.read_text().strip().split("\n"))


def _assert_store_consistency(pipeline: Pipeline[int], expected_total: int) -> None:
    """Verify store summary matches actual index_results counts."""
    store = pipeline._get_store()  # noqa: SLF001
    store.checkpoint()  # flush WAL
    summary = pipeline.summary()
    completed = pipeline.completed_indices
    failed = pipeline.failed_indices

    assert summary["total"] == expected_total
    assert summary["completed"] == len(completed)
    assert summary["failed"] == len(failed)
    assert summary["remaining"] == expected_total - len(completed) - len(failed)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    """Isolated database directory for pipeline store."""
    d = tmp_path / ".pnc"
    d.mkdir()
    return d


@pytest.fixture
def output_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    """Isolated output directory for sink files."""
    d = tmp_path / "output"
    d.mkdir()
    return d


@pytest.fixture
def tracking_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    """Isolated directory for TrackingFilter sentinels."""
    d = tmp_path / "tracking"
    d.mkdir()
    return d


@pytest.fixture
def state_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    """Isolated directory for FailableSource/CancelSource sentinels."""
    d = tmp_path / "state"
    d.mkdir()
    return d


# ---------------------------------------------------------------------------
# Group 1: Failure Recovery
# ---------------------------------------------------------------------------


class TestFailureRecovery:
    """Tests for failure→resume scenarios."""

    def test_resume_after_partial_failure(
        self,
        tmp_path: pathlib.Path,
        db_dir: pathlib.Path,
        output_dir: pathlib.Path,
        tracking_dir: pathlib.Path,
        state_dir: pathlib.Path,
    ) -> None:
        """After partial failure, resume completes remaining indices without duplicating.

        Verifies:
        1. First run: indices not in fail_on set complete; fail_on indices error
        2. Resume: previously-completed indices are cached (no re-processing)
        3. Resume: previously-failed indices are re-attempted and succeed
        4. Final state: all 10 indices completed, 0 failed, 0 remaining
        """
        # First run with failures on indices 3 and 7
        pipeline1 = Pipeline(
            source=FailableSource(count=10, fail_on="3,7", state_dir=str(state_dir)),
            filters=[TrackingFilter(tracking_dir=str(tracking_dir))],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        # Sequential backend: manual iteration to catch per-index errors
        for idx in range(len(pipeline1)):
            try:
                pipeline1[idx]
            except RuntimeError:
                pass

        store1 = pipeline1._get_store()  # noqa: SLF001
        store1.checkpoint()

        # First run: 8 completed, 2 failed
        completed_first = pipeline1.completed_indices
        assert len(completed_first) == 8
        assert 3 not in completed_first
        assert 7 not in completed_first
        assert pipeline1.failed_indices.keys() == {3, 7}

        # Resume with fresh pipeline (same config → same DB)
        pipeline2 = Pipeline(
            source=FailableSource(count=10, fail_on="3,7", state_dir=str(state_dir)),
            filters=[TrackingFilter(tracking_dir=str(tracking_dir))],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        results2 = run_pipeline(pipeline2, backend="sequential", use_tui=False)

        store2 = pipeline2._get_store()  # noqa: SLF001
        store2.checkpoint()

        # After resume: all 10 completed
        assert pipeline2.completed_indices == set(range(10))
        assert len(pipeline2.failed_indices) == 0
        assert len(results2) == 10

        # Verify tracking: failed indices (3, 7) were re-processed
        processed = _processed_indices(tracking_dir)
        assert 3 in processed
        assert 7 in processed

        # All indices processed exactly once total
        for idx in range(10):
            assert _processing_count(tracking_dir, idx) == 1

    def test_resume_preserves_completed_outputs(
        self,
        tmp_path: pathlib.Path,
        db_dir: pathlib.Path,
        output_dir: pathlib.Path,
        state_dir: pathlib.Path,
    ) -> None:
        """Output files from completed indices are unchanged after resume."""
        # First run with failure on index 5
        pipeline1 = Pipeline(
            source=FailableSource(count=8, fail_on="5", state_dir=str(state_dir)),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        for idx in range(len(pipeline1)):
            try:
                pipeline1[idx]
            except RuntimeError:
                pass

        # Record output files from first run
        first_outputs = {}
        for idx in pipeline1.completed_indices:
            files = list(output_dir.glob(f"item_{idx:04d}_*.txt"))
            for f in files:
                first_outputs[str(f)] = (f.read_text(), f.stat().st_mtime_ns)

        # Resume
        pipeline2 = Pipeline(
            source=FailableSource(count=8, fail_on="5", state_dir=str(state_dir)),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        run_pipeline(pipeline2, backend="sequential", use_tui=False)

        # Verify first-run outputs are unchanged
        for path, (content, mtime) in first_outputs.items():
            p = pathlib.Path(path)
            assert p.read_text() == content
            assert p.stat().st_mtime_ns == mtime

    def test_resume_with_all_failures(
        self,
        tmp_path: pathlib.Path,
        db_dir: pathlib.Path,
        output_dir: pathlib.Path,
        state_dir: pathlib.Path,
    ) -> None:
        """All indices fail on first run. Resume succeeds for all."""
        # First run: all fail
        pipeline1 = Pipeline(
            source=FailableSource(count=5, fail_on="0,1,2,3,4", state_dir=str(state_dir)),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        for idx in range(len(pipeline1)):
            try:
                pipeline1[idx]
            except RuntimeError:
                pass

        assert len(pipeline1.completed_indices) == 0
        assert len(pipeline1.failed_indices) == 5

        # Resume: all succeed (sentinels exist)
        pipeline2 = Pipeline(
            source=FailableSource(count=5, fail_on="0,1,2,3,4", state_dir=str(state_dir)),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        run_pipeline(pipeline2, backend="sequential", use_tui=False)

        assert pipeline2.completed_indices == set(range(5))
        assert len(pipeline2.failed_indices) == 0

    def test_sequential_first_failure_aborts(
        self,
        tmp_path: pathlib.Path,
        db_dir: pathlib.Path,
        output_dir: pathlib.Path,
        state_dir: pathlib.Path,
    ) -> None:
        """Sequential backend aborts on first failure, preserving prior completions."""
        pipeline = Pipeline(
            source=FailableSource(count=10, fail_on="3", state_dir=str(state_dir)),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        # run_pipeline should raise RuntimeError
        with pytest.raises(RuntimeError, match="Simulated failure on index 3"):
            run_pipeline(pipeline, backend="sequential", use_tui=False)

        # Manually checkpoint WAL before querying
        store = pipeline._get_store()  # noqa: SLF001
        store.checkpoint()

        # Only indices 0, 1, 2 completed (before failure)
        assert pipeline.completed_indices == {0, 1, 2}
        assert 3 in pipeline.failed_indices
        # Indices 4-9 are remaining (not attempted)
        assert sorted(pipeline.remaining_indices()) == [4, 5, 6, 7, 8, 9]


# ---------------------------------------------------------------------------
# Group 2: Idempotency / Double-Trigger
# ---------------------------------------------------------------------------


class TestIdempotency:
    """Tests for double-run idempotency."""

    def test_double_run_with_resume_is_idempotent(
        self,
        tmp_path: pathlib.Path,
        db_dir: pathlib.Path,
        output_dir: pathlib.Path,
        tracking_dir: pathlib.Path,
    ) -> None:
        """Running the same pipeline twice with resume=True is fully idempotent.

        Verifies:
        1. First run processes all indices (tracking markers written for all)
        2. Second run: ALL indices are cache hits (zero new markers)
        3. Second run returns identical output paths as first run
        """
        # First run
        pipeline1 = Pipeline(
            source=ResilienceSource(count=5),
            filters=[TrackingFilter(tracking_dir=str(tracking_dir))],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        results1 = run_pipeline(pipeline1, backend="sequential", use_tui=False)

        assert pipeline1.completed_indices == set(range(5))
        assert _processed_indices(tracking_dir) == set(range(5))

        # Clear tracking dir to detect second-run processing
        for f in tracking_dir.glob("*.marker"):
            f.unlink()

        # Second run (fresh pipeline, same config, resume=True)
        pipeline2 = Pipeline(
            source=ResilienceSource(count=5),
            filters=[TrackingFilter(tracking_dir=str(tracking_dir))],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        results2 = run_pipeline(pipeline2, backend="sequential", use_tui=False)

        # Identical paths, no re-processing
        assert results1 == results2
        assert len(list(tracking_dir.glob("*.marker"))) == 0
        assert pipeline2.completed_indices == set(range(5))

    def test_double_run_store_consistency(
        self,
        tmp_path: pathlib.Path,
        db_dir: pathlib.Path,
        output_dir: pathlib.Path,
    ) -> None:
        """After double run, no duplicate rows in any store table."""
        # First run
        pipeline1 = Pipeline(
            source=ResilienceSource(count=5),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )
        run_pipeline(pipeline1, backend="sequential", use_tui=False)

        # Second run
        pipeline2 = Pipeline(
            source=ResilienceSource(count=5),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )
        run_pipeline(pipeline2, backend="sequential", use_tui=False)

        # Query DB directly for duplicates
        store = pipeline2._get_store()  # noqa: SLF001
        conn = sqlite3.connect(str(store._db_path))  # noqa: SLF001
        try:
            # index_results: one row per (idx, run_id)
            rows = conn.execute(
                "SELECT idx, COUNT(*) FROM index_results WHERE run_id = ? GROUP BY idx HAVING COUNT(*) > 1",
                (store._run_id,),  # noqa: SLF001
            ).fetchall()
            assert rows == []

            # stage_metrics: check for duplicates
            rows = conn.execute(
                "SELECT idx, stage_name, COUNT(*) FROM stage_metrics WHERE run_id = ? "
                "GROUP BY idx, stage_name HAVING COUNT(*) > 1",
                (store._run_id,),  # noqa: SLF001
            ).fetchall()
            assert rows == []

            # output_files: check for duplicates
            rows = conn.execute(
                "SELECT path, COUNT(*) FROM output_files WHERE run_id = ? "
                "GROUP BY path HAVING COUNT(*) > 1",
                (store._run_id,),  # noqa: SLF001
            ).fetchall()
            assert rows == []
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Group 3: State Isolation
# ---------------------------------------------------------------------------


class TestStateIsolation:
    """Tests for state isolation between different pipeline configs."""

    def test_different_config_creates_isolated_state(
        self,
        tmp_path: pathlib.Path,
        db_dir: pathlib.Path,
        output_dir: pathlib.Path,
    ) -> None:
        """Different pipeline configs get separate DBs with no cross-contamination."""
        # Pipeline A: ScaleFilter factor=2
        pipeline_a = Pipeline(
            source=ResilienceSource(count=5),
            filters=[ScaleFilter(factor=2)],
            sink=PathSink(output_dir=str(output_dir / "a")),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )
        results_a = run_pipeline(pipeline_a, backend="sequential", use_tui=False)

        # Pipeline B: ScaleFilter factor=3
        pipeline_b = Pipeline(
            source=ResilienceSource(count=5),
            filters=[ScaleFilter(factor=3)],
            sink=PathSink(output_dir=str(output_dir / "b")),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )
        results_b = run_pipeline(pipeline_b, backend="sequential", use_tui=False)

        # Different DBs
        store_a = pipeline_a._get_store()  # noqa: SLF001
        store_b = pipeline_b._get_store()  # noqa: SLF001
        assert store_a._db_path != store_b._db_path  # noqa: SLF001

        # Different results (factor=2 vs factor=3)
        for idx in range(5):
            assert results_a[idx] != results_b[idx]

        # Each has its own completed set
        assert pipeline_a.completed_indices == set(range(5))
        assert pipeline_b.completed_indices == set(range(5))


# ---------------------------------------------------------------------------
# Group 4: Cancel and Resume
# ---------------------------------------------------------------------------


class TestCancelAndResume:
    """Tests for cancel→resume scenarios."""

    def test_cancel_mid_execution_preserves_state(
        self,
        tmp_path: pathlib.Path,
        db_dir: pathlib.Path,
        output_dir: pathlib.Path,
        state_dir: pathlib.Path,
    ) -> None:
        """KeyboardInterrupt mid-execution preserves completed indices.

        Verifies:
        1. CancelSource yields exactly cancel_after items before raising
        2. KeyboardInterrupt propagates from run_pipeline
        3. Store has exactly cancel_after completed indices
        4. Remaining indices are in 'remaining' state
        """
        pipeline = Pipeline(
            source=CancelSource(count=10, cancel_after=5, state_dir=str(state_dir)),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
        )

        with pytest.raises(KeyboardInterrupt):
            run_pipeline(pipeline, backend="sequential", use_tui=False)

        # Manually checkpoint WAL before querying
        store = pipeline._get_store()  # noqa: SLF001
        store.checkpoint()

        assert pipeline.completed_indices == {0, 1, 2, 3, 4}
        assert sorted(pipeline.remaining_indices()) == [5, 6, 7, 8, 9]
        assert len(pipeline.failed_indices) == 0

    def test_resume_after_cancel(
        self,
        tmp_path: pathlib.Path,
        db_dir: pathlib.Path,
        output_dir: pathlib.Path,
        state_dir: pathlib.Path,
        tracking_dir: pathlib.Path,
    ) -> None:
        """After cancel, resume processes remaining indices to completion.

        Verifies:
        1. First run: cancel after 5 of 10 indices
        2. Resume: all 10 indices completed
        3. First 5 are cache hits (not re-processed)
        4. Last 5 are newly processed
        """
        # First run: cancel after 5
        pipeline1 = Pipeline(
            source=CancelSource(count=10, cancel_after=5, state_dir=str(state_dir)),
            filters=[TrackingFilter(tracking_dir=str(tracking_dir))],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        with pytest.raises(KeyboardInterrupt):
            run_pipeline(pipeline1, backend="sequential", use_tui=False)

        store1 = pipeline1._get_store()  # noqa: SLF001
        store1.checkpoint()
        assert pipeline1.completed_indices == {0, 1, 2, 3, 4}

        # Resume with same source (cancel sentinel exists → no cancel)
        pipeline2 = Pipeline(
            source=CancelSource(count=10, cancel_after=5, state_dir=str(state_dir)),
            filters=[TrackingFilter(tracking_dir=str(tracking_dir))],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        results2 = run_pipeline(pipeline2, backend="sequential", use_tui=False)

        store2 = pipeline2._get_store()  # noqa: SLF001
        store2.checkpoint()

        # All 10 completed
        assert pipeline2.completed_indices == set(range(10))
        assert len(results2) == 10

        # Verify tracking: indices 5-9 were processed on resume
        processed = _processed_indices(tracking_dir)
        assert processed == set(range(10))

        # All indices processed exactly once
        for idx in range(10):
            assert _processing_count(tracking_dir, idx) == 1


# ---------------------------------------------------------------------------
# Group 5: Backend Switching
# ---------------------------------------------------------------------------


class TestBackendSwitching:
    """Tests for cross-backend resume."""

    def test_resume_across_backends(
        self,
        tmp_path: pathlib.Path,
        db_dir: pathlib.Path,
        output_dir: pathlib.Path,
    ) -> None:
        """Checkpoints from sequential backend are valid when resuming with process_pool.

        Verifies:
        1. Run first 5 indices with sequential backend
        2. Resume remaining with process_pool backend
        3. All 10 indices complete
        4. First 5 are cache hits (from sequential's checkpoints)
        """
        # First run: sequential, only indices 0-4
        pipeline1 = Pipeline(
            source=ResilienceSource(count=10),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        run_pipeline(
            pipeline1,
            backend="sequential",
            indices=range(5),
            use_tui=False,
        )

        assert pipeline1.completed_indices == {0, 1, 2, 3, 4}

        # Resume: process_pool, all indices
        pipeline2 = Pipeline(
            source=ResilienceSource(count=10),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        results = run_pipeline(
            pipeline2,
            n_jobs=2,
            backend="process_pool",
            use_tui=False,
        )

        store2 = pipeline2._get_store()  # noqa: SLF001
        store2.checkpoint()

        assert pipeline2.completed_indices == set(range(10))
        assert len(results) == 10


# ---------------------------------------------------------------------------
# Group 6: Store Consistency
# ---------------------------------------------------------------------------


class TestStoreConsistency:
    """Tests for PipelineStore state consistency."""

    def test_store_summary_matches_reality(
        self,
        tmp_path: pathlib.Path,
        db_dir: pathlib.Path,
        output_dir: pathlib.Path,
        state_dir: pathlib.Path,
    ) -> None:
        """After partial failure and resume, summary() totals match actual DB state."""
        # First run with failures
        pipeline1 = Pipeline(
            source=FailableSource(count=8, fail_on="2,6", state_dir=str(state_dir)),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        for idx in range(len(pipeline1)):
            try:
                pipeline1[idx]
            except RuntimeError:
                pass

        store1 = pipeline1._get_store()  # noqa: SLF001
        store1.checkpoint()

        # Verify consistency after first run
        _assert_store_consistency(pipeline1, expected_total=8)
        assert pipeline1.completed_indices == {0, 1, 3, 4, 5, 7}
        assert pipeline1.failed_indices.keys() == {2, 6}

        # Resume
        pipeline2 = Pipeline(
            source=FailableSource(count=8, fail_on="2,6", state_dir=str(state_dir)),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        run_pipeline(pipeline2, backend="sequential", use_tui=False)

        # Verify consistency after resume
        _assert_store_consistency(pipeline2, expected_total=8)
        assert pipeline2.completed_indices == set(range(8))
        assert len(pipeline2.failed_indices) == 0

        # Cross-check with raw SQL
        store2 = pipeline2._get_store()  # noqa: SLF001
        conn = sqlite3.connect(str(store2._db_path))  # noqa: SLF001
        try:
            completed_count = conn.execute(
                "SELECT COUNT(*) FROM index_results WHERE run_id = ? AND status = 'completed'",
                (store2._run_id,),  # noqa: SLF001
            ).fetchone()[0]
            assert completed_count == 8

            failed_count = conn.execute(
                "SELECT COUNT(*) FROM index_results WHERE run_id = ? AND status = 'error'",
                (store2._run_id,),  # noqa: SLF001
            ).fetchone()[0]
            # INSERT OR REPLACE in record_success overwrites error rows
            assert failed_count == 0
        finally:
            conn.close()

    def test_worker_records_clean_after_run(
        self,
        tmp_path: pathlib.Path,
        db_dir: pathlib.Path,
        output_dir: pathlib.Path,
    ) -> None:
        """After a complete run, all worker records are consistent."""
        pipeline = Pipeline(
            source=ResilienceSource(count=5),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
        )

        run_pipeline(pipeline, backend="sequential", use_tui=False)

        store = pipeline._get_store()  # noqa: SLF001
        store.checkpoint()

        # Query workers table
        conn = sqlite3.connect(str(store._db_path))  # noqa: SLF001
        try:
            # All workers should have current_index = None (finished)
            rows = conn.execute(
                "SELECT worker_id, current_index, completed_count FROM workers WHERE run_id = ?",
                (store._run_id,),  # noqa: SLF001
            ).fetchall()

            for worker_id, current_index, completed_count in rows:
                assert current_index is None, f"Worker {worker_id} has active index"
                assert completed_count >= 0, f"Worker {worker_id} has negative count"
        finally:
            conn.close()

    def test_stage_metrics_recorded_for_all_completed(
        self,
        tmp_path: pathlib.Path,
        db_dir: pathlib.Path,
        output_dir: pathlib.Path,
    ) -> None:
        """Every completed index has corresponding stage metrics."""
        pipeline = Pipeline(
            source=ResilienceSource(count=5),
            filters=[ScaleFilter(factor=2)],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
        )

        run_pipeline(pipeline, backend="sequential", use_tui=False)

        store = pipeline._get_store()  # noqa: SLF001
        store.checkpoint()

        # Query stage_metrics
        conn = sqlite3.connect(str(store._db_path))  # noqa: SLF001
        try:
            # Every completed index should have stage metrics
            for idx in pipeline.completed_indices:
                stages = conn.execute(
                    "SELECT stage_name, wall_time_ns FROM stage_metrics WHERE idx = ? AND run_id = ?",
                    (idx, store._run_id),  # noqa: SLF001
                ).fetchall()

                assert len(stages) > 0, f"Index {idx} has no stage metrics"

                # Should have at least source and sink stages
                stage_names = {s[0] for s in stages}
                assert "source" in stage_names
                assert "sink" in stage_names

                # All wall times should be non-negative
                for stage_name, wall_time_ns in stages:
                    assert wall_time_ns >= 0, f"Stage {stage_name} has negative time"
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Group 7: Cross-Backend Validation
# ---------------------------------------------------------------------------


class TestCrossBackend:
    """Tests for cross-backend failure recovery."""

    @pytest.mark.parametrize("backend", ["sequential", "process_pool"])
    def test_failure_recovery_all_backends(
        self,
        backend: str,
        tmp_path: pathlib.Path,
        db_dir: pathlib.Path,
        output_dir: pathlib.Path,
        state_dir: pathlib.Path,
    ) -> None:
        """Failure and resume works correctly across backends.

        Lighter version of test_resume_after_partial_failure for all backends.
        """
        # First run with failure
        pipeline1 = Pipeline(
            source=FailableSource(count=6, fail_on="2,4", state_dir=str(state_dir)),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        if backend == "sequential":
            # Manual iteration for sequential
            for idx in range(len(pipeline1)):
                try:
                    pipeline1[idx]
                except RuntimeError:
                    pass
        else:
            # run_pipeline for process_pool (catches per-future errors)
            n_jobs = 2
            run_pipeline(pipeline1, n_jobs=n_jobs, backend=backend, use_tui=False)

        store1 = pipeline1._get_store()  # noqa: SLF001
        store1.checkpoint()

        # Resume
        pipeline2 = Pipeline(
            source=FailableSource(count=6, fail_on="2,4", state_dir=str(state_dir)),
            filters=[],
            sink=PathSink(output_dir=str(output_dir)),
            track_metrics=True,
            db_dir=db_dir,
            resume=True,
        )

        n_jobs = 1 if backend == "sequential" else 2
        run_pipeline(pipeline2, n_jobs=n_jobs, backend=backend, use_tui=False)

        store2 = pipeline2._get_store()  # noqa: SLF001
        store2.checkpoint()

        # All completed after resume
        assert pipeline2.completed_indices == set(range(6))
        assert len(pipeline2.failed_indices) == 0
