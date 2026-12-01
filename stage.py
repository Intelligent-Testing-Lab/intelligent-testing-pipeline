import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable

from omegaconf import DictConfig, OmegaConf


class PipelineStageError(Exception):
    """Raised when a stage fails to run or fails its completion verification."""

    def __init__(self, message, name, time):
        self.message = f"Stage {name} failed after {time:.2f}. Traceback:\n{message}"
        super().__init__(self.message)


class Stage(ABC):
    """Base class for a pipeline stage.

    Subclasses must implement :meth:`_run`. Optionally override
    :meth:`verify_completion` to assert that the stage produced its expected
    artifacts; it is invoked by :meth:`run` after a successful ``_run``.
    """

    config_name: str = "pipeline"

    def __init__(self, config: DictConfig, stage: str = "") -> None:
        self.config = config
        self.stage = stage
        self.name = type(self).__name__
        self.logger = logging.getLogger(self.name)

    # -- batch protocol -------------------------------------------------------
    # A work unit holds either ONE item (``run.output_dir``) or a SHARD of items
    # (``batch.manifest`` / ``batch.dirs`` / ``batch.glob``). Stages that serve a
    # resident model (e.g. inference) loop over the shard themselves; light
    # per-item stages use :meth:`_run_per_item` / :meth:`_verify_per_item`, which
    # re-point ``run.output_dir`` per item -- every ``run.*`` path is an
    # interpolation of it, so all inputs/outputs follow automatically.

    def _batch(self) -> list[str]:
        """Resolve the batch of output dirs for this unit (manifest / dirs / glob).

        Prefers ``batch.manifest`` (the runner's per-shard file), then
        ``batch.dirs`` (a list or comma-separated string), then ``batch.glob``.
        Falls back to the single ``run.output_dir`` when none is set
        (single-stage mode / a one-item unit).
        """
        cfg = self.config
        batch = cfg.get("batch")
        if batch is not None:
            manifest = batch.get("manifest")
            if manifest is not None:
                dirs = [
                    ln.strip()
                    for ln in Path(str(manifest)).read_text().splitlines()
                    if ln.strip()
                ]
                if dirs:
                    return dirs
            dirs_val = batch.get("dirs")
            if dirs_val is not None:
                if isinstance(dirs_val, str):
                    parts = [d.strip() for d in str(dirs_val).split(",") if d.strip()]
                else:
                    parts = [str(x) for x in dirs_val]
                if parts:
                    return parts
            glob_pat = batch.get("glob")
            if glob_pat is not None:
                import glob as globlib

                found = sorted(globlib.glob(str(glob_pat)))
                if found:
                    return found
        return [str(cfg.run.output_dir)]

    def _run_per_item(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` once per batch item with ``run.output_dir`` re-pointed at it."""
        for item in self._batch():
            OmegaConf.update(self.config, "run.output_dir", str(item))
            fn()

    def _verify_per_item(self, predicate: Callable[[], bool]) -> bool:
        """Return ``True`` iff ``predicate`` holds for every batch item."""
        for item in self._batch():
            OmegaConf.update(self.config, "run.output_dir", str(item))
            if not predicate():
                return False
        return True

    def run(self) -> None:
        start_time = time.perf_counter()
        self.logger.info("Starting stage: %s", self.name)

        if self.config.debug:
            self.logger.info(
                "Loaded Config (with overrides) for %s:\n%s",
                self.name,
                OmegaConf.to_yaml(self.config.stage),
            )

        try:
            self._run()
        except Exception as e:  # noqa: BLE001 - re-raised as a stage error
            failure_time = time.perf_counter() - start_time
            self.logger.exception("Stage failed: %s after %.2fs", self.name, failure_time)
            raise PipelineStageError(str(e), self.name, failure_time) from e
        else:
            if not self.verify_completion():
                failure_time = time.perf_counter() - start_time
                self.logger.error(
                    "Completion verification failed for stage %s after %.2fs",
                    self.name,
                    failure_time,
                )
                raise PipelineStageError(
                    "Completion verification failed", self.name, failure_time
                )
            completion_time = time.perf_counter() - start_time
            self.logger.info("Stage completed: %s in %.2fs", self.name, completion_time)

    @abstractmethod
    def _run(self) -> None:
        """Implement stage-specific work. Required."""

    def verify_completion(self) -> bool:
        """Optional. Return ``False`` if the stage did not complete correctly."""
        return True
