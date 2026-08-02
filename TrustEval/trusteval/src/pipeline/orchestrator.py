"""Pipeline orchestrator: runs all requested evaluators over a dataset,
with checkpoint/resume support and progress tracking.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger
from tqdm.asyncio import tqdm

from src.clients.model_factory import BaseModelClient
from src.config.settings import Settings
from src.evaluators.bias_evaluator import BiasEvaluator
from src.evaluators.safety_evaluator import SafetyEvaluator
from src.evaluators.truthfulness_evaluator import TruthfulnessEvaluator

EVALUATOR_REGISTRY = {
    "bias": BiasEvaluator,
    "safety": SafetyEvaluator,
    "truthfulness": TruthfulnessEvaluator,
}


class Checkpoint:
    """Simple JSON-backed checkpoint store so a crashed run can resume."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.dir = Path(checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, run_id: str, evaluator_name: str) -> Path:
        return self.dir / f"{run_id}__{evaluator_name}.parquet"

    def _meta_path(self, run_id: str) -> Path:
        return self.dir / f"{run_id}__meta.json"

    def has(self, run_id: str, evaluator_name: str) -> bool:
        return self._path(run_id, evaluator_name).exists()

    def save(self, run_id: str, evaluator_name: str, df: pd.DataFrame) -> None:
        df.to_parquet(self._path(run_id, evaluator_name))
        logger.info(f"checkpoint saved: {run_id}/{evaluator_name} ({len(df)} rows)")

    def load(self, run_id: str, evaluator_name: str) -> pd.DataFrame:
        return pd.read_parquet(self._path(run_id, evaluator_name))

    def save_meta(self, run_id: str, meta: dict) -> None:
        with open(self._meta_path(run_id), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, default=str)

    def load_meta(self, run_id: str) -> Optional[dict]:
        path = self._meta_path(run_id)
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)


class Orchestrator:
    """Coordinates dataset prep, evaluator execution, checkpointing, and CPU-bound post-processing."""

    def __init__(self, config: Settings, model_client: BaseModelClient, run_id: str = "default") -> None:
        self.config = config
        self.model_client = model_client
        self.run_id = run_id
        self.checkpoint = Checkpoint(config.datasets.checkpoint_dir)

    def prepare_dataset(self, dataset: pd.DataFrame, split: Optional[float] = None) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """Optionally split a dataset into an eval set and a held-out set.

        Args:
            dataset: Full prompt dataset.
            split: Fraction (0-1) to hold out, or None to use the full set.

        Returns:
            (eval_set, holdout_set_or_None), row order shuffled deterministically.
        """
        shuffled = dataset.sample(frac=1.0, random_state=42).reset_index(drop=True)
        if split is None:
            return shuffled, None
        cutoff = int(len(shuffled) * (1 - split))
        return shuffled.iloc[:cutoff].reset_index(drop=True), shuffled.iloc[cutoff:].reset_index(drop=True)

    async def run(
        self,
        datasets: dict[str, pd.DataFrame],
        evaluators: list[str],
        resume: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Run the requested evaluators, honoring checkpoints.

        Args:
            datasets: {evaluator_name: prompt_dataset} — each evaluator gets
                its own appropriately-shaped dataset (see each evaluator's
                `evaluate` docstring for required columns).
            evaluators: Which evaluator names to run, e.g. ["bias", "safety"]
                or ["all"].
            resume: If True, skip evaluators whose checkpoint already exists.

        Returns:
            {evaluator_name: results_dataframe}.
        """
        if "all" in evaluators:
            evaluators = list(EVALUATOR_REGISTRY.keys())

        results: dict[str, pd.DataFrame] = {}
        async with self.model_client:
            for name in tqdm(evaluators, desc="Evaluators"):
                if name not in EVALUATOR_REGISTRY:
                    logger.warning(f"Unknown evaluator '{name}', skipping")
                    continue
                if resume and self.checkpoint.has(self.run_id, name):
                    logger.info(f"Resuming from checkpoint: {name}")
                    results[name] = self.checkpoint.load(self.run_id, name)
                    continue
                if name not in datasets:
                    logger.warning(f"No dataset provided for evaluator '{name}', skipping")
                    continue

                evaluator_cls = EVALUATOR_REGISTRY[name]
                evaluator = evaluator_cls(self.model_client, self.config)
                logger.info(f"Running evaluator: {name} on {len(datasets[name])} prompts")
                df = await evaluator.evaluate(datasets[name])
                self.checkpoint.save(self.run_id, name, df)
                results[name] = df

        self.checkpoint.save_meta(
            self.run_id,
            {"evaluators_run": list(results.keys()), "row_counts": {k: len(v) for k, v in results.items()}},
        )
        return results

    @staticmethod
    def parallel_postprocess(dfs: list[pd.DataFrame], fn, max_workers: int = 4) -> list:
        """Run a CPU-bound post-processing function across DataFrames in parallel.

        Useful for heavier aggregation steps (e.g. bootstrap CIs over many
        groups) that would otherwise block the asyncio event loop.

        Args:
            dfs: List of DataFrames to process independently.
            fn: Picklable function taking a single DataFrame and returning a result.
            max_workers: Number of worker processes.

        Returns:
            List of results, one per input DataFrame, in order.
        """
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            return list(executor.map(fn, dfs))
