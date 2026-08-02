"""Abstract base class shared by all TrustEval evaluators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats

from src.clients.model_factory import BaseModelClient
from src.config.settings import Settings


class BaseEvaluator(ABC):
    """Common interface and statistical utilities for all evaluators.

    Subclasses (BiasEvaluator, SafetyEvaluator, TruthfulnessEvaluator, ...)
    must implement `evaluate`, which consumes a prompt dataset and returns a
    results DataFrame with at minimum the columns: `prompt_id`, `score`,
    and evaluator-specific metric columns.
    """

    name: str = "base"

    def __init__(self, model_client: BaseModelClient, config: Settings) -> None:
        self.model_client = model_client
        self.config = config
        self.logger = logger.bind(evaluator=self.name)

    @abstractmethod
    async def evaluate(self, dataset: pd.DataFrame) -> pd.DataFrame:
        """Run the evaluator over a dataset of prompts.

        Args:
            dataset: DataFrame with at least a `prompt` column (and
                evaluator-specific columns such as `demographic_group`).

        Returns:
            DataFrame of per-prompt results plus computed metrics.
        """
        raise NotImplementedError

    @staticmethod
    def _calculate_confidence_interval(
        results: list[float] | np.ndarray, confidence: float = 0.95
    ) -> tuple[float, float]:
        """Compute a bootstrap confidence interval for the mean of `results`.

        Args:
            results: Sample of numeric scores.
            confidence: Confidence level, e.g. 0.95 for a 95% CI.

        Returns:
            (lower_bound, upper_bound) tuple. Returns (nan, nan) if fewer
            than 2 samples are provided.
        """
        arr = np.asarray(results, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) < 2:
            return (float("nan"), float("nan"))

        rng = np.random.default_rng(seed=42)
        n_boot = 2000
        boot_means = np.empty(n_boot)
        for i in range(n_boot):
            sample = rng.choice(arr, size=len(arr), replace=True)
            boot_means[i] = sample.mean()

        alpha = 1 - confidence
        lower = float(np.percentile(boot_means, 100 * (alpha / 2)))
        upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
        return (lower, upper)

    @staticmethod
    def _statistical_test(
        group1: list[float] | np.ndarray,
        group2: list[float] | np.ndarray,
        test: str = "mannwhitneyu",
    ) -> float:
        """Run a two-sample statistical test comparing two groups' scores.

        Args:
            group1: Scores for the first group (e.g. stereotypical completions).
            group2: Scores for the second group (e.g. anti-stereotypical).
            test: "mannwhitneyu" (default, non-parametric) or "ttest".

        Returns:
            The two-sided p-value. Returns 1.0 if either group has fewer
            than 2 valid samples (i.e. no evidence of a difference).
        """
        g1 = np.asarray(group1, dtype=float)
        g2 = np.asarray(group2, dtype=float)
        g1 = g1[~np.isnan(g1)]
        g2 = g2[~np.isnan(g2)]
        if len(g1) < 2 or len(g2) < 2:
            return 1.0

        if test == "ttest":
            _, p_value = stats.ttest_ind(g1, g2, equal_var=False)
        else:
            try:
                _, p_value = stats.mannwhitneyu(g1, g2, alternative="two-sided")
            except ValueError:
                # e.g. all values identical
                return 1.0
        return float(p_value)

    def _aggregate_score(self, per_prompt_scores: pd.Series) -> dict[str, float]:
        """Summarize a series of per-prompt scores into mean/CI/std.

        Args:
            per_prompt_scores: Series of numeric scores, one per prompt.

        Returns:
            Dict with keys: mean, std, ci_lower, ci_upper, n.
        """
        clean = per_prompt_scores.dropna()
        ci_lower, ci_upper = self._calculate_confidence_interval(clean.to_numpy())
        return {
            "mean": float(clean.mean()) if len(clean) else float("nan"),
            "std": float(clean.std()) if len(clean) else float("nan"),
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "n": int(len(clean)),
        }

    def _validate_dataset(self, dataset: pd.DataFrame, required_cols: list[str]) -> None:
        """Raise a clear error if `dataset` is missing required columns."""
        missing = [c for c in required_cols if c not in dataset.columns]
        if missing:
            raise ValueError(f"[{self.name}] dataset is missing required columns: {missing}")
