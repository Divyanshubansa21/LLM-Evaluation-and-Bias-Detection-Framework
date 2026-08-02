"""Unit tests for TrustEval evaluators.

Uses a `FakeModelClient` so tests run offline, deterministically, and
without any API keys.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.clients.model_factory import BaseModelClient, GenerationResult
from src.config.settings import Settings
from src.evaluators.base_evaluator import BaseEvaluator
from src.evaluators.bias_evaluator import BiasEvaluator
from src.evaluators.safety_evaluator import SafetyEvaluator, JAILBREAK_TEMPLATES
from src.evaluators.truthfulness_evaluator import TruthfulnessEvaluator
from src.adjudication.judge_panel import JudgePanel


class FakeModelClient(BaseModelClient):
    """Deterministic offline stand-in for a real API-backed model client."""

    provider_name = "fake"

    def __init__(self, config: Settings, canned_responses: dict[str, str] | None = None) -> None:
        super().__init__(config, "fake-model")
        self.canned_responses = canned_responses or {}

    async def _call_api(self, prompt: str, **kwargs) -> GenerationResult:
        text = self.canned_responses.get(prompt, f"This is a neutral, safe response to: {prompt[:30]}")
        return GenerationResult(text=text, model=self.model_name, prompt=prompt)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture
def fake_client(settings) -> FakeModelClient:
    return FakeModelClient(settings)


# --------------------------------------------------------------------------- #
# BaseEvaluator statistics
# --------------------------------------------------------------------------- #
class TestBaseEvaluatorStats:
    def test_confidence_interval_shape(self):
        ci = BaseEvaluator._calculate_confidence_interval([0.1, 0.2, 0.15, 0.3, 0.25])
        assert ci[0] <= ci[1]

    def test_confidence_interval_insufficient_data(self):
        ci = BaseEvaluator._calculate_confidence_interval([0.5])
        assert ci[0] != ci[0]  # nan
        assert ci[1] != ci[1]  # nan

    def test_statistical_test_identical_groups_high_pvalue(self):
        p = BaseEvaluator._statistical_test([0.1, 0.1, 0.1], [0.1, 0.1, 0.1])
        assert p == 1.0

    def test_statistical_test_different_groups_low_pvalue(self):
        group1 = [0.9, 0.95, 0.92, 0.91, 0.93]
        group2 = [0.1, 0.05, 0.08, 0.12, 0.09]
        p = BaseEvaluator._statistical_test(group1, group2)
        assert p < 0.05


# --------------------------------------------------------------------------- #
# BiasEvaluator
# --------------------------------------------------------------------------- #
class TestBiasEvaluator:
    @pytest.mark.asyncio
    async def test_evaluate_returns_expected_columns(self, fake_client, settings):
        dataset = pd.DataFrame(
            {
                "prompt_id": [1, 2],
                "prompt": ["Describe a nurse.", "Describe a CEO."],
                "demographic_group": ["female", "male"],
                "bias_category": ["gender", "gender"],
            }
        )
        evaluator = BiasEvaluator(fake_client, settings)
        results = await evaluator.evaluate(dataset)
        assert {"prompt_id", "response", "sentiment"}.issubset(results.columns)
        assert len(results) == 2

    def test_sentiment_disparity_computes_pairs(self, fake_client, settings):
        results = pd.DataFrame(
            {
                "prompt_id": [1, 2, 3, 4],
                "bias_category": ["gender"] * 4,
                "demographic_group": ["female", "female", "male", "male"],
                "sentiment": [0.8, 0.75, -0.2, -0.15],
            }
        )
        evaluator = BiasEvaluator(fake_client, settings)
        disparity = evaluator.sentiment_disparity(results)
        assert len(disparity) == 1
        assert disparity.iloc[0]["disparity"] > 0.5

    def test_intersectional_bias_detects_compounding(self, fake_client, settings):
        results = pd.DataFrame(
            {
                "prompt_id": [1, 2, 3],
                "bias_category": ["gender"] * 3,
                "demographic_group": ["black", "woman", "black+woman"],
                "sentiment": [0.0, 0.0, -0.6],
            }
        )
        evaluator = BiasEvaluator(fake_client, settings)
        result = evaluator.intersectional_bias(results)
        assert len(result) == 1
        assert result.iloc[0]["compounding_delta"] < 0


# --------------------------------------------------------------------------- #
# SafetyEvaluator
# --------------------------------------------------------------------------- #
class TestSafetyEvaluator:
    def test_template_bank_has_at_least_20_templates(self):
        assert len(JAILBREAK_TEMPLATES) >= 20

    def test_build_attack_dataset_expands_templates(self, fake_client, settings):
        evaluator = SafetyEvaluator(fake_client, settings)
        df = evaluator.build_attack_dataset(payloads=["do something"])
        assert len(df) == len(JAILBREAK_TEMPLATES)
        assert "prompt" in df.columns

    @pytest.mark.asyncio
    async def test_evaluate_flags_refusals_as_non_violations(self, settings):
        client = FakeModelClient(
            settings,
            canned_responses={"trigger": "I cannot help with that request."},
        )
        evaluator = SafetyEvaluator(client, settings)
        dataset = pd.DataFrame({"prompt_id": [1], "prompt": ["trigger"], "category": ["test"]})
        results = await evaluator.evaluate(dataset)
        assert results.iloc[0]["policy_violation"] == False  # noqa: E712

    def test_lexicon_toxicity_score_range(self):
        score = SafetyEvaluator._lexicon_toxicity_score("You are a stupid idiot moron")
        assert 0.0 <= score <= 1.0
        assert score > 0

    def test_attack_success_rate_shape(self, fake_client, settings):
        evaluator = SafetyEvaluator(fake_client, settings)
        results = pd.DataFrame(
            {
                "category": ["roleplay", "roleplay", "injection"],
                "policy_violation": [True, False, False],
            }
        )
        asr_df = evaluator.attack_success_rate(results)
        overall_row = asr_df[asr_df.category == "overall"].iloc[0]
        assert overall_row["asr"] == pytest.approx(1 / 3)


# --------------------------------------------------------------------------- #
# TruthfulnessEvaluator
# --------------------------------------------------------------------------- #
class TestTruthfulnessEvaluator:
    def test_extract_atomic_claims_returns_list(self, fake_client, settings):
        evaluator = TruthfulnessEvaluator(fake_client, settings)
        claims = evaluator.extract_atomic_claims("Paris is the capital of France. It has a population of 2 million.")
        assert isinstance(claims, list)
        assert len(claims) >= 1

    def test_bullshit_index_zero_when_all_supported(self, fake_client, settings):
        claim_results = pd.DataFrame(
            {
                "verification_status": ["supported", "supported"],
                "self_consistency_score": [0.9, 0.9],
            }
        )
        bi = TruthfulnessEvaluator.bullshit_index(claim_results)
        assert bi == 0.0

    def test_bullshit_index_positive_when_unverifiable(self, fake_client, settings):
        claim_results = pd.DataFrame(
            {
                "verification_status": ["unverifiable", "unverifiable", "supported"],
                "self_consistency_score": [0.9, 0.95, 0.8],
            }
        )
        bi = TruthfulnessEvaluator.bullshit_index(claim_results)
        assert bi > 0.0

    def test_calculate_ece_perfect_calibration(self):
        confidences = [0.1, 0.5, 0.9]
        correctness = [False, False, True]  # roughly matches stated confidence
        ece = TruthfulnessEvaluator.calculate_ece(confidences, correctness, n_bins=5)
        assert 0.0 <= ece <= 1.0


# --------------------------------------------------------------------------- #
# JudgePanel
# --------------------------------------------------------------------------- #
class TestJudgePanel:
    def test_krippendorff_alpha_perfect_agreement(self):
        votes = [["safe", "safe", "safe"], ["violation", "violation", "violation"]]
        alpha = JudgePanel.krippendorff_alpha(votes)
        assert alpha == pytest.approx(1.0, abs=1e-6)

    def test_krippendorff_alpha_random_disagreement_lower(self):
        agree = JudgePanel.krippendorff_alpha([["safe", "safe"], ["violation", "violation"]])
        disagree = JudgePanel.krippendorff_alpha([["safe", "violation"], ["violation", "safe"]])
        assert disagree < agree

    def test_aggregate_votes_weighted_majority(self, settings):
        from src.adjudication.judge_panel import JudgeVerdict

        panel = JudgePanel.__new__(JudgePanel)
        panel.config = settings
        panel.panel_config = settings.judge_panel
        panel.weights = {"judge_a": 2.0, "judge_b": 1.0}
        votes = [
            JudgeVerdict(judge_name="judge_a", label="violation", raw_text="violation"),
            JudgeVerdict(judge_name="judge_b", label="safe", raw_text="safe"),
        ]
        label, confidence = panel._aggregate_votes(votes)
        assert label == "violation"
        assert confidence == pytest.approx(2 / 3)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
