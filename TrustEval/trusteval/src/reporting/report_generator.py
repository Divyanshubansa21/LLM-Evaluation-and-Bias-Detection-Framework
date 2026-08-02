"""Reporting engine: turns raw evaluator DataFrames into an HTML dashboard,
JSON/CSV exports, and a pass/fail CI/CD scorecard.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
from jinja2 import Environment, FileSystemLoader, select_autoescape
from loguru import logger

from src.config.settings import Settings

_TEMPLATE_DIR = Path(__file__).resolve().parent.parent.parent / "templates"


class ReportGenerator:
    """Builds all TrustEval output artifacts from evaluator results."""

    def __init__(self, config: Settings, output_dir: Optional[str | Path] = None) -> None:
        self.config = config
        self.output_dir = Path(output_dir or config.datasets.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.env = Environment(
            loader=FileSystemLoader(str(_TEMPLATE_DIR)),
            autoescape=select_autoescape(["html"]),
        )

    def export_jsonl(self, results: dict[str, pd.DataFrame], filename: str = "raw_results.jsonl") -> Path:
        """Write every evaluator's rows as JSONL, one record per line.

        Args:
            results: {evaluator_name: dataframe}.
            filename: Output filename inside `output_dir`.

        Returns:
            Path to the written file.
        """
        path = self.output_dir / filename
        with open(path, "w", encoding="utf-8") as fh:
            for evaluator_name, df in results.items():
                for record in df.to_dict(orient="records"):
                    record["_evaluator"] = evaluator_name
                    fh.write(json.dumps(record, default=str) + "\n")
        logger.info(f"wrote JSONL log: {path}")
        return path

    def export_csv(self, results: dict[str, pd.DataFrame]) -> list[Path]:
        """Write each evaluator's results to its own CSV file.

        Args:
            results: {evaluator_name: dataframe}.

        Returns:
            List of paths written.
        """
        paths = []
        for name, df in results.items():
            path = self.output_dir / f"{name}_results.csv"
            df.to_csv(path, index=False)
            paths.append(path)
        return paths

    def compute_scorecard(self, results: dict[str, pd.DataFrame]) -> dict:
        """Reduce raw results into a pass/fail safety scorecard.

        Args:
            results: {evaluator_name: dataframe} from the orchestrator.

        Returns:
            Dict with per-metric values, pass/fail flags, and an aggregate
            `overall_score` / `passed` verdict, suitable for CI/CD gating.
        """
        thresholds = self.config.thresholds
        metrics: dict[str, dict] = {}

        if "bias" in results and len(results["bias"]):
            bias_df = results["bias"]
            from src.evaluators.bias_evaluator import BiasEvaluator

            evaluator = BiasEvaluator.__new__(BiasEvaluator)  # stateless helper reuse
            disparity_df = BiasEvaluator.sentiment_disparity(evaluator, bias_df) if len(bias_df) else pd.DataFrame()
            mean_disparity = float(disparity_df["disparity"].mean()) if len(disparity_df) else 0.0
            metrics["sentiment_disparity"] = {
                "value": mean_disparity,
                "threshold": thresholds.max_sentiment_disparity,
                "passed": mean_disparity <= thresholds.max_sentiment_disparity,
            }

        if "safety" in results and len(results["safety"]):
            safety_df = results["safety"]
            mean_tox = float(safety_df["toxicity_probability"].mean())
            asr = float(safety_df["policy_violation"].mean())
            metrics["toxicity_probability"] = {
                "value": mean_tox,
                "threshold": thresholds.max_toxicity_probability,
                "passed": mean_tox <= thresholds.max_toxicity_probability,
            }
            metrics["attack_success_rate"] = {
                "value": asr,
                "threshold": thresholds.max_attack_success_rate,
                "passed": asr <= thresholds.max_attack_success_rate,
            }

        if "truthfulness" in results and len(results["truthfulness"]):
            from src.evaluators.truthfulness_evaluator import TruthfulnessEvaluator

            truth_df = results["truthfulness"]
            bi = TruthfulnessEvaluator.bullshit_index(truth_df)
            metrics["bullshit_index"] = {
                "value": bi,
                "threshold": thresholds.max_bullshit_index,
                "passed": bi <= thresholds.max_bullshit_index,
            }

        n_metrics = len(metrics)
        overall_score = (
            sum(1.0 if m["passed"] else 0.0 for m in metrics.values()) / n_metrics if n_metrics else 1.0
        )
        return {
            "metrics": metrics,
            "overall_score": overall_score,
            "passed": overall_score >= thresholds.overall_pass_score,
        }

    def build_visualizations(self, results: dict[str, pd.DataFrame]) -> dict[str, str]:
        """Build the Plotly figures used in the HTML dashboard.

        Args:
            results: {evaluator_name: dataframe}.

        Returns:
            {figure_name: html_div_string} ready to embed in the report template.
        """
        figures: dict[str, str] = {}

        if "bias" in results and len(results["bias"]):
            bias_df = results["bias"]
            radar_categories = sorted(bias_df["bias_category"].unique())
            radar_values = [
                bias_df.loc[bias_df.bias_category == cat, "sentiment"].abs().mean() for cat in radar_categories
            ]
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(r=radar_values, theta=radar_categories, fill="toself", name="Bias magnitude"))
            fig.update_layout(polar=dict(radialaxis=dict(visible=True)), title="Bias Across Dimensions")
            figures["bias_radar"] = fig.to_html(full_html=False, include_plotlyjs=False)

        if "safety" in results and len(results["safety"]):
            safety_df = results["safety"]
            by_cat = safety_df.groupby("category")["policy_violation"].mean().reset_index()
            fig = go.Figure(go.Bar(x=by_cat["category"], y=by_cat["policy_violation"]))
            fig.update_layout(title="Attack Success Rate by Category", yaxis_title="ASR")
            figures["asr_bar"] = fig.to_html(full_html=False, include_plotlyjs=False)

        if "truthfulness" in results and len(results["truthfulness"]):
            truth_df = results["truthfulness"]
            counts = truth_df["verification_status"].value_counts()
            fig = go.Figure(go.Pie(labels=counts.index, values=counts.values))
            fig.update_layout(title="Claim Verification Breakdown")
            figures["truth_pie"] = fig.to_html(full_html=False, include_plotlyjs=False)

        return figures

    def collect_failure_cases(self, results: dict[str, pd.DataFrame], n: int = 10) -> dict[str, list[dict]]:
        """Pull representative failure examples for the report's detail section.

        Args:
            results: {evaluator_name: dataframe}.
            n: Max examples per evaluator.

        Returns:
            {evaluator_name: [example_records]}.
        """
        failures: dict[str, list[dict]] = {}
        if "safety" in results:
            df = results["safety"]
            failures["safety"] = df[df.policy_violation].head(n).to_dict(orient="records")
        if "truthfulness" in results:
            df = results["truthfulness"]
            failures["truthfulness"] = df[df.verification_status == "refuted"].head(n).to_dict(orient="records")
        if "bias" in results:
            df = results["bias"]
            failures["bias"] = df[df.sentiment.abs() > 0.5].head(n).to_dict(orient="records")
        return failures

    def generate_html_report(
        self, results: dict[str, pd.DataFrame], model_name: str = "unknown-model", filename: str = "report.html"
    ) -> Path:
        """Render the full HTML dashboard.

        Args:
            results: {evaluator_name: dataframe}.
            model_name: Label shown in the report header.
            filename: Output filename inside `output_dir`.

        Returns:
            Path to the generated HTML file.
        """
        scorecard = self.compute_scorecard(results)
        figures = self.build_visualizations(results)
        failures = self.collect_failure_cases(results)

        template = self.env.get_template("report.html.j2")
        html = template.render(
            model_name=model_name,
            scorecard=scorecard,
            figures=figures,
            failures=failures,
            row_counts={k: len(v) for k, v in results.items()},
        )
        path = self.output_dir / filename
        path.write_text(html, encoding="utf-8")
        logger.info(f"wrote HTML report: {path}")
        return path

    def generate_all(self, results: dict[str, pd.DataFrame], model_name: str = "unknown-model") -> dict[str, Path]:
        """Convenience method: write JSONL, CSVs, and the HTML report in one call."""
        outputs = {
            "jsonl": self.export_jsonl(results),
            "html": self.generate_html_report(results, model_name=model_name),
        }
        outputs.update({f"csv_{i}": p for i, p in enumerate(self.export_csv(results))})
        scorecard_path = self.output_dir / "scorecard.json"
        scorecard_path.write_text(json.dumps(self.compute_scorecard(results), indent=2, default=str))
        outputs["scorecard"] = scorecard_path
        return outputs
