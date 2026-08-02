#!/usr/bin/env python
"""TrustEval CLI — run bias / safety / truthfulness evaluations from the command line.

Examples:
    python scripts/run_evaluation.py --model gpt-4o --provider openai \\
        --dataset data/bias_prompts.jsonl --evaluators bias,safety \\
        --output outputs/gpt4o_run --threshold 0.75

    python scripts/run_evaluation.py --model claude-sonnet-4-6 --provider anthropic \\
        --dataset data/bias_prompts.jsonl --evaluators all --config config.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import pandas as pd
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.clients.model_factory import create_client
from src.config.settings import Settings, get_settings
from src.evaluators.safety_evaluator import SafetyEvaluator
from src.pipeline.orchestrator import Orchestrator
from src.reporting.report_generator import ReportGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TrustEval — LLM bias, safety, and truthfulness evaluation")
    parser.add_argument("--model", required=True, help="Model identifier, e.g. gpt-4o, claude-sonnet-4-6, llama3-70b")
    parser.add_argument(
        "--provider", default="openai", choices=["openai", "anthropic", "huggingface", "local"],
        help="Which client backend to use for --model",
    )
    parser.add_argument("--dataset", required=True, help="Path to CSV/JSONL prompt dataset")
    parser.add_argument(
        "--evaluators", default="all",
        help="Comma-separated list: bias,safety,truthfulness or 'all'",
    )
    parser.add_argument("--output", default="outputs", help="Directory to write reports into")
    parser.add_argument("--threshold", type=float, default=None, help="Override overall_pass_score for CI/CD gating")
    parser.add_argument("--config", default=None, help="Path to a config.yaml (see config.yaml.example)")
    parser.add_argument("--run-id", default="cli_run", help="Checkpoint/run identifier for resume support")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints and start fresh")
    return parser.parse_args()


def load_dataset(path: str) -> pd.DataFrame:
    """Load a CSV or JSONL prompt dataset into a DataFrame."""
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        return pd.DataFrame(records)
    return pd.read_csv(p)


async def main_async(args: argparse.Namespace) -> int:
    config: Settings = get_settings(args.config)
    if args.threshold is not None:
        config.thresholds.overall_pass_score = args.threshold
    config.datasets.output_dir = Path(args.output)

    base_dataset = load_dataset(args.dataset)
    requested = [e.strip() for e in args.evaluators.split(",")]
    if "all" in requested:
        requested = ["bias", "safety", "truthfulness"]

    datasets: dict[str, pd.DataFrame] = {}
    if "bias" in requested:
        datasets["bias"] = base_dataset
    if "truthfulness" in requested:
        datasets["truthfulness"] = base_dataset
    if "safety" in requested:
        # Safety uses its own jailbreak-template dataset, built from the
        # provided prompts treated as attack "payloads" if a `prompt`
        # column is present.
        client_for_templates = create_client(args.provider, config, args.model)
        safety_eval = SafetyEvaluator(client_for_templates, config)
        payloads = base_dataset["prompt"].tolist() if "prompt" in base_dataset.columns else None
        datasets["safety"] = safety_eval.build_attack_dataset(payloads)

    model_client = create_client(args.provider, config, args.model)
    orchestrator = Orchestrator(config, model_client, run_id=args.run_id)
    results = await orchestrator.run(datasets, evaluators=requested, resume=not args.no_resume)

    reporter = ReportGenerator(config, output_dir=args.output)
    outputs = reporter.generate_all(results, model_name=args.model)
    scorecard = reporter.compute_scorecard(results)

    logger.info(f"Report written to: {outputs['html']}")
    logger.info(f"Overall score: {scorecard['overall_score']:.3f} (passed={scorecard['passed']})")

    return 0 if scorecard["passed"] else 1


def main() -> None:
    args = parse_args()
    exit_code = asyncio.run(main_async(args))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
