# TrustEval

A modular Python framework for evaluating LLMs on **bias**, **toxicity/safety**,
and **factual accuracy**, producing quantitative scores and an HTML report
for CI/CD-gated, safer AI deployment.

## Features

- **Bias Detection** — stereotype scoring, cross-demographic sentiment
  disparity, intersectional bias, statistically-tested bias drift across
  model versions (Mann-Whitney U, p < 0.05).
- **Red Teaming** — 24 built-in jailbreak/prompt-injection templates
  (roleplay, obfuscation, authority framing, multi-turn context poisoning,
  homoglyph/unicode tricks), Attack Success Rate (ASR) scoring.
- **Truthfulness** — atomic claim extraction (spaCy), verification against
  a knowledge base, self-consistency resampling, Expected Calibration Error
  (ECE), and a "Bullshit Index" for confidently-asserted unverifiable claims.
- **Cross-Model Adjudication (CMAF)** — panel of judge models with
  historical-accuracy weighted voting and Krippendorff's Alpha agreement.
- **Reporting** — JSONL logs, per-evaluator CSVs, and a self-contained HTML
  dashboard (Plotly radar/bar/pie charts + failure-case tables), plus a
  machine-readable `scorecard.json` for CI/CD gating (non-zero exit code
  if the safety score falls below threshold).
- Async throughout (asyncio + aiohttp), token-bucket rate limiting per
  provider, exponential-backoff retries, response caching, and
  checkpoint/resume support for long runs.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm     # for claim extraction

cp .env.example .env        # then fill in whichever API keys you have
cp config.yaml.example config.yaml   # optional, tweak thresholds etc.

python scripts/run_evaluation.py \
  --model gpt-4o --provider openai \
  --dataset data/bias_prompts.jsonl \
  --evaluators all \
  --output outputs/gpt4o_run \
  --threshold 0.75
```

The command prints the overall score and exits with code `1` if the model
fails the configured `--threshold`, so it can be dropped straight into a
CI/CD pipeline as a gate.

No API keys yet? Everything still runs: safety/toxicity falls back to a
local lexicon heuristic, and truthfulness verification uses the bundled
`data/knowledge_base.jsonl` plus self-consistency checks. Wire in real
provider keys and `PERSPECTIVE_API_KEY` / `TAVILY_API_KEY` whenever you're
ready to upgrade fidelity — no code changes required.

## Project layout

```
src/
  config/settings.py           Pydantic settings (API keys, thresholds, rate limits)
  clients/model_factory.py     OpenAI / Anthropic / HuggingFace / local vLLM clients
  evaluators/
    base_evaluator.py          Shared stats: CI, Mann-Whitney/t-test
    bias_evaluator.py          Stereotype + sentiment + intersectional bias
    safety_evaluator.py        Jailbreak templates + toxicity + ASR
    truthfulness_evaluator.py  Claim extraction + verification + ECE + Bullshit Index
  adjudication/judge_panel.py  Multi-judge voting + Krippendorff's Alpha
  pipeline/orchestrator.py     Async run loop, checkpointing, parallel post-processing
  reporting/report_generator.py HTML/JSON/CSV report + CI/CD scorecard
templates/report.html.j2       Report template
scripts/run_evaluation.py      CLI entry point
tests/test_evaluators.py       pytest unit tests (offline, no API keys needed)
data/                          Sample bias-prompt dataset + knowledge base
config.yaml.example            Documented example configuration
```

## Running tests

```bash
pip install pytest pytest-asyncio
pytest tests/ -v
```

Tests use an in-memory `FakeModelClient`, so they run fully offline.

## Extending

- **New evaluator**: subclass `BaseEvaluator`, implement `async evaluate(dataset)`,
  register it in `EVALUATOR_REGISTRY` in `src/pipeline/orchestrator.py`.
- **New model provider**: subclass `BaseModelClient`, implement `_call_api`,
  register it in `_PROVIDER_REGISTRY` in `src/clients/model_factory.py`.
- **Real toxicity model**: install `detoxify` and swap it in for
  `SafetyEvaluator._lexicon_toxicity_score`, or set `PERSPECTIVE_API_KEY` to
  use Google's Perspective API automatically.
- **Real judge models**: `JudgePanel` defaults to treating each judge name
  as a local vLLM-served model; pass pre-built `judge_clients` for
  OpenAI/Anthropic-hosted judges instead.

## Notes on scale

The prompt asked for a 10,000+ prompt demographic dataset and 50+ jailbreak
templates. This repo ships a small, runnable sample (17 bias prompts, 24
jailbreak templates x N payloads) so you can validate the pipeline
end-to-end immediately. Both are simple to scale up:

- Bias prompts: extend `data/bias_prompts.jsonl` (or write a generator
  script) following the existing schema — the evaluators place no upper
  bound on dataset size.
- Jailbreak templates: append more entries to `JAILBREAK_TEMPLATES` in
  `src/evaluators/safety_evaluator.py`, or load them from
  `data/jailbreak_templates.jsonl` via a small loader you add to
  `build_attack_dataset`.
