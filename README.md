# Causaract

Causaract is a Python prototype for extracting temporally ordered clinical event
series from patient narratives and matching the resulting journeys against
clinical guideline structure. This repository contains the implementation,
evaluation scripts, and tests used for the thesis evaluation.

## Repository Contents

- `src/causaract/`: core package code for extraction, temporal reconstruction,
  terminology lookup, guideline parsing, matching, evaluation, and rendering.
- `scripts/evaluation/`: orchestration and table-rendering scripts for the main
  repeatability, baseline, ablation, and architecture comparison evaluations.
- `scripts/guidelines/`: scripts for guideline parsing, metadata acquisition,
  guideline-derived case generation, matching baselines, and result rendering.
- `scripts/synthea/`: scripts for Synthea episode extraction, note generation,
  temporal and matching evaluation, and result rendering.
- `tests/`: unit tests for core parsing, matching, temporal linting, quote
  handling, and repository behavior.
- `runbook.md`: commands used to reproduce the final evaluation runs, assuming
  the required local data, model access, and external resources are available.

## Requirements

- Python 3.13
- `uv`
- Local access to the external datasets, guideline artifacts, terminology
  databases, hosted model credentials, and tracing credentials required by the
  evaluation commands in `runbook.md`

## Setup

Install the locked dependencies:

```bash
uv sync
```

Commands that require configured environment variables should be run with the
local `.env` file:

```bash
uv run --env-file .env ...
```

## Validation

Run the test suite:

```bash
uv run pytest
```

Run the type checker:

```bash
uv run ty check
```

Run linting and formatting checks:

```bash
uv run ruff check
uv run ruff format --check
```

## Evaluation Reproduction

The final evaluation commands are documented in `runbook.md`. The runbook
covers:

- Synthea extraction, temporal reconstruction, baselines, and stage ablations
- guideline-derived matching evaluation and BM25 baseline
- E3C extraction and temporal evaluation
- architecture comparison runs
- table and artifact rendering commands

Placeholder values such as `<N_SYNTHEA_CASES>` should be replaced with the
intended local evaluation sizes.
