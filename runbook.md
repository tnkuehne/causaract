# Evaluation Reproduction Runbook

This file summarizes the commands used to produce the final evaluation artifacts.
The commands assume a working Python environment managed by `uv` and the required
external datasets, guideline artifacts, terminology databases, model credentials,
and tracing credentials are available locally.

The final evaluation uses three repeated runs per selected case. Standard runs
are stored below `data/eval_cache/final_standard_3x`. Stage ablations are stored
in separate `data/eval_cache/final_ablation_*_3x` directories. The architecture
comparison is stored below `data/eval_cache/final_architecture_comparison_3x`.

Commands that call hosted models or tracing services use:

```bash
uv run --env-file .env ...
```

The final standard runs use `--no-canonical-import` so that repeat `00` is
executed as part of the final run rather than imported from older cache files.

## Standard Synthea Evaluation

Run the standard sequential pipeline on fixed generated Synthea notes.

```bash
uv run --env-file .env python scripts/evaluation/run_repeatability_probe.py \
  --backend sequential \
  --repeats 3 \
  --synthea-total-cases <N_SYNTHEA_CASES> \
  --skip-guideline-derived \
  --skip-e3c \
  --output-dir data/eval_cache/final_standard_3x \
  --run-id final_standard_3x \
  --no-canonical-import \
  --concurrency 6
```

Run deterministic Synthea baselines.

```bash
uv run --env-file .env python scripts/evaluation/run_extraction_baselines.py \
  --synthea-root data/eval_cache/final_standard_3x/sequential/synthea \
  --skip-e3c \
  --output data/eval_cache/final_standard_3x/extraction_baselines.json

uv run --env-file .env python scripts/evaluation/run_temporal_baselines.py \
  data/eval_cache/final_standard_3x/sequential/synthea \
  --output data/eval_cache/final_standard_3x/synthea_temporal_baselines.json
```

Render Synthea tables and audit artifacts.

```bash
uv run --env-file .env python scripts/synthea/render_synthea_eval_tables.py \
  --repeatability-root data/eval_cache/final_standard_3x/sequential/synthea \
  --extraction-baselines data/eval_cache/final_standard_3x/extraction_baselines.json \
  --temporal-baselines data/eval_cache/final_standard_3x/synthea_temporal_baselines.json \
  --data-output-dir data/eval_cache/final_standard_3x/rendered/synthea \
  --tex-output-dir thesis/generated/repeatability
```

## Synthea Stage Ablations

These commands rerun one selected stage while using upstream artifacts from the
standard Synthea run.

Extraction with `gpt-5-mini`:

```bash
CAUSARACT_AGENT_MODEL=gpt-5-mini \
CAUSARACT_AGENT_REASONING_EFFORT=minimal \
uv run --env-file .env python scripts/evaluation/run_stage_ablation.py \
  --stage extraction \
  --track synthea \
  --reference-root data/eval_cache/final_standard_3x/sequential/synthea \
  --output-dir data/eval_cache/final_ablation_synthea_extraction_gpt5mini_3x/sequential/synthea \
  --repeats 3 \
  --run-id final_ablation_synthea_extraction_gpt5mini_3x \
  --concurrency 6
```

Temporal reconstruction with `gpt-5-mini`:

```bash
CAUSARACT_AGENT_MODEL=gpt-5-mini \
CAUSARACT_AGENT_REASONING_EFFORT=minimal \
uv run --env-file .env python scripts/evaluation/run_stage_ablation.py \
  --stage temporal \
  --track synthea \
  --reference-root data/eval_cache/final_standard_3x/sequential/synthea \
  --output-dir data/eval_cache/final_ablation_synthea_temporal_gpt5mini_3x/sequential/synthea \
  --repeats 3 \
  --run-id final_ablation_synthea_temporal_gpt5mini_3x \
  --concurrency 6
```

Temporal reconstruction without the temporal lint tool:

```bash
uv run --env-file .env python scripts/evaluation/run_stage_ablation.py \
  --stage temporal \
  --track synthea \
  --reference-root data/eval_cache/final_standard_3x/sequential/synthea \
  --output-dir data/eval_cache/final_ablation_synthea_temporal_no_lint_3x/sequential/synthea \
  --repeats 3 \
  --run-id final_ablation_synthea_temporal_no_lint_3x \
  --disable-temporal-lint-tool \
  --concurrency 6
```

Render Synthea tables with ablation rows.

```bash
uv run --env-file .env python scripts/synthea/render_synthea_eval_tables.py \
  --repeatability-root data/eval_cache/final_standard_3x/sequential/synthea \
  --extraction-baselines data/eval_cache/final_standard_3x/extraction_baselines.json \
  --temporal-baselines data/eval_cache/final_standard_3x/synthea_temporal_baselines.json \
  --extraction-ablation 'gpt-5-mini extraction=data/eval_cache/final_ablation_synthea_extraction_gpt5mini_3x/sequential/synthea' \
  --temporal-ablation 'gpt-5-mini temporal=data/eval_cache/final_ablation_synthea_temporal_gpt5mini_3x/sequential/synthea' \
  --temporal-ablation 'no lint tool=data/eval_cache/final_ablation_synthea_temporal_no_lint_3x/sequential/synthea' \
  --data-output-dir data/eval_cache/final_standard_3x/rendered/synthea \
  --tex-output-dir thesis/generated/repeatability
```

## Guideline-Derived Matching Evaluation

Run the standard pipeline on guideline-derived cases.

```bash
uv run --env-file .env python scripts/evaluation/run_repeatability_probe.py \
  --backend sequential \
  --repeats 3 \
  --guideline-total-cases <N_GUIDELINE_CASES> \
  --skip-synthea \
  --skip-e3c \
  --output-dir data/eval_cache/final_standard_3x \
  --run-id final_standard_3x \
  --no-canonical-import \
  --concurrency 6
```

Run deterministic BM25 guideline baselines.

```bash
uv run --env-file .env python scripts/guidelines/run_bm25_guideline_baseline.py \
  --case-root data/guideline_derived_cases \
  --agent-repeatability-root data/eval_cache/final_standard_3x/sequential/guideline_derived \
  --output data/eval_cache/final_standard_3x/bm25_guideline_baseline.json
```

Matching with `gpt-5-mini`, using standard extraction and temporal artifacts:

```bash
CAUSARACT_AGENT_MODEL=gpt-5-mini \
CAUSARACT_AGENT_REASONING_EFFORT=minimal \
uv run --env-file .env python scripts/evaluation/run_stage_ablation.py \
  --stage matching \
  --track guideline_derived \
  --reference-root data/eval_cache/final_standard_3x/sequential/guideline_derived \
  --output-dir data/eval_cache/final_ablation_guideline_matching_gpt5mini_3x/sequential/guideline_derived \
  --repeats 3 \
  --run-id final_ablation_guideline_matching_gpt5mini_3x \
  --concurrency 6
```

Matching without terminology tools, using standard extraction and temporal
artifacts:

```bash
uv run --env-file .env python scripts/evaluation/run_stage_ablation.py \
  --stage matching \
  --track guideline_derived \
  --reference-root data/eval_cache/final_standard_3x/sequential/guideline_derived \
  --output-dir data/eval_cache/final_ablation_guideline_matching_no_terminology_3x/sequential/guideline_derived \
  --repeats 3 \
  --run-id final_ablation_guideline_matching_no_terminology_3x \
  --disable-terminology-tools \
  --concurrency 6
```

Matching with `gpt-5-mini` and without terminology tools, using standard
extraction and temporal artifacts:

```bash
CAUSARACT_AGENT_MODEL=gpt-5-mini \
CAUSARACT_AGENT_REASONING_EFFORT=minimal \
uv run --env-file .env python scripts/evaluation/run_stage_ablation.py \
  --stage matching \
  --track guideline_derived \
  --reference-root data/eval_cache/final_standard_3x/sequential/guideline_derived \
  --output-dir data/eval_cache/final_ablation_guideline_matching_no_terminology_gpt5mini_3x/sequential/guideline_derived \
  --repeats 3 \
  --run-id final_ablation_guideline_matching_no_terminology_gpt5mini_3x \
  --disable-terminology-tools \
  --concurrency 6
```

Render guideline-derived tables and audit artifacts.

```bash
uv run --env-file .env python scripts/guidelines/render_guideline_eval_tables.py \
  --agent-root data/eval_cache/final_standard_3x/sequential/guideline_derived \
  --bm25 data/eval_cache/final_standard_3x/bm25_guideline_baseline.json \
  --agent-ablation 'gpt-5-mini matching=data/eval_cache/final_ablation_guideline_matching_gpt5mini_3x/sequential/guideline_derived' \
  --agent-ablation 'no terminology tools=data/eval_cache/final_ablation_guideline_matching_no_terminology_3x/sequential/guideline_derived' \
  --agent-ablation 'gpt-5-mini no terminology=data/eval_cache/final_ablation_guideline_matching_no_terminology_gpt5mini_3x/sequential/guideline_derived' \
  --data-output-dir data/eval_cache/final_standard_3x/rendered/guideline_derived \
  --tex-output-dir thesis/generated
```

## E3C Evaluation

Run the standard sequential pipeline on E3C documents.

```bash
uv run --env-file .env python scripts/evaluation/run_repeatability_probe.py \
  --backend sequential \
  --repeats 3 \
  --e3c-total-cases <N_E3C_CASES> \
  --skip-synthea \
  --skip-guideline-derived \
  --output-dir data/eval_cache/final_standard_3x \
  --run-id final_standard_3x \
  --no-canonical-import \
  --concurrency 6
```

Run deterministic E3C baselines.

```bash
uv run --env-file .env python scripts/evaluation/run_extraction_baselines.py \
  --e3c-root data/eval_cache/final_standard_3x/sequential/e3c \
  --skip-synthea \
  --output data/eval_cache/final_standard_3x/extraction_baselines.json

uv run --env-file .env python scripts/evaluation/run_e3c_temporal_baselines.py \
  data/eval_cache/final_standard_3x/sequential/e3c \
  --output data/eval_cache/final_standard_3x/e3c_temporal_baselines.json
```

Extraction with `gpt-5-mini`:

```bash
CAUSARACT_AGENT_MODEL=gpt-5-mini \
CAUSARACT_AGENT_REASONING_EFFORT=minimal \
uv run --env-file .env python scripts/evaluation/run_stage_ablation.py \
  --stage extraction \
  --track e3c \
  --reference-root data/eval_cache/final_standard_3x/sequential/e3c \
  --output-dir data/eval_cache/final_ablation_e3c_extraction_gpt5mini_3x/sequential/e3c \
  --repeats 3 \
  --run-id final_ablation_e3c_extraction_gpt5mini_3x \
  --concurrency 6
```

Temporal reconstruction with `gpt-5-mini`:

```bash
CAUSARACT_AGENT_MODEL=gpt-5-mini \
CAUSARACT_AGENT_REASONING_EFFORT=minimal \
uv run --env-file .env python scripts/evaluation/run_stage_ablation.py \
  --stage temporal \
  --track e3c \
  --reference-root data/eval_cache/final_standard_3x/sequential/e3c \
  --output-dir data/eval_cache/final_ablation_e3c_temporal_gpt5mini_3x/sequential/e3c \
  --repeats 3 \
  --run-id final_ablation_e3c_temporal_gpt5mini_3x \
  --concurrency 6
```

Temporal reconstruction without the temporal lint tool:

```bash
uv run --env-file .env python scripts/evaluation/run_stage_ablation.py \
  --stage temporal \
  --track e3c \
  --reference-root data/eval_cache/final_standard_3x/sequential/e3c \
  --output-dir data/eval_cache/final_ablation_e3c_temporal_no_lint_3x/sequential/e3c \
  --repeats 3 \
  --run-id final_ablation_e3c_temporal_no_lint_3x \
  --disable-temporal-lint-tool \
  --concurrency 6
```

Render E3C tables and audit artifacts.

```bash
uv run --env-file .env python scripts/evaluation/render_e3c_eval_tables.py \
  --repeatability-root data/eval_cache/final_standard_3x/sequential/e3c \
  --extraction-baselines data/eval_cache/final_standard_3x/extraction_baselines.json \
  --temporal-baselines data/eval_cache/final_standard_3x/e3c_temporal_baselines.json \
  --extraction-ablation 'gpt-5-mini extraction=data/eval_cache/final_ablation_e3c_extraction_gpt5mini_3x/sequential/e3c' \
  --temporal-ablation 'gpt-5-mini temporal=data/eval_cache/final_ablation_e3c_temporal_gpt5mini_3x/sequential/e3c' \
  --temporal-ablation 'no lint tool=data/eval_cache/final_ablation_e3c_temporal_no_lint_3x/sequential/e3c' \
  --data-output-dir data/eval_cache/final_standard_3x/rendered/e3c \
  --tex-output-dir thesis/generated/repeatability
```

## Architecture Comparison

Run the matched sequential/monolithic backend comparison.

```bash
uv run --env-file .env python scripts/evaluation/run_repeatability_probe.py \
  --backend both \
  --repeats 3 \
  --synthea-total-cases <N_ARCH_SYNTHEA_CASES> \
  --guideline-total-cases <N_ARCH_GUIDELINE_CASES> \
  --e3c-total-cases <N_ARCH_E3C_CASES> \
  --output-dir data/eval_cache/final_architecture_comparison_3x \
  --run-id final_architecture_comparison_3x \
  --no-canonical-import \
  --concurrency 6
```

Render architecture-quality and guideline-library tables.

```bash
uv run --env-file .env python scripts/evaluation/render_architecture_comparison_tables.py \
  --repeatability-root data/eval_cache/final_architecture_comparison_3x \
  --data-output-dir data/eval_cache/final_architecture_comparison_3x/rendered \
  --tex-output-dir thesis/generated/repeatability
```

Export usage and cost tables from Langfuse for the same architecture-comparison
run.

```bash
uv run --env-file .env python scripts/evaluation/export_langfuse_usage.py \
  --run-id final_architecture_comparison_3x \
  --data-output-dir data/eval_cache/final_architecture_comparison_3x/usage \
  --tex-output-dir thesis/generated/repeatability
```

If Langfuse traces have already been exported to JSON, rerender with the
script's `--input-json` option instead of fetching traces again.
