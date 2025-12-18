#!/usr/bin/env bash
set -euo pipefail

# Python path in conda environment
PYTHON="/playpen-shared/ruichen/conda-environment/egothink/bin/python"

# Load Azure OpenAI configuration
source "$(dirname "$0")/azure_config.sh"

MODEL=qwen-omni
JUDGE_MODEL=gpt-4.1
PARALLEL=4
BASE="/playpen-shared/ruichen/projects/AR/EgoThink"

# All benchmark names
bench_names=(
  "Activity"
  "Object-existence"
  "Object-affordance"
  "Object-attribute"
  "Localization-location"
  "Localization-spatial"
  "Planning-assistance"
  "Planning-navigation"
  "Forecast"
  "Reasoning-comparing"
  "Reasoning-counting"
  "Reasoning-situated"
)

echo "========================================="
echo "Running judgments for all benchmarks"
echo "Model: $MODEL"
echo "Judge: $JUDGE_MODEL"
echo "Parallel: $PARALLEL"
echo "========================================="
echo ""

for bench in "${bench_names[@]}"; do
  echo ">>> Processing benchmark: $bench"
  
  # Run judgment
  python "$BASE/gen_judgment.py" \
    --data-folder "$BASE/results" \
    --bench-name "$bench" \
    --mode single \
    --model-list "$MODEL" \
    --judge-model "$JUDGE_MODEL" \
    --parallel "$PARALLEL" \
    --judge-file "$BASE/judge_prompts.jsonl"
  
  echo "✓ Completed judgment: $bench"
  echo ""
done

echo "========================================="
echo "All judgments completed!"
echo "========================================="
echo ""
echo "Displaying results for all benchmarks..."
echo ""

for bench in "${bench_names[@]}"; do
  echo "========================================="
  echo "Results for: $bench"
  echo "========================================="
  
  $PYTHON "$BASE/show_result.py" \
    --input-file "$BASE/results/$bench/model_judgment/${JUDGE_MODEL}_single.jsonl" \
    --judge-model "$JUDGE_MODEL" \
    --model-list "$MODEL" \
    --mode single
  
  echo ""
done

echo "========================================="
echo "All results displayed!"
echo "========================================="
