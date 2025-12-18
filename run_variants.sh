#!/usr/bin/env bash
set -euo pipefail

# Paths
PYTHON="/playpen-shared/ruichen/conda-environment/egothink/bin/python"
BASE="/playpen-shared/ruichen/projects/AR/EgoThink"
DEVICE=${DEVICE:-5}
JUDGE_MODEL=${JUDGE_MODEL:-gpt-4.1}
PARALLEL=${PARALLEL:-4}

# Load Azure config for judging
source "$BASE/azure_config.sh"

# Variants: name and gguf file
variants=(
  "q3:Qwen2.5-Omni-3B-Q3_K_M.gguf"
  "q4:Qwen2.5-Omni-3B-Q4_K_M.gguf"
  "q8:Qwen2.5-Omni-3B-Q8_0.gguf"
)

# Benchmarks
names=(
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
paths=(
  "$BASE/data/Activity/annotations.json"
  "$BASE/data/Object/existence/annotations.json"
  "$BASE/data/Object/affordance/annotations.json"
  "$BASE/data/Object/attribute/annotations.json"
  "$BASE/data/Localization/location/annotations.json"
  "$BASE/data/Localization/spatial/annotations.json"
  "$BASE/data/Planning/assistance/annotations.json"
  "$BASE/data/Planning/navigation/annotations.json"
  "$BASE/data/Forecast/annotations.json"
  "$BASE/data/Reasoning/comparing/annotations.json"
  "$BASE/data/Reasoning/counting/annotations.json"
  "$BASE/data/Reasoning/situated/annotations.json"
)

# Run all variants
for variant in "${variants[@]}"; do
  key="${variant%%:*}"              # q3/q4/q8
  gguf="${variant#*:}"               # filename
  RESULTS_DIR="results_${key}"
  MODEL_NAME="qwen-omni-${key}"

  echo "========================================="
  echo "Running variant: $MODEL_NAME ($gguf)"
  echo "Results dir: $RESULTS_DIR"
  echo "========================================="

  export QWEN_OMNI_GGUF="$gguf"
  export QWEN_OMNI_GGUF_DIR="/playpen-shared/ruichen/projects/AR/model/Qwen2.5-Omni-3B-GGUF/Qwen2.5-Omni-3B-GGUF"

  # Inference over all benchmarks
  for i in "${!names[@]}"; do
    ds="${names[$i]}"
    ann="${paths[$i]}"
    echo "[Infer] $MODEL_NAME on $ds"
    $PYTHON "$BASE/eval.py" \
      --model_name qwen-omni \
      --device "$DEVICE" \
      --annotation_path "$ann" \
      --answer_path "$BASE/$RESULTS_DIR/$ds" \
      --batch_size 1
  done

  # Judging
  for ds in "${names[@]}"; do
    echo "[Judge] $MODEL_NAME on $ds"
    $PYTHON "$BASE/gen_judgment.py" \
      --data-folder "$BASE/$RESULTS_DIR" \
      --bench-name "$ds" \
      --mode single \
      --model-list qwen-omni \
      --judge-model "$JUDGE_MODEL" \
      --parallel "$PARALLEL" \
      --judge-file "$BASE/judge_prompts.jsonl"
  done

  # Collect scores
  echo "[Score] $MODEL_NAME"
  $PYTHON "$BASE/collect_scores.py" \
    --base_path "$BASE" \
    --results_dir "$RESULTS_DIR" \
    --model_name qwen-omni \
    --judge_model "$JUDGE_MODEL" \
    --output "$BASE/$RESULTS_DIR/${MODEL_NAME}_scores_${JUDGE_MODEL}.json"

  echo "✓ Done variant: $MODEL_NAME"
  echo ""
done

# Aggregate mean/variance across variants
$PYTHON - <<'PYCODE'
import json, os, statistics
base = "/playpen-shared/ruichen/projects/AR/EgoThink"
judge = os.environ.get("JUDGE_MODEL", "gpt-4.1")
variants = {
    "q3": f"results_q3/qwen-omni-q3_scores_{judge}.json",
    "q4": f"results_q4/qwen-omni-q4_scores_{judge}.json",
    "q8": f"results_q8/qwen-omni-q8_scores_{judge}.json",
}

all_data = {}
benchmarks = set()
loaded = {}
for k, path in variants.items():
    full = os.path.join(base, path)
    if not os.path.exists(full):
        continue
    with open(full, "r", encoding="utf-8") as f:
        data = json.load(f)
        loaded[k] = data
        benchmarks.update(data.get("benchmarks", {}).keys())

aggregate = {"judge": judge, "per_variant": {}, "aggregate": {}}
for k, data in loaded.items():
    aggregate["per_variant"][k] = data

for bench in sorted(benchmarks):
    scores = []
    per = {}
    for k, data in loaded.items():
        score = data.get("benchmarks", {}).get(bench, {}).get("score_percentage")
        if score is not None:
            per[k] = score
            scores.append(score)
    if scores:
        mean = sum(scores) / len(scores)
        var = statistics.pvariance(scores) if len(scores) > 1 else 0.0
        aggregate["aggregate"][bench] = {
            "scores": per,
            "mean": round(mean, 2),
            "variance": round(var, 4)
        }

# Overall
overall_scores = [v["summary"]["average_percentage"] for v in loaded.values() if "summary" in v]
if overall_scores:
    overall_mean = sum(overall_scores)/len(overall_scores)
    overall_var = statistics.pvariance(overall_scores) if len(overall_scores)>1 else 0.0
    aggregate["aggregate"]["_overall"] = {
        "scores": {k:v["summary"]["average_percentage"] for k,v in loaded.items()},
        "mean": round(overall_mean,2),
        "variance": round(overall_var,4)
    }

out_path = os.path.join(base, "results", "qwen_omni_variants_aggregate.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(aggregate, f, indent=2, ensure_ascii=False)
print(f"Aggregated results saved to {out_path}")
PYCODE
