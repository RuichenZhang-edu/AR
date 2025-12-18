#!/usr/bin/env bash
set -euo pipefail

MODEL=qwen-omni
DEVICE=5
BASE="/playpen-shared/ruichen/projects/AR/EgoThink"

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

for i in "${!names[@]}"; do
  ds="${names[$i]}"
  ann="${paths[$i]}"
  echo "Running $ds ..."
  python "$BASE/eval.py" \
    --model_name "$MODEL" \
    --device "$DEVICE" \
    --annotation_path "$ann" \
    --answer_path "$BASE/results/$ds" \
    --batch_size 1
done