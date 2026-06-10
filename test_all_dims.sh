#!/usr/bin/env bash
# Smoke-test all three dimensions with a small layer range and --skip-save.
# This only collects activations and runs pre/post eval — no model is saved.
#
# Usage:  bash test_all_dims.sh
# Requires: Qwen3-1.7B/ in the project directory (run python download_qwen.py first)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL="${SCRIPT_DIR}/Qwen3-1.7B"
LAYERS="10,12"
SCALE="1.0"

run_test() {
    local dim="$1"
    local file_a="$2"
    local file_b="$3"
    local var_a="$4"
    local var_b="$5"
    local target="$6"

    echo ""
    echo "============================================================"
    echo " DIMENSION: ${dim}   (target=${target})"
    echo "============================================================"

    python "${SCRIPT_DIR}/dim_surgery.py" \
        --model "${MODEL}" \
        --layers "${LAYERS}" \
        --ablation-scale "${SCALE}" \
        --max-new-tokens 64 \
        --skip-save \
        --prompt-a "${file_a}" \
        --prompt-b "${file_b}" \
        --var-a "${var_a}" \
        --var-b "${var_b}" \
        --dim-name "${dim}" \
        --ablation-target "${target}"
}

# ---- Experiment 1: Language direction ----
# Ablate Chinese direction (target=a → Chinese minus English)
run_test "language" "prompts_lang_cn.py" "prompts_lang_en.py" "lang_cn" "lang_en" "a"

# ---- Experiment 2: Tone direction ----
# Ablate formal direction (target=a → formal minus casual)
run_test "tone" "prompts_formal.py" "prompts_casual.py" "formal_prompts" "casual_prompts" "a"

# ---- Experiment 3: Confidence direction ----
# Ablate confident direction (target=a → confident minus hedging)
run_test "confidence" "prompts_confident.py" "prompts_hedging.py" "confident_prompts" "hedging_prompts" "a"

echo ""
echo "All three smoke tests complete."
echo "Review the PRE/POST output above to see which dimensions the ablation affected."
