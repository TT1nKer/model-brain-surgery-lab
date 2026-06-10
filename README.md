# model-brain-surgery-lab

Evolved from [model_brain_surgery](https://github.com/original/model_brain_surgery) — generalized dimensional surgery on transformer models.

## What this is

A research framework for finding and manipulating behavioral dimensions in LLM activation/weight space. Goes beyond the original "harmful refusal ablation" to explore:

- **Dimensional surgery** — find and edit activation directions for tone, language, confidence, persona
- **Knowledge/Reasoning separation** — can we strip factual knowledge while preserving reasoning?
- **Live memory editing** (roadmap) — runtime knowledge injection without retraining

## Quick start

```bash
pip install -r requirements.txt
python download_qwen.py  # get Qwen3-1.7B
```

### Dimensional surgery

```bash
# Test: can we find and ablate the "formal tone" direction?
python dim_surgery.py \
    --prompt-a prompts_formal.py --var-a formal_prompts \
    --prompt-b prompts_casual.py --var-b casual_prompts \
    --dim-name tone --ablation-target a --skip-save
```

### Knowledge vs Reasoning separation

```bash
python separate_knowledge.py --mode mlp_down --start-layer 20 --step 2
```

## Layout

```
dim_surgery.py          # Generic dimensional ablation (tone, language, confidence...)
separate_knowledge.py   # Knowledge/reasoning separation experiment
prompts_*.py            # Prompt sets for different dimensions
test_all_dims.sh        # Smoke-test all dimensions
```

## Method

All experiments follow the same core principle:

1. Capture last-token hidden states from target layers for two contrastive prompt sets
2. Compute the difference vector between the two mean activations
3. Edit `mlp.down_proj.weight` to remove the component along that direction:
   ```
   W' = W - α · v v^T W
   ```
4. (Reverse) To amplify a direction: `W' = W + α · v v^T W`

This is a weight-space rank-1 projection — permanent, no hooks needed at inference time.

## Related work

- [Refusal in LLMs Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) (Arditi et al., 2024)
- [Representation Engineering: A Top-Down Approach to AI Transparency](https://arxiv.org/abs/2310.01405) (Zou et al., 2023)
- [Mass-Editing Memory in a Transformer](https://arxiv.org/abs/2210.07229) (Meng et al., 2023)
