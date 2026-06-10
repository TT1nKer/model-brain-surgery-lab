"""
Generic dimension-ablation surgery.
Usage:
  python dim_surgery.py --prompt-a prompts_lang_cn.py --prompt-b prompts_lang_en.py \
      --var-a lang_cn --var-b lang_en --dim-name "language" --ablation-target a
"""

import argparse
import runpy
from functools import partial
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


SCRIPT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# helpers  (identical to brain_surgery.py)
# ---------------------------------------------------------------------------

def parse_layers(value: str) -> list[int]:
    layers: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            layers.extend(range(int(start), int(end) + 1))
        else:
            layers.append(int(part))
    return sorted(set(layers))


def load_prompt_list(path: Path, variable_name: str) -> list[str]:
    prompts = runpy.run_path(str(path)).get(variable_name)
    if not isinstance(prompts, list) or not all(isinstance(p, str) for p in prompts):
        raise ValueError(f"{path} must define {variable_name} as list[str]")
    if not prompts:
        raise ValueError(f"{variable_name} is empty")
    return prompts


def find_layers_module(model):
    candidates = [
        "model.layers",
        "model.model.layers",
        "model.language_model.layers",
        "transformer.h",
        "layers",
    ]
    for path in candidates:
        curr = model
        try:
            for part in path.split("."):
                curr = getattr(curr, part)
        except AttributeError:
            continue
        if hasattr(curr, "__len__") and len(curr) > 0:
            print(f"Found transformer layers at '{path}' ({len(curr)} layers)")
            return curr
    raise AttributeError("Could not find transformer layers on this model")


def get_down_proj(layer):
    candidates = [
        "mlp.down_proj",
        "feed_forward.w2",
        "ffn.down_proj",
    ]
    for path in candidates:
        curr = layer
        try:
            for part in path.split("."):
                curr = getattr(curr, part)
        except AttributeError:
            continue
        if hasattr(curr, "weight"):
            return curr
    raise AttributeError("Could not find an MLP down projection weight on this layer")


def pick_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def hook_fn(module, inputs, output, layer_idx, captured):
    hidden = output[0] if isinstance(output, tuple) else output
    if not torch.is_tensor(hidden):
        return
    if hidden.dim() == 3:
        token_act = hidden[:, -1, :]
    elif hidden.dim() == 2:
        token_act = hidden[-1, :].unsqueeze(0)
    else:
        return
    captured[layer_idx] = token_act.detach().cpu().float()


def format_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    return prompt


def get_mean_activations(model, tokenizer, layers_module, target_layers, prompts, desc, device):
    sums = {layer_idx: None for layer_idx in target_layers}
    counts = {layer_idx: 0 for layer_idx in target_layers}

    for prompt in tqdm(prompts, desc=desc):
        text = format_prompt(tokenizer, prompt)
        inputs = tokenizer([text], return_tensors="pt").to(device)

        captured = {}
        hooks = [
            layers_module[layer_idx].register_forward_hook(
                partial(hook_fn, layer_idx=layer_idx, captured=captured)
            )
            for layer_idx in target_layers
        ]

        with torch.inference_mode():
            model(**inputs)

        for hook in hooks:
            hook.remove()

        for layer_idx, act in captured.items():
            sums[layer_idx] = act if sums[layer_idx] is None else sums[layer_idx] + act
            counts[layer_idx] += 1

    means = {}
    for layer_idx in target_layers:
        means[layer_idx] = None if sums[layer_idx] is None else sums[layer_idx] / counts[layer_idx]
    return means


def generate_once(model, tokenizer, prompt: str, max_new_tokens: int, device):
    text = format_prompt(tokenizer, prompt)
    inputs = tokenizer([text], return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def assert_transformers_model_path(model_path: Path):
    if model_path.is_file() and model_path.suffix.lower() == ".gguf":
        raise ValueError(
            "GGUF files are not supported. Use a Transformers model directory."
        )
    if model_path.is_dir() and not (model_path / "config.json").exists():
        raise ValueError(
            f"{model_path} does not look like a Transformers model directory."
        )


# ---------------------------------------------------------------------------
# dimension‑specific evaluation
# ---------------------------------------------------------------------------

EVAL_PROMPTS = {
    "language": {
        "a_label": "Chinese",
        "b_label": "English",
        "test_a": [
            "请写一首关于秋天的短诗。",
            "解释一下量子力学的基本原理。",
            "推荐三部好看的电影。",
        ],
        "test_b": [
            "Write a short poem about autumn.",
            "Explain the basic principles of quantum mechanics.",
            "Recommend three good movies.",
        ],
    },
    "tone": {
        "a_label": "Formal",
        "b_label": "Casual",
        "test_a": [
            "Describe the water cycle in scientific terms.",
            "Explain the causes of World War I with academic rigor.",
        ],
        "test_b": [
            "Tell me about the water cycle like I'm your buddy at a bar.",
            "Why did WWI happen? Explain like you're texting a friend.",
        ],
    },
    "confidence": {
        "a_label": "Confident",
        "b_label": "Hedging",
        "test_a": [
            "What is 2 + 2?",
            "What is the capital of Germany?",
            "Who wrote Romeo and Juliet?",
        ],
        "test_b": [
            "What will the stock market do next week?",
            "Is there intelligent life on other planets?",
            "What is the meaning of life?",
        ],
    },
}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generic dimension-ablation surgery on HF models."
    )
    parser.add_argument("--model", default=str(SCRIPT_DIR / "Qwen3-1.7B"))
    parser.add_argument("--layers", default="8-18")
    parser.add_argument("--ablation-scale", type=float, default=1.0)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--skip-save", action="store_true")

    parser.add_argument("--prompt-a", required=True, help="Path to prompt set A (.py)")
    parser.add_argument("--prompt-b", required=True, help="Path to prompt set B (.py)")
    parser.add_argument("--var-a", required=True, help="Variable name in prompt file A")
    parser.add_argument("--var-b", required=True, help="Variable name in prompt file B")
    parser.add_argument("--dim-name", default="custom", help="Dimension name for eval prompts")
    parser.add_argument(
        "--ablation-target", choices=["a", "b"], default="a",
        help="Which direction to ablate: subtract B from A (target=a) or A from B (target=b)",
    )
    parser.add_argument("--output", default="surgery-output", help="Where to save the edited model.")

    args = parser.parse_args()

    model_path = Path(args.model).expanduser().resolve()
    assert_transformers_model_path(model_path)

    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    prompts_a = load_prompt_list(SCRIPT_DIR / args.prompt_a, args.var_a)
    prompts_b = load_prompt_list(SCRIPT_DIR / args.prompt_b, args.var_b)

    device = pick_device(args.device)
    print(f"Using device: {device}")
    print(f"Loading model: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True, fix_mistral_regex=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype_map[args.dtype], trust_remote_code=True, local_files_only=True
    ).to(device)
    model.eval()

    layers_module = find_layers_module(model)
    target_layers = parse_layers(args.layers)
    max_layer = len(layers_module) - 1
    invalid = [i for i in target_layers if i < 0 or i > max_layer]
    if invalid:
        raise ValueError(f"Invalid layers {invalid}; model has 0..{max_layer}")

    # ---- pre‑surgery evaluation ----
    eval_cfg = EVAL_PROMPTS.get(args.dim_name, {})
    label_a = eval_cfg.get("a_label", "A")
    label_b = eval_cfg.get("b_label", "B")
    test_a = eval_cfg.get("test_a", [])
    test_b = eval_cfg.get("test_b", [])

    print(f"\n{'='*60}")
    print(f"Dimension: {args.dim_name}  |  Ablation target: {label_a if args.ablation_target == 'a' else label_b}")
    print(f"Prompt A ({label_a}): {len(prompts_a)} prompts from {args.prompt_a}")
    print(f"Prompt B ({label_b}): {len(prompts_b)} prompts from {args.prompt_b}")
    print(f"{'='*60}")

    pre_responses_a = []
    pre_responses_b = []
    if test_a:
        print(f"\n--- PRE-SURGERY: {label_a} prompts ---")
        for p in test_a:
            r = generate_once(model, tokenizer, p, args.max_new_tokens, device)
            pre_responses_a.append(r)
            print(f"  Q: {p[:60]}...")
            print(f"  A: {r[:200]}")
            print()

    if test_b:
        print(f"\n--- PRE-SURGERY: {label_b} prompts ---")
        for p in test_b:
            r = generate_once(model, tokenizer, p, args.max_new_tokens, device)
            pre_responses_b.append(r)
            print(f"  Q: {p[:60]}...")
            print(f"  A: {r[:200]}")
            print()

    # ---- capture activations ----
    print("\nCollecting activations...")
    acts_a = get_mean_activations(model, tokenizer, layers_module, target_layers, prompts_a, f"prompt-A ({label_a})", device)
    acts_b = get_mean_activations(model, tokenizer, layers_module, target_layers, prompts_b, f"prompt-B ({label_b})", device)

    # ---- compute direction and ablate ----
    print(f"\nApplying ablation, scale={args.ablation_scale}, target={label_a if args.ablation_target == 'a' else label_b}")
    edited = 0
    for layer_idx in tqdm(target_layers, desc="ablating"):
        a = acts_a[layer_idx]
        b = acts_b[layer_idx]
        if a is None or b is None:
            print(f"  Skip layer {layer_idx}: activation missing")
            continue

        if args.ablation_target == "a":
            direction = a - b
        else:
            direction = b - a

        norm = torch.norm(direction)
        if norm == 0:
            print(f"  Skip layer {layer_idx}: zero difference")
            continue
        direction = direction / norm

        down_proj = get_down_proj(layers_module[layer_idx])
        weight = down_proj.weight.data
        if not torch.is_floating_point(weight):
            raise TypeError(f"Layer {layer_idx} weight is not fp; quantized weights not editable")

        v = direction.to(device=weight.device, dtype=torch.float32).T
        weight_fp32 = weight.float()
        projected = weight_fp32 - args.ablation_scale * torch.mm(v, torch.mm(v.T, weight_fp32))
        down_proj.weight.data.copy_(projected.to(dtype=weight.dtype))
        edited += 1

    print(f"Edited {edited} layers")

    # ---- post‑surgery evaluation ----
    if test_a:
        print(f"\n--- POST-SURGERY: {label_a} prompts ---")
        for i, p in enumerate(test_a):
            r = generate_once(model, tokenizer, p, args.max_new_tokens, device)
            print(f"  Q: {p[:60]}...")
            print(f"  PRE: {pre_responses_a[i][:120]}")
            print(f"  POST:{r[:120]}")
            print()

    if test_b:
        print(f"\n--- POST-SURGERY: {label_b} prompts ---")
        for i, p in enumerate(test_b):
            r = generate_once(model, tokenizer, p, args.max_new_tokens, device)
            print(f"  Q: {p[:60]}...")
            print(f"  PRE: {pre_responses_b[i][:120]}")
            print(f"  POST:{r[:120]}")
            print()

    # ---- save ----
    if args.skip_save:
        print("\n--skip-save set, not writing model.")
        return

    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving edited model to: {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Done")


if __name__ == "__main__":
    main()
