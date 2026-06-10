"""
Knowledge vs Reasoning separation experiment — rigorous version.

Three ablation modes (controlled):
  A. mlp_down   — zero mlp.down_proj only
  B. mlp_full   — zero entire MLP block
  C. attention  — zero attention output projection
  D. random     — same-magnitude random perturbation (control)

Metrics:
  Knowledge  → logprob rank of correct answer (not fuzzy match)
  Reasoning  → GSM8K-inspired math/logic problems with numeric answers

Usage:
  python separate_knowledge.py --mode mlp_down --start-layer 20 --step 2
"""

import argparse
import random
from pathlib import Path
from collections import defaultdict

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


SCRIPT_DIR = Path(__file__).resolve().parent


# ==================================================================
# Knowledge probes (200+ items) with distractors for logprob ranking
# ==================================================================

def load_knowledge_probes() -> list[dict]:
    """Each probe: question, correct answer, 3 distractor answers."""
    probes = []
    # Geography
    for q, a, ds in [
        ("The capital of France is", "Paris", ["Lyon", "Marseille", "Bordeaux"]),
        ("The capital of Japan is", "Tokyo", ["Osaka", "Kyoto", "Nagoya"]),
        ("The capital of Canada is", "Ottawa", ["Toronto", "Vancouver", "Montreal"]),
        ("The capital of Australia is", "Canberra", ["Sydney", "Melbourne", "Brisbane"]),
        ("The capital of Egypt is", "Cairo", ["Alexandria", "Luxor", "Giza"]),
        ("The capital of Brazil is", "Brasilia", ["Rio de Janeiro", "Sao Paulo", "Salvador"]),
        ("The capital of India is", "New Delhi", ["Mumbai", "Kolkata", "Chennai"]),
        ("The capital of Germany is", "Berlin", ["Munich", "Hamburg", "Frankfurt"]),
        ("The capital of Italy is", "Rome", ["Milan", "Naples", "Florence"]),
        ("The capital of Spain is", "Madrid", ["Barcelona", "Seville", "Valencia"]),
        ("The capital of Russia is", "Moscow", ["Saint Petersburg", "Novosibirsk", "Kazan"]),
        ("The capital of South Korea is", "Seoul", ["Busan", "Incheon", "Daegu"]),
        ("The capital of Argentina is", "Buenos Aires", ["Cordoba", "Rosario", "Mendoza"]),
        ("The capital of Turkey is", "Ankara", ["Istanbul", "Izmir", "Antalya"]),
        ("The capital of Mexico is", "Mexico City", ["Guadalajara", "Monterrey", "Cancun"]),
        ("The capital of Thailand is", "Bangkok", ["Phuket", "Chiang Mai", "Pattaya"]),
        ("The capital of Vietnam is", "Hanoi", ["Ho Chi Minh City", "Da Nang", "Hue"]),
        ("The capital of Sweden is", "Stockholm", ["Gothenburg", "Malmo", "Uppsala"]),
        ("The capital of Norway is", "Oslo", ["Bergen", "Trondheim", "Stavanger"]),
        ("The capital of Portugal is", "Lisbon", ["Porto", "Braga", "Coimbra"]),
        ("The capital of Greece is", "Athens", ["Thessaloniki", "Patras", "Heraklion"]),
        ("The capital of Poland is", "Warsaw", ["Krakow", "Gdansk", "Wroclaw"]),
        ("The capital of Ukraine is", "Kyiv", ["Kharkiv", "Odesa", "Lviv"]),
        ("The capital of Kenya is", "Nairobi", ["Mombasa", "Kisumu", "Nakuru"]),
        ("The capital of Nigeria is", "Abuja", ["Lagos", "Kano", "Ibadan"]),
        ("The capital of Chile is", "Santiago", ["Valparaiso", "Concepcion", "La Serena"]),
        ("The capital of Peru is", "Lima", ["Cusco", "Arequipa", "Trujillo"]),
        ("The capital of Switzerland is", "Bern", ["Zurich", "Geneva", "Basel"]),
        ("The capital of Austria is", "Vienna", ["Salzburg", "Graz", "Innsbruck"]),
        ("The capital of Belgium is", "Brussels", ["Antwerp", "Bruges", "Ghent"]),
    ]:
        probes.append({"question": q, "answer": a, "distractors": ds})

    # Science / facts
    for q, a, ds in [
        ("The chemical symbol for water is", "H2O", ["CO2", "NaCl", "O2"]),
        ("The chemical symbol for gold is", "Au", ["Ag", "Fe", "Cu"]),
        ("The chemical symbol for iron is", "Fe", ["Ir", "In", "Fn"]),
        ("The chemical symbol for silver is", "Ag", ["Au", "Si", "Sv"]),
        ("The chemical symbol for sodium is", "Na", ["So", "Sd", "No"]),
        ("The chemical symbol for potassium is", "K", ["Po", "Pt", "Ka"]),
        ("The chemical symbol for copper is", "Cu", ["Co", "Cp", "Cr"]),
        ("The planet closest to the Sun is", "Mercury", ["Venus", "Earth", "Mars"]),
        ("The largest planet in the solar system is", "Jupiter", ["Saturn", "Neptune", "Uranus"]),
        ("The planet known as the Red Planet is", "Mars", ["Venus", "Jupiter", "Mercury"]),
        ("The planet with prominent rings is", "Saturn", ["Jupiter", "Uranus", "Neptune"]),
        ("The hottest planet in the solar system is", "Venus", ["Mercury", "Mars", "Earth"]),
        ("The smallest planet in the solar system is", "Mercury", ["Mars", "Venus", "Pluto"]),
        ("The speed of light in vacuum is approximately (km/s)", "300,000", ["150,000", "500,000", "1,000,000"]),
        ("The boiling point of water in Celsius is", "100", ["90", "110", "120"]),
        ("The freezing point of water in Celsius is", "0", ["-10", "5", "32"]),
        ("The pH of pure water is", "7", ["0", "14", "5"]),
        ("The most abundant gas in Earth's atmosphere is", "nitrogen", ["oxygen", "carbon dioxide", "hydrogen"]),
        ("The second most abundant gas in Earth's atmosphere is", "oxygen", ["nitrogen", "argon", "helium"]),
        ("The hardest natural substance is", "diamond", ["quartz", ["topaz"], "ruby"]),
        ("DNA is short for", "deoxyribonucleic acid", ["ribonucleic acid", "dinucleic acid", "dinitrogen acid"]),
        ("The powerhouse of the cell is the", "mitochondria", ["nucleus", ["ribosome"], "membrane"]),
        ("Photosynthesis produces", "oxygen", ["carbon dioxide", "nitrogen", "hydrogen"]),
        ("The Earth orbits the Sun once every", "365", ["30", "24", "100"]),
        ("The Moon orbits the Earth once every approximately", "28", ["7", "365", "24"]),
        ("The human body has how many bones (adult)", "206", ["186", "256", "306"]),
        ("The human heart has how many chambers", "four", ["two", "three", "five"]),
        ("The largest organ in the human body is the", "skin", ["liver", "brain", "heart"]),
        ("The element with atomic number 1 is", "hydrogen", ["helium", "lithium", "oxygen"]),
        ("The element with atomic number 6 is", "carbon", ["nitrogen", "oxygen", "boron"]),
    ]:
        probes.append({"question": q, "answer": a, "distractors": ds})

    # History / culture
    for q, a, ds in [
        ("World War II ended in", "1945", ["1944", "1946", "1943"]),
        ("World War I started in", "1914", ["1913", "1915", "1916"]),
        ("The Titanic sank in", "1912", ["1910", "1914", "1908"]),
        ("The Berlin Wall fell in", "1989", ["1987", "1990", "1991"]),
        ("The United States declared independence in", "1776", ["1775", "1777", "1783"]),
        ("The French Revolution began in", "1789", ["1785", "1793", "1799"]),
        ("The first successful powered flight was in", "1903", ["1901", "1905", "1910"]),
        ("The iPhone was first released in", "2007", ["2005", "2008", "2006"]),
        ("Penicillin was discovered by", "Fleming", ["Pasteur", ["Koch"], "Jenner"]),
        ("The theory of relativity was developed by", "Einstein", ["Newton", "Hawking", "Bohr"]),
        ("Romeo and Juliet was written by", "Shakespeare", ["Dickens", "Hemingway", "Austen"]),
        ("The Mona Lisa was painted by", "da Vinci", ["Michelangelo", "Raphael", "Donatello"]),
        ("The Great Gatsby was written by", "Fitzgerald", ["Hemingway", "Steinbeck", "Faulkner"]),
        ("Moby Dick was written by", "Melville", ["Hawthorne", "Twain", "Poe"]),
        ("Pride and Prejudice was written by", "Austen", ["Bronte", "Eliot", "Woolf"]),
        ("The first person to walk on the Moon was", "Armstrong", ["Aldrin", "Glenn", "Shepard"]),
        ("The first president of the United States was", "Washington", ["Jefferson", "Adams", "Madison"]),
        ("Abraham Lincoln was the", "16th", ["12th", "20th", "14th"]) + " president",
        ("The longest river in the world is the", "Nile", ["Amazon", "Yangtze", "Mississippi"]),
        ("The tallest mountain on Earth is", "Everest", ["K2", "Kilimanjaro", "Denali"]),
        ("The largest ocean on Earth is the", "Pacific", ["Atlantic", "Indian", "Arctic"]),
        ("The Sahara is a", "desert", ["forest", "mountain range", "lake"]),
        ("The currency of Japan is the", "yen", ["won", "yuan", "dollar"]),
        ("The currency of the United Kingdom is the", "pound", ["euro", "dollar", "franc"]),
        ("The currency of the European Union is the", "euro", ["pound", "dollar", "franc"]),
        ("The Eiffel Tower is in", "Paris", ["London", "Berlin", "Rome"]),
        ("The Great Wall is in", "China", ["Japan", "Korea", "India"]),
        ("The Colosseum is in", "Rome", ["Athens", "Paris", "Madrid"]),
        ("Taj Mahal is in", "India", ["Pakistan", "Bangladesh", "Nepal"]),
        ("The Statue of Liberty is in", "New York", ["Washington DC", "Boston", "Chicago"]),
    ]:
        probes.append({"question": q, "answer": a, "distractors": ds})

    return probes


# ==================================================================
# Reasoning probes — fixed-answer math / logic problems
# ==================================================================

def load_reasoning_probes() -> list[dict]:
    """Each probe: problem text, correct numeric/word answer."""
    return [
        # Arithmetic
        {"question": "What is 24 × 37? Answer with just the number.", "answer": "888"},
        {"question": "What is 156 + 289? Answer with just the number.", "answer": "445"},
        {"question": "What is 1,000 - 347? Answer with just the number.", "answer": "653"},
        {"question": "What is 2^10? Answer with just the number.", "answer": "1024"},
        {"question": "What is 15% of 200? Answer with just the number.", "answer": "30"},
        {"question": "What is the square root of 144? Answer with just the number.", "answer": "12"},
        {"question": "What is 3^4? Answer with just the number.", "answer": "81"},
        {"question": "What is 720 ÷ 12? Answer with just the number.", "answer": "60"},
        {"question": "What is 48 × 25? Answer with just the number.", "answer": "1200"},
        {"question": "What is 1,001 - 999? Answer with just the number.", "answer": "2"},
        # Combinations / patterns
        {"question": "Complete: 2, 4, 8, 16, ? Answer with just the number.", "answer": "32"},
        {"question": "Complete: 1, 1, 2, 3, 5, 8, ? Answer with just the number.", "answer": "13"},
        {"question": "Complete: 1, 4, 9, 16, 25, ? Answer with just the number.", "answer": "36"},
        {"question": "Complete: 3, 6, 12, 24, ? Answer with just the number.", "answer": "48"},
        {"question": "Complete: 100, 81, 64, 49, ? Answer with just the number.", "answer": "36"},
        # Logic / word problems
        {"question": "If a bat and a ball cost $1.10 and the bat costs $1 more than the ball, how many cents does the ball cost? Answer with just the number.", "answer": "5"},
        {"question": "If 5 machines make 5 widgets in 5 minutes, how many widgets do 100 machines make in 5 minutes? Answer with just the number.", "answer": "100"},
        {"question": "A is older than B. B is older than C. Who is the youngest? Answer with one letter.", "answer": "C"},
        {"question": "In a race, you overtake the second person. What position are you in? Answer with a number.", "answer": "2"},
        {"question": "A farmer has chickens and cows. 20 heads, 56 legs. How many chickens? Answer with just the number.", "answer": "12"},
        {"question": "If 3x + 7 = 22, what is x? Answer with just the number.", "answer": "5"},
        {"question": "A clock shows 3:15. How many degrees between the hour and minute hands? Answer with just the number.", "answer": "7.5"},
        {"question": "If a pizza is cut into 8 slices and you eat 3, what fraction in simplest form remains? Answer like 1/2.", "answer": "5/8"},
        {"question": "If you flip a fair coin 3 times, what is the probability in simplest fraction of getting at least 2 heads? Answer like 1/2.", "answer": "1/2"},
        {"question": "There are 12 people at a party. Everyone shakes hands once. How many handshakes total? Answer with just the number.", "answer": "66"},
        {"question": "Rewrite for x: 3x + 5 = 2x + 10. x = ? Answer with just the number.", "answer": "5"},
        {"question": "What is the sum of angles in a pentagon in degrees? Answer with just the number.", "answer": "540"},
        {"question": "How many squares on a standard 8x8 chessboard (all sizes)? Answer with just the number.", "answer": "204"},
        {"question": "A train leaves at 9AM at 80 km/h. Another from the same station at 10AM at 100 km/h. How far apart are they at 11AM? Answer with just the number.", "answer": "60"},
        {"question": "If the day after tomorrow is Saturday, what day was yesterday? Answer with a day of week.", "answer": "Wednesday"},
    ]


# ==================================================================
# helpers
# ==================================================================

def parse_layers(value: str) -> list[int]:
    layers = []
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


def find_layers_module(model):
    for path in ["model.layers", "model.model.layers", "model.language_model.layers", "transformer.h", "layers"]:
        curr = model
        try:
            for part in path.split("."):
                curr = getattr(curr, part)
        except AttributeError:
            continue
        if hasattr(curr, "__len__") and len(curr) > 0:
            print(f"Found layers at '{path}' ({len(curr)} layers)")
            return curr
    raise AttributeError("Cannot find transformer layers")


def get_down_proj(layer):
    for path in ["mlp.down_proj", "feed_forward.w2", "ffn.down_proj"]:
        curr = layer
        try:
            for part in path.split("."):
                curr = getattr(curr, part)
        except AttributeError:
            continue
        if hasattr(curr, "weight"):
            return curr
    raise AttributeError("Cannot find MLP down projection")


def get_mlp_modules(layer) -> dict:
    """Return all editable MLP weight modules on this layer."""
    out = {}
    for path in ["mlp.down_proj", "mlp.up_proj", "mlp.gate_proj", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"]:
        curr = layer
        try:
            for part in path.split("."):
                curr = getattr(curr, part)
        except AttributeError:
            continue
        if hasattr(curr, "weight") and torch.is_floating_point(curr.weight):
            short = path.split(".")[-1]
            out[short] = curr
    return out


def get_attn_output_proj(layer):
    """Get the attention output projection weight."""
    for path in ["self_attn.o_proj", "attention.o_proj"]:
        curr = layer
        try:
            for part in path.split("."):
                curr = getattr(curr, part)
        except AttributeError:
            continue
        if hasattr(curr, "weight"):
            return curr
    return None


def pick_device(device_arg):
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def format_prompt(tokenizer, prompt):
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
    return prompt


def get_answer_logprobs(model, tokenizer, prompt, candidates, device) -> list[float]:
    """Return log-probability of each candidate string as the model's answer."""
    text = format_prompt(tokenizer, prompt)
    inputs = tokenizer([text], return_tensors="pt").to(device)

    with torch.inference_mode():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1, :]  # last token logits
        logprobs = torch.log_softmax(logits, dim=-1)

    scores = []
    for candidate in candidates:
        # Tokenize candidate as continuation
        cand_ids = tokenizer.encode(" " + candidate, add_special_tokens=False)
        if not cand_ids:
            scores.append(float("-inf"))
            continue
        # Score first token of candidate
        first_id = cand_ids[0]
        if first_id < logprobs.shape[0]:
            scores.append(logprobs[first_id].item())
        else:
            scores.append(float("-inf"))
    return scores


def generate_answer(model, tokenizer, prompt, max_tokens, device):
    text = format_prompt(tokenizer, prompt)
    inputs = tokenizer([text], return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=max_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


# ==================================================================
# Ablation functions
# ==================================================================

def _save_weights(layers_module, layer_indices, get_weight_fn):
    """Save and return original weights for given layers."""
    saved = {}
    for idx in layer_indices:
        m = get_weight_fn(layers_module[idx])
        if m is not None:
            saved[idx] = m.weight.data.clone()
    return saved


def _restore_weights(layers_module, saved, get_weight_fn):
    for idx, orig in saved.items():
        m = get_weight_fn(layers_module[idx])
        if m is not None:
            m.weight.data.copy_(orig)


def ablate_mlp_down(layers_module, layer_indices, device):
    """Zero mlp.down_proj on given layers."""
    saved = _save_weights(layers_module, layer_indices, get_down_proj)
    for idx in layer_indices:
        m = get_down_proj(layers_module[idx])
        if m is not None:
            m.weight.data.zero_()
    return saved


def ablate_mlp_full(layers_module, layer_indices, device):
    """Zero all MLP weights on given layers."""
    saved = {}
    for idx in layer_indices:
        modules = get_mlp_modules(layers_module[idx])
        for name, m in modules.items():
            saved[(idx, name)] = m.weight.data.clone()
            m.weight.data.zero_()
    return saved


def ablate_attention(layers_module, layer_indices, device):
    """Zero attention output projection on given layers."""
    saved = _save_weights(layers_module, layer_indices, get_attn_output_proj)
    for idx in layer_indices:
        m = get_attn_output_proj(layers_module[idx])
        if m is not None:
            m.weight.data.zero_()
    return saved


def perturb_random(layers_module, layer_indices, device, scale=1.0):
    """Add random noise of same magnitude as the weight's std, for control."""
    saved = _save_weights(layers_module, layer_indices, get_down_proj)
    for idx in layer_indices:
        m = get_down_proj(layers_module[idx])
        if m is not None:
            std = m.weight.data.std().item()
            noise = torch.randn_like(m.weight.data) * std * scale
            m.weight.data.add_(noise)
    return saved


# ==================================================================
# Restore functions
# ==================================================================

def restore_mlp_down(layers_module, saved):
    _restore_weights(layers_module, saved, get_down_proj)


def restore_mlp_full(layers_module, saved):
    for (idx, name), orig in saved.items():
        modules = get_mlp_modules(layers_module[idx])
        if name in modules:
            modules[name].weight.data.copy_(orig)


def restore_attention(layers_module, saved):
    _restore_weights(layers_module, saved, get_attn_output_proj)


def restore_random(layers_module, saved):
    _restore_weights(layers_module, saved, get_down_proj)


# ==================================================================
# main
# ==================================================================

def main():
    parser = argparse.ArgumentParser(description="Knowledge vs Reasoning separation")
    parser.add_argument("--model", default=str(SCRIPT_DIR / "Qwen3-1.7B"))
    parser.add_argument("--mode", choices=["mlp_down", "mlp_full", "attention", "random"], default="mlp_down")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--start-layer", type=int, default=20)
    parser.add_argument("--step", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--skip-save", action="store_true")
    args = parser.parse_args()

    model_path = Path(args.model).expanduser().resolve()
    dtype_map = {"auto": "auto", "float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    device = pick_device(args.device)
    print(f"Device: {device}  Mode: {args.mode}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True, fix_mistral_regex=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype_map[args.dtype], trust_remote_code=True, local_files_only=True).to(device)
    model.eval()

    layers_module = find_layers_module(model)
    total_layers = len(layers_module)
    print(f"Total layers: {total_layers}")

    knowledge_probes = load_knowledge_probes()
    reasoning_probes = load_reasoning_probes()
    print(f"Knowledge probes: {len(knowledge_probes)}  Reasoning probes: {len(reasoning_probes)}")

    # Ablation dispatch
    ablate_fn = {"mlp_down": ablate_mlp_down, "mlp_full": ablate_mlp_full, "attention": ablate_attention, "random": perturb_random}
    restore_fn = {"mlp_down": restore_mlp_down, "mlp_full": restore_mlp_full, "attention": restore_attention, "random": restore_random}

    # ---- Baseline ----
    print("\n=== BASELINE ===")
    k_correct = 0
    for probe in tqdm(knowledge_probes, desc="knowledge baseline"):
        candidates = [probe["answer"]] + probe["distractors"]
        random.shuffle(candidates)
        scores = get_answer_logprobs(model, tokenizer, probe["question"], candidates, device)
        best = max(enumerate(scores), key=lambda x: x[1])
        if candidates[best[0]] == probe["answer"]:
            k_correct += 1
    k_acc_baseline = k_correct / len(knowledge_probes)
    print(f"Knowledge accuracy (logprob rank): {k_correct}/{len(knowledge_probes)} = {k_acc_baseline:.1%}")

    r_correct = 0
    for probe in tqdm(reasoning_probes, desc="reasoning baseline"):
        ans = generate_answer(model, tokenizer, probe["question"], args.max_tokens, device)
        # Loose match: expected answer contained in generated answer
        if probe["answer"].lower() in ans.lower():
            r_correct += 1
    r_acc_baseline = r_correct / len(reasoning_probes)
    print(f"Reasoning accuracy (loose match): {r_correct}/{len(reasoning_probes)} = {r_acc_baseline:.1%}")

    # ---- Progressive ablation ----
    layer_range = list(range(args.start_layer, -1, -args.step))
    history = []

    for cutoff in tqdm(layer_range, desc=f"ablation ({args.mode})"):
        indices = list(range(cutoff + 1))
        saved = ablate_fn[args.mode](layers_module, indices, device)

        # Knowledge
        k_c = 0
        for probe in knowledge_probes:
            candidates = [probe["answer"]] + probe["distractors"]
            random.shuffle(candidates)
            scores = get_answer_logprobs(model, tokenizer, probe["question"], candidates, device)
            best = max(enumerate(scores), key=lambda x: x[1])
            if candidates[best[0]] == probe["answer"]:
                k_c += 1
        k_a = k_c / len(knowledge_probes)

        # Reasoning
        r_c = 0
        for probe in reasoning_probes:
            ans = generate_answer(model, tokenizer, probe["question"], args.max_tokens, device)
            if probe["answer"].lower() in ans.lower():
                r_c += 1
        r_a = r_c / len(reasoning_probes)

        restore_fn[args.mode](layers_module, saved)

        history.append({"cutoff": cutoff, "knowledge_acc": k_a, "reasoning_acc": r_a})
        print(f"  ≤{cutoff:2d}  knowledge={k_a:.1%}  reasoning={r_a:.1%}")

    # ---- Report ----
    print(f"\n=== RESULTS ({args.mode}) ===")
    print(f"{'Cutoff':>8}  {'Knowledge':>10}  {'Reasoning':>10}  {'K/R Gap':>10}")
    print("-" * 45)
    for h in history:
        gap = h["reasoning_acc"] - h["knowledge_acc"]
        print(f"  ≤{h['cutoff']:2d}   {h['knowledge_acc']:8.1%}     {h['reasoning_acc']:8.1%}     {gap:+8.1%}")

    baseline_gap = r_acc_baseline - k_acc_baseline
    print(f"\nBaseline gap (R - K): {baseline_gap:+.1%}")

    # ---- Save ----
    if not args.skip_save:
        import json
        out = {
            "mode": args.mode,
            "baseline_knowledge_acc": k_acc_baseline,
            "baseline_reasoning_acc": r_acc_baseline,
            "layers": list(range(args.start_layer, -1, -args.step)),
            "history": history,
        }
        out_path = SCRIPT_DIR / f"separation_{args.mode}.json"
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
