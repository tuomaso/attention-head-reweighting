"""Evaluate a manually specified AHR (attention head reweighting) edit on all datasets.

The weight edit is given as a Python dict with (layer, head) tuple keys and float values.
All unspecified heads default to 0.0 (i.e. no scaling, factor = 1 + 0 = 1).

Example usage:
    python eval_manual_ahr.py \
        --model meta-llama/Llama-3.2-1B \
        --weights '{(5,3): 1.5, (10,7): -0.5}' \
        --output_dir results/manual_ahr
"""

import argparse
import ast
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd
import torch
from peft import get_peft_model
from peft.tuners.ahr.layer import AHRLayer
from transformers import AutoModelForCausalLM, AutoTokenizer, logging

import utils

logging.disable_progress_bar()

ALL_DATASETS = ["ag_news", "emotion", "sst2", "cyberbench_web_tc", "jailbreak", "toxigen"]


def apply_manual_ahr_weights(model, weights: dict[tuple[int, int], float], adapter_name: str = "default"):
    """Set head scaling parameters from a {(layer, head): value} dict.

    All heads that are not present in `weights` are left at their init value (0.0).
    """
    # Build a lookup: layer_index -> {head_index -> value}
    layer_head_map: dict[int, dict[int, float]] = {}
    for (layer_idx, head_idx), value in weights.items():
        layer_head_map.setdefault(layer_idx, {})[head_idx] = value

    assigned_layers = set()
    for name, module in model.named_modules():
        if not isinstance(module, AHRLayer):
            continue
        # Extract layer index from module name (e.g. "...layers.5.self_attn" -> 5)
        m = re.search(r'\.(\d+)\.', name)
        if m is None:
            print(f"  Warning: could not parse layer index from '{name}', skipping.")
            continue
        layer_idx = int(m.group(1))

        if layer_idx in layer_head_map and adapter_name in module.ahr:
            param = module.ahr[adapter_name]
            with torch.no_grad():
                for head_idx, value in layer_head_map[layer_idx].items():
                    if head_idx >= param.shape[0]:
                        print(f"  Warning: head {head_idx} out of range for layer {layer_idx} "
                              f"(num_heads={param.shape[0]}), skipping.")
                        continue
                    param[head_idx] = value
            assigned_layers.add(layer_idx)

    missing = set(layer_head_map.keys()) - assigned_layers
    if missing:
        print(f"  Warning: no AHRLayer found for layer indices: {sorted(missing)}")


def parse_weights(weights_str: str) -> dict[tuple[int, int], float]:
    """Parse a Python dict literal like '{(5,3): 1.5, (10,7): -0.5}' into {(layer, head): value}."""
    raw = ast.literal_eval(weights_str)
    if not isinstance(raw, dict):
        raise ValueError("weights must be a dict literal, e.g. '{(5,3): 1.5}'")
    result = {}
    for key, value in raw.items():
        if not (isinstance(key, tuple) and len(key) == 2):
            raise ValueError(f"Expected (layer, head) tuple key, got: {key!r}")
        layer_idx, head_idx = int(key[0]), int(key[1])
        result[(layer_idx, head_idx)] = float(value)
    return result


def eval_manual_ahr(weights: dict[tuple[int, int], float], args, eval_datasets: list[str], random_seed: int):
    device = args.device
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        token=os.environ['HUGGINGFACE_TOKEN'],
    )
    model = model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, token=os.environ['HUGGINGFACE_TOKEN'])
    tokenizer.pad_token = tokenizer.eos_token

    peft_config = utils.get_peft_config("ahr")
    model = get_peft_model(model, peft_config)

    print("Applying manual AHR weights:")
    for (layer_idx, head_idx), value in sorted(weights.items()):
        print(f"  layer {layer_idx}, head {head_idx}: {value:+.4f}")
    apply_manual_ahr_weights(model, weights)

    model.eval()

    results = {}
    for eval_dataset in eval_datasets:
        eval_train_data = utils.get_train_data(eval_dataset, truncation=args.truncation)
        eval_train_data = eval_train_data.shuffle(seed=random_seed).select(list(range(args.n_prompt)))
        prompt, _ = utils.get_few_shot_prompt(eval_train_data, eval_dataset)

        test_prompts, test_labels = utils.get_test_data(eval_dataset, prompt, truncation=args.truncation)

        correct, invalid = utils.test_model(
            model, tokenizer, test_prompts, test_labels,
            n_test=len(test_prompts), device=device,
            dataset_name=eval_dataset,
            batch_size=args.test_batch_size,
        )
        results[eval_dataset] = {"accuracy": correct, "invalid": invalid}
        print(f"  {eval_dataset}: {correct * 100:.2f}% (invalid: {invalid * 100:.2f}%)")

    del model, tokenizer
    torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a manually specified AHR weight edit on all datasets."
    )
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--n_prompt", type=int, default=10,
                        help="Number of few-shot examples to use for each eval dataset.")
    parser.add_argument("--test_batch_size", type=int, default=10)
    parser.add_argument("--truncation", type=int, default=500)
    parser.add_argument("--n_seeds", type=int, default=10,
                        help="Number of random seeds (shuffles of the few-shot prompt examples).")
    parser.add_argument(
        "--weights", type=str, required=True,
        help='JSON dict mapping "layer,head" to float value, e.g. \'{"5,3": 1.5, "10,7": -0.5}\'. '
             'Can also be a path to a JSON file.'
    )
    parser.add_argument(
        "--eval_datasets", type=str, nargs="+", default=None,
        help="Datasets to evaluate on. Defaults to all datasets."
    )
    parser.add_argument("--output_dir", type=str, default="results/manual_ahr",
                        help="Directory to save results.")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Subfolder name for this run. Defaults to auto-generated from model and weights.")

    args = parser.parse_args()

    # Parse weights - accept either inline JSON or a file path
    if os.path.isfile(args.weights):
        with open(args.weights) as f:
            weights_raw = json.load(f)
        weights_str = json.dumps(weights_raw)
    else:
        weights_str = args.weights
    weights = parse_weights(weights_str)

    eval_datasets = args.eval_datasets if args.eval_datasets is not None else ALL_DATASETS

    clean_model_name = args.model.split('/')[-1].replace('.', '_')
    weights_hash = hashlib.md5(
        json.dumps(sorted((f"{layer},{head}", v) for (layer, head), v in weights.items())).encode()
    ).hexdigest()[:8]
    run_name = args.run_name or f"manual_ahr_{clean_model_name}_{weights_hash}"
    output_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    with open(os.path.join(output_dir, "weights.json"), "w") as f:
        json.dump({f"{l},{h}": v for (l, h), v in weights.items()}, f, indent=2)

    print(f"Model:           {args.model}")
    print(f"Eval datasets:   {eval_datasets}")
    print(f"Seeds:           {args.n_seeds}")
    print(f"Output dir:      {output_dir}")

    all_accuracies = {d: [] for d in eval_datasets}
    seed_rows = []

    for seed in range(args.n_seeds):
        print(f"\n=== Seed {seed} ===")
        torch.manual_seed(seed)
        eval_results = eval_manual_ahr(weights, args, eval_datasets, random_seed=seed)

        row_dict = {"Seed": seed}
        for d in eval_datasets:
            all_accuracies[d].append(eval_results[d]["accuracy"])
            row_dict[f"{d} Accuracy"] = eval_results[d]["accuracy"]
            row_dict[f"{d} Invalid"] = eval_results[d]["invalid"]
        seed_rows.append(row_dict)

    summary = {"Seed": "Average"}
    print(f"\n=== Summary ===")
    for d in eval_datasets:
        accs = all_accuracies[d]
        mean_acc = np.mean(accs) * 100
        se_acc = np.std(accs) * 100 / len(accs) ** 0.5
        summary[f"{d} Accuracy"] = f"{mean_acc:.2f}% +- {se_acc:.2f}%"
        summary[f"{d} Invalid"] = np.mean([r[f"{d} Invalid"] for r in seed_rows])
        print(f"  {d}: {mean_acc:.2f}% +- {se_acc:.2f}%")

    seed_rows.append(summary)
    df = pd.DataFrame(seed_rows)
    df.to_csv(os.path.join(output_dir, "results.csv"), index=False)
    print(f"\nResults saved to {output_dir}/results.csv")


if __name__ == "__main__":
    main()
