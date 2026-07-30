import argparse
import torch
import json
import os

import utils
from torch import optim
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--dataset", type=str, default="cyberbench_web_tc")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use (e.g., cuda:0, cuda:1, cpu)")
    parser.add_argument("--n_train", type=int, default=10)
    parser.add_argument("--n_prompt", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--test_batch_size", type=int, default=10)
    parser.add_argument("--loss_fraction", type=float, default=1.0)
    parser.add_argument("--peft_type", type=str, default="ahr")
    parser.add_argument("--truncation", type=int, default=500)
    parser.add_argument("--n_steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--wd", type=float, default=0.0)
    parser.add_argument("--l1_coefficients", type=float, nargs="+", default=[0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05])
    parser.add_argument("--n_seeds", type=int, default=10)
    parser.add_argument("--save_dir", type=str, default="results/sparsity_sweep",
                        help="Output root, relative to the repo root (scripts are run as `python src/...`)")
    return parser.parse_args()

def get_ahr_weights(model):
    """Extract all AHR head-reweighting parameters from the model."""
    weights = {}
    for name, param in model.named_parameters():
        # Matches ".ahr." rather than bare "ahr" so unrelated module names can't collide
        # (params look like "...self_attn.o_proj.ahr.default").
        if ".ahr." in name:
            weights[name] = param.detach().cpu().float().tolist()
    return weights

def train_and_eval(random_seed, args):
    device = args.device
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
    )
    model = model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token

    if args.peft_type != "full_ft":
        peft_config = utils.get_peft_config(args.peft_type, total_steps=args.n_steps)
        model = get_peft_model(model, peft_config)

    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.wd,
    )
    model.train()

    train_data = utils.get_train_data(args.dataset, truncation=args.truncation)
    indices = list(range(args.n_train))
    train_data = train_data.shuffle(seed=random_seed).select(indices[:args.n_train])
    n_prompt = min(len(train_data), args.n_prompt + 1)

    for step in range(args.n_steps):
        batch_prompts = []
        batch_fs_labels = []

        for j in range(args.batch_size):
            indices = torch.randperm(len(train_data))[:n_prompt]
            prompt, label_texts = utils.get_few_shot_prompt(
                train_data.select(indices), dataset_name=args.dataset
            )
            batch_prompts.append(prompt)
            batch_fs_labels.append(label_texts)

        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            truncation=True,
            padding=True,
        ).to(device)

        batch_label_positions = []
        for idx in range(len(batch_prompts)):
            single_input = {
                "input_ids": inputs["input_ids"][idx],
                "attention_mask": inputs["attention_mask"][idx],
            }
            positions = utils.find_label_positions(single_input, batch_fs_labels[idx], tokenizer)
            batch_label_positions.append(positions)

        outputs = model(**inputs)
        loss, acc = utils.calculate_loss_labels(
            inputs, batch_label_positions, outputs["logits"], loss_fraction=args.loss_fraction
        )

        if args.l1_norm_coef > 0.0:
            l1_norm = sum(
                param.abs().sum()
                for param in model.parameters()
                if param.requires_grad
            )
            loss = loss + args.l1_norm_coef * l1_norm

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        del inputs, outputs

    prompt, label_texts = utils.get_few_shot_prompt(
        train_data.select(list(range(args.n_prompt))), args.dataset
    )
    test_prompts, test_labels = utils.get_test_data(
        args.dataset, prompt, truncation=args.truncation
    )

    correct, invalid = utils.test_model(
        model, tokenizer, test_prompts, test_labels,
        n_test=len(test_prompts), device=device,
        dataset_name=args.dataset,
        batch_size=args.test_batch_size,
    )
    head_weights = get_ahr_weights(model)

    del model
    torch.cuda.empty_cache()

    return correct, invalid, head_weights


def run_sweep(l1_coefficients, seeds, args, output_dir):
    results = []

    json.dump({"args": vars(args)}, open(f"{output_dir}/args.json", "w"))  # Save args for reference
    for l1_coef in l1_coefficients:
        args.l1_norm_coef = l1_coef
        print(f"\n=== l1_norm_coef={l1_coef} ===")
        
        for seed in seeds:
            print(f"  seed={seed} ...", flush=True)
            correct, invalid, head_weights = train_and_eval(random_seed=seed, args=args)
            print(f"  acc={correct:.4f}, invalid={invalid:.4f}")

            results.append({
                "l1_norm_coef": l1_coef,
                "seed": seed,
                "test_accuracy": correct,
                "invalid_fraction": invalid,
                "ahr_weights": head_weights,
            })

            # Save incrementally so partial results aren't lost
            with open(f"{output_dir}/results.json", "w") as f:
                json.dump(results, f)

    print(f"\nSweep complete. Results saved to {output_dir}")
    return results


if __name__ == "__main__":
    args = parse_args()
    output_dir = f"{args.save_dir}/{args.dataset}_sweep_results_{args.n_train}"
    os.makedirs(output_dir, exist_ok=True)
    seeds = list(range(args.n_seeds))
    run_sweep(args.l1_coefficients, seeds, args, output_dir=output_dir)