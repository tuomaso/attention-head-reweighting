import argparse
import os
import json
import numpy as np
import torch
import pandas as pd

import utils
from torch import optim
from transformers import AutoModelForCausalLM, AutoTokenizer, logging
from peft import get_peft_model

logging.disable_progress_bar()

ALL_DATASETS = ["ag_news", "emotion", "sst2", "cyberbench_web_tc", "jailbreak", "toxigen"]


def find_results_folder(save_dir, args):
    """Find the results folder in save_dir that matches the current args (same logic as train_crossval_peft.py)."""
    for folder in os.listdir(save_dir):
        folder_path = os.path.join(save_dir, folder)
        try:
            saved_args = json.load(open(os.path.join(folder_path, "args.json"), "r"))
        except (FileNotFoundError, json.JSONDecodeError, NotADirectoryError):
            continue
        same_args = True
        for key in ["model", "dataset", "n_train", "peft_type", "regularization",
                     "criterion", "loss_fraction", "truncation"]:
            value = getattr(args, key)
            if key not in saved_args:
                # Old results didn't have regularization arg, defaulted to l2
                if key == "regularization" and value == "l2":
                    continue
                same_args = False
                break
            elif str(value).lower() != str(saved_args[key]).lower():
                same_args = False
                break
        if same_args:
            return folder_path
    return None


def train_and_eval_transfer(random_seed, lr, wd, l1_norm_coef, n_steps, args, eval_datasets):
    """Train on args.dataset with given hyperparams, then evaluate on each of eval_datasets."""
    device = args.device
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        token=os.environ['HUGGINGFACE_TOKEN'],
    )
    model = model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, token=os.environ['HUGGINGFACE_TOKEN'])
    tokenizer.pad_token = tokenizer.eos_token

    if args.peft_type != "full_ft":
        peft_config = utils.get_peft_config(args.peft_type, total_steps=n_steps)
        model = get_peft_model(model, peft_config)

    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    model.train()

    # Load and shuffle training data with the same seed as the original sweep
    train_data = utils.get_train_data(args.dataset, truncation=args.truncation)
    train_data = train_data.shuffle(seed=random_seed).select(list(range(args.n_train)))
    if args.n_prompt == 1:
        n_prompt = 1
    else:
        n_prompt = min(len(train_data), args.n_prompt + 1)

    for step in range(n_steps):
        batch_prompts = []
        batch_fs_labels = []
        batch_label_positions = []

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

        for idx in range(len(batch_prompts)):
            single_input = {
                "input_ids": inputs["input_ids"][idx],
                "attention_mask": inputs["attention_mask"][idx]
            }
            positions = utils.find_label_positions(single_input, batch_fs_labels[idx], tokenizer)
            batch_label_positions.append(positions)

        outputs = model(**inputs)
        loss, acc = utils.calculate_loss_labels(
            inputs, batch_label_positions, outputs["logits"], loss_fraction=args.loss_fraction
        )

        if l1_norm_coef > 0.0:
            l1_norm_val = 0.0
            for name, param in model.named_parameters():
                if param.requires_grad:
                    l1_norm_val += torch.sum(param.abs())
            loss += l1_norm_coef * l1_norm_val

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        del inputs, outputs

    # Evaluate on each target dataset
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
            batch_size=args.test_batch_size
        )
        results[eval_dataset] = {"accuracy": correct, "invalid": invalid}
        print(f"  {eval_dataset}: {correct*100:.2f}% (invalid: {invalid*100:.2f}%)")

    del model, optimizer, tokenizer
    torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Load best hyperparams from a sweep result folder, retrain, and evaluate on other datasets."
    )
    # Must match the args used in train_crossval_peft.py to find the right results folder
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--dataset", type=str, default="emotion", help="Source training dataset")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--n_train", type=int, default=10)
    parser.add_argument("--n_prompt", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--test_batch_size", type=int, default=10)
    parser.add_argument("--regularization", type=str, default="l2")
    parser.add_argument("--criterion", type=str, default="loss")
    parser.add_argument("--loss_fraction", type=float, default=1.0)
    parser.add_argument("--n_seeds", type=int, default=10)
    parser.add_argument("--peft_type", type=str, default="ahr")
    parser.add_argument("--truncation", type=int, default=500)
    # Where to find sweep results
    parser.add_argument("--save_dir", type=str, default="results/ic_ft",
                        help="Directory containing the original sweep results (to find best hyperparams)")
    # Where to write transfer eval results
    parser.add_argument("--output_dir", type=str, default="results/transfer_eval",
                        help="Directory to save transfer evaluation results")
    # Override which datasets to evaluate on (defaults to all except source)
    parser.add_argument("--eval_datasets", type=str, nargs="+", default=None,
                        help="Datasets to evaluate on. Defaults to all datasets except --dataset.")

    args = parser.parse_args()

    # Find matching results folder
    results_folder = find_results_folder(args.save_dir, args)
    if results_folder is None:
        raise ValueError(
            f"No matching results folder found in {args.save_dir}.\n"
            "Make sure --save_dir, --model, --dataset, --n_train, --peft_type, etc. match the sweep run."
        )
    print(f"Found results folder: {results_folder}")

    # Read per-seed best hyperparameters, drop the Average row
    results_csv = pd.read_csv(os.path.join(results_folder, "results.csv"))
    results_csv = results_csv[results_csv["Seed"] != "Average"].copy()
    results_csv["Seed"] = results_csv["Seed"].astype(int)

    # Determine which datasets to evaluate on
    if args.eval_datasets is None:
        eval_datasets = [d for d in ALL_DATASETS if d != args.dataset]
    else:
        eval_datasets = args.eval_datasets

    print(f"Training on:   {args.dataset}")
    print(f"Evaluating on: {eval_datasets}")

    # Build output directory
    clean_model_name = args.model.split('/')[-1].replace('.', '_')
    folder_name = f"transfer_{args.peft_type}_{args.dataset}_{args.n_train}_{clean_model_name}"
    output_dir = os.path.join(args.output_dir, folder_name)
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    all_accuracies = {d: [] for d in eval_datasets}
    seed_rows = []

    for _, row in results_csv.iterrows():
        seed = int(row["Seed"])
        lr = float(row["Best Learning Rate"])
        wd = float(row["Best Weight Decay"])
        l1_coef = float(row["Best L1 coef"])
        n_steps = int(row["Best Training Steps"])

        print(f"\nSeed {seed}: lr={lr}, wd={wd}, l1={l1_coef}, steps={n_steps}")
        torch.manual_seed(seed)

        eval_results = train_and_eval_transfer(seed, lr, wd, l1_coef, n_steps, args, eval_datasets)

        row_dict = {"Seed": seed, "Source Train Accuracy": row["Test Accuracy"],
                    "Best LR": lr, "Best WD": wd, "Best L1": l1_coef, "Best Steps": n_steps}
        for d in eval_datasets:
            all_accuracies[d].append(eval_results[d]["accuracy"])
            row_dict[f"{d} Accuracy"] = eval_results[d]["accuracy"]
            row_dict[f"{d} Invalid"] = eval_results[d]["invalid"]
        seed_rows.append(row_dict)

        # Save after each seed
        df = pd.DataFrame(seed_rows)
        df.to_csv(os.path.join(output_dir, "results.csv"), index=False)

    # Append summary row
    summary = {"Seed": "Average", "Source Train Accuracy": "", "Best LR": "", "Best WD": "", "Best L1": "", "Best Steps": ""}
    print(f"\n=== Transfer Evaluation Summary ===")
    print(f"Model: {args.model}  Source: {args.dataset}  PEFT: {args.peft_type}  n_train: {args.n_train}")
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
