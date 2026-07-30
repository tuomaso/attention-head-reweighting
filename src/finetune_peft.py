import argparse
import os
import json
import numpy as np
import torch
import hashlib
import pandas as pd

import utils
from torch import optim
from transformers import AutoModelForCausalLM, AutoTokenizer, logging
from peft import get_peft_model

logging.disable_progress_bar() # Suppress loading progress bar

def train_test(random_seed, args):
    #train_data, lr, wd, l1_norm_coef, n_steps, 
    device = args.device
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        token=os.environ['HUGGINGFACE_TOKEN'],
    )
    model = model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, token=os.environ['HUGGINGFACE_TOKEN'])
    tokenizer.pad_token = tokenizer.eos_token  # Ensure pad token is defined

    if args.peft_type != "full_ft":
        peft_config = utils.get_peft_config(args.peft_type, total_steps=args.n_steps)
        model = get_peft_model(model, peft_config)
    
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.wd)
    model.train()

    train_data = utils.get_train_data(args.dataset, truncation=args.truncation)
    indices = list(range(args.n_train))
    train_data = train_data.shuffle(seed=random_seed).select(indices[:args.n_train])
    n_prompt = min(len(train_data), args.n_prompt+1)
    
    for step in range(args.n_steps):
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
        
        # Tokenize the batch
        inputs = tokenizer(
            batch_prompts, 
            return_tensors="pt", 
            truncation=True, 
            padding=True,
        ).to(device)

        # Find label positions for each example in the batch
        for idx in range(len(batch_prompts)):
            single_input = {
                "input_ids": inputs["input_ids"][idx],
                "attention_mask": inputs["attention_mask"][idx]
            }
            positions = utils.find_label_positions(single_input, batch_fs_labels[idx], tokenizer)
            batch_label_positions.append(positions)
        
        outputs = model(**inputs)

        loss, acc = utils.calculate_loss_labels(inputs, batch_label_positions, outputs["logits"], loss_fraction=args.loss_fraction)
        
        if args.l1_norm_coef > 0.0:
            l1_norm = 0.0
            for name, param in model.named_parameters():
                if param.requires_grad:
                    l1_norm += torch.sum(param.abs())
            loss += args.l1_norm_coef * l1_norm
        
        loss.backward()
        optimizer.step()
        #scheduler.step()
        
        optimizer.zero_grad()    
        del inputs, outputs
        
    prompt, label_texts = utils.get_few_shot_prompt(train_data.select(list(range(args.n_prompt))), args.dataset)
    test_prompts, test_labels = utils.get_test_data(args.dataset, prompt, truncation=args.truncation)
    # Final evaluation

    correct, invalid = utils.test_model(
        model, tokenizer, test_prompts, test_labels, 
        n_test=len(test_prompts), device=device, 
        dataset_name=args.dataset,
        batch_size=args.test_batch_size
    )

    results = {"Test Accuracy": correct, "Test Invalid": invalid}

    del model, optimizer, tokenizer
    torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description="Fine-tune attention head importance weights")
    # Model and data arguments
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.2-1B", help="Model name or path")
    parser.add_argument("--dataset", type=str, default="ag_news", help="Dataset name")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use (e.g., cuda:0, cuda:1, cpu)")
    # Training arguments
    parser.add_argument("--n_train", type=int, default=10, help="Number of training examples to use")
    parser.add_argument("--n_prompt", type=int, default=10, help="Number of examples in each few-shot prompt")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for training")
    parser.add_argument("--test_batch_size", type=int, default=10, help="Batch size for testing")
    parser.add_argument("--regularization", type=str, default="l2", help="Regularization norm to use (l1, l2)")
    parser.add_argument("--criterion", type=str, default="loss", help="Criterion for selecting best model (accuracy or loss)")
    
    parser.add_argument("--loss_fraction", type=float, default=1.0, help="What fraction of the examples to use for training (0.33 = last third of the labels)")
    # Other arguments
    parser.add_argument("--n_seeds", type=int, default=10, help="Random seed")
    parser.add_argument("--peft_type", type=str, default="ahr", help="Type of PEFT to use [ahr, lora, adalora, ia3, full_ft]")
    parser.add_argument("--truncation", type=int, default=500, help="Truncation length for texts")

    parser.add_argument("--n_steps", type=int, default=100, help="Number of training steps")
    parser.add_argument("--lr", type=float, default=3e-2, help="Learning rate")
    parser.add_argument("--wd", type=float, default=0.3, help="Weight decay for AdamW optimizer")
    parser.add_argument("--l1_norm_coef", type=float, default=0.0, help="L1 norm coefficient for regularization")
    
    args = parser.parse_args()

    all_results = {"Seed": [], "Test Accuracy": [], "Test Invalid": []}
    print(f"Starting experiments for model {args.model} on dataset {args.dataset} with PEFT method {args.peft_type}")
    print(f"Using {args.n_train} training examples and {args.n_prompt}-shot prompts.")
    print(f"{args.n_steps} training steps, lr: {args.lr}, weight decay: {args.wd}, l1 coef: {args.l1_norm_coef}")
    for seed in range(args.n_seeds):
        print(f"\nStarting seed {seed}/{args.n_seeds}")
        torch.manual_seed(seed)
        results = train_test(seed, args)
        all_results["Seed"].append(seed)
        for key in results:
            all_results[key].append(results[key])
        print(f"Seed {seed} - Final Accuracy: {results['Test Accuracy']*100:.2f}% ")

    print(f"Model:{args.model}, Dataset:{args.dataset}, PEFT:{args.peft_type}")
    print(f"{args.n_train}-examples, {args.n_prompt}-shot prompt")
    test_acc_str = "{:.2f}% +- {:.2f}%".format(np.mean(all_results["Test Accuracy"]) * 100, np.std(all_results["Test Accuracy"]) * 100 / args.n_seeds**0.5)
    print(f"Average Test Accuracy: {test_acc_str}\n\n")

if __name__ == "__main__":
    main()