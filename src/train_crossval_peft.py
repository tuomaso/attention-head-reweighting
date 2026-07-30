import argparse
import math
import os
import json
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from collections import defaultdict
import hashlib
import pandas as pd

import utils
from torch import optim
from transformers import AutoModelForCausalLM, AutoTokenizer, logging
from peft import get_peft_model
from datasets import concatenate_datasets

logging.disable_progress_bar() # Suppress loading progress bar

def setup(rank, world_size):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()

def train_final(rank, train_data, lr, wd, l1_norm_coef, n_steps, args, results_dict=None):
    if args.n_gpus > 1:
        setup(rank, args.n_gpus)
    
    device = f"cuda:{rank}" if args.n_gpus > 1 else args.device
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        token=os.environ['HUGGINGFACE_TOKEN'],
    )
    model = model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, token=os.environ['HUGGINGFACE_TOKEN'])
    tokenizer.pad_token = tokenizer.eos_token  # Ensure pad token is defined

    if args.peft_type != "full_ft":
        peft_config = utils.get_peft_config(args.peft_type, total_steps=n_steps)
        model = get_peft_model(model, peft_config)
    
    if args.n_gpus > 1:
        model = DDP(model, device_ids=[rank])
    
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    #scheduler = transformers.optimization.get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=n_steps//10, num_training_steps=n_steps)
    model.train()
    if args.n_prompt == 1: #don't add 1 for the case with no in-context learning
        n_prompt = 1
    else:
        n_prompt = min(len(train_data), args.n_prompt+1)
    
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
        
        if l1_norm_coef > 0.0:
            l1_norm = 0.0
            for name, param in model.named_parameters():
                if param.requires_grad:
                    l1_norm += torch.sum(param.abs())
            loss += l1_norm_coef * l1_norm
        
        loss.backward()
        optimizer.step()
        #scheduler.step()
        
        optimizer.zero_grad()    
        del inputs, outputs
        
    prompt, label_texts = utils.get_few_shot_prompt(train_data.select(list(range(args.n_prompt))), args.dataset)
    test_prompts, test_labels = utils.get_test_data(args.dataset, prompt, truncation=args.truncation)
    # Final evaluation
    model_to_test = model.module if isinstance(model, DDP) else model
    if args.n_gpus > 1:
        world_size = args.n_gpus
        # Give each process a subset of the test data
        prompts_subset = test_prompts[rank::world_size]
        labels_subset = test_labels[rank::world_size]
    else:
        prompts_subset = test_prompts
        labels_subset = test_labels

    correct, invalid = utils.test_model(
        model_to_test, tokenizer, prompts_subset, labels_subset, 
        n_test=len(prompts_subset), device=device, 
        dataset_name=args.dataset,
        batch_size=args.test_batch_size
    )
    if args.n_gpus > 1:
        # Aggregate results from all processes
        fracs = torch.tensor([correct, invalid], dtype=torch.float32, device=device)
        dist.all_reduce(fracs, op=dist.ReduceOp.SUM)
        correct, invalid = fracs[0].item()/args.n_gpus, fracs[1].item()/args.n_gpus

    results = {"Test Accuracy": correct, "Test Invalid": invalid,
               "Best Learning Rate": lr, "Best Weight Decay": wd,
                "Best L1 coef": l1_norm_coef, "Best Training Steps": n_steps}
    
    #print(f"\nSeed:{random_seed}, {args.n_train}-examples, {args.n_prompt}-shot prompt, {args.dataset}")
    #print(f"Final Accuracy: {correct*100:.2f}%\n")
    if args.n_gpus > 1:
        if rank == 0:
            results_dict[0] = results
        cleanup()
    del model, optimizer, tokenizer
    torch.cuda.empty_cache()
    return results

def train_val(rank, train_data, val_data, lr, wd, l1_norm_coef, args, results_dict=None):
    if args.n_gpus > 1:
        setup(rank, args.n_gpus)
    
    device = f"cuda:{rank}" if (args.n_gpus > 1) else args.device
    model = AutoModelForCausalLM.from_pretrained(
        args.model, 
        dtype=torch.bfloat16,
        token=os.environ['HUGGINGFACE_TOKEN'],
    )
    #print(rank, device)
    model = model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, token=os.environ['HUGGINGFACE_TOKEN'])
    tokenizer.pad_token = tokenizer.eos_token  # Ensure pad token is defined

    if args.peft_type != "full_ft":
        peft_config = utils.get_peft_config(args.peft_type, total_steps=200)
        model = get_peft_model(model, peft_config)
    
    if args.n_gpus > 1:
        model = DDP(model, device_ids=[rank])
    
    total_loss = 0.0
    total_train_acc = 0.0
    total_steps = 0.0
    
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    #scheduler = transformers.optimization.get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=n_steps//10, num_training_steps=n_steps)
    model.train()
    n_prompt = min(len(train_data), args.n_prompt+1)
    
    n_steps_list = [0, 5, 10, 20, 50, 100, 200]
    results = {"loss": {},
               "acc": {},
               "l2_norm": {},
               "l1_norm": {}}
    
    for step in range(n_steps_list[-1] +1):
        if step in n_steps_list:
            torch.cuda.empty_cache()
            with torch.no_grad():
                val_batch_size = args.batch_size
                model.eval()
                n_train_prompt = min(args.n_prompt, len(train_data))
                n_val_prompt = max(1, args.n_prompt + 1 - n_train_prompt) #how many val examples per prompt
                n_inputs = math.ceil(len(val_data)/n_val_prompt) #number of total prompts
                total_val_loss = 0.0
                total_val_acc = 0.0

                for batch_id in range(math.ceil(n_inputs/val_batch_size)):
                    batch_prompts = []
                    batch_fs_labels = []
                    batch_label_positions = []
                    start_idx = batch_id * val_batch_size
                    end_idx = min((batch_id + 1) * val_batch_size, n_inputs)
                    # Create a batch of prompts
                    for j in range(start_idx, end_idx):
                        train_batch = train_data.select([i for i in range(n_train_prompt)])
                        val_ids = [i for i in range(j*n_val_prompt, (j+1)*n_val_prompt) if i<len(val_data)]
                        val_batch = val_data.select(val_ids)
                        combined_batch = concatenate_datasets([train_batch, val_batch])
                        prompt, label_texts = utils.get_few_shot_prompt(
                            combined_batch, dataset_name=args.dataset
                        )
                        batch_prompts.append(prompt)
                        batch_fs_labels.append(label_texts[len(train_batch):]) #don't count train loss
                    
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
                    loss, acc = utils.calculate_loss_labels(inputs, batch_label_positions, outputs["logits"], loss_fraction=1.0)
                    total_val_loss += loss.item()*len(batch_prompts)
                    total_val_acc += acc.item()*len(batch_prompts)
                    del inputs, outputs

                #print(f"Step: {step} - Val loss: {loss.item():.4f} - Val acc: {acc.item()*100:.2f}%")
                results["loss"][step] = total_val_loss / n_inputs
                results["acc"][step] = total_val_acc / n_inputs
                # Compute L2 norm of trainable parameters
                l2_norm_squared = 0.0
                l1_norm = 0.0
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        l2_norm_squared += torch.sum(param ** 2).item()
                        l1_norm += torch.sum(param.abs()).item()
                results["l2_norm"][step] = l2_norm_squared ** 0.5
                results["l1_norm"][step] = l1_norm
                model.train()
            
        if step >= n_steps_list[-1]:
            break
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

        if l1_norm_coef > 0.0:
            l1_norm = 0.0
            for name, param in model.named_parameters():
                if param.requires_grad:
                    l1_norm += torch.sum(param.abs())
            loss += l1_norm_coef * l1_norm
        
        total_loss += loss.item()
        total_train_acc += acc.item()
        total_steps += 1
        
        loss.backward()
        optimizer.step()
        #scheduler.step()
        optimizer.zero_grad()    
        del inputs, outputs

    if args.n_gpus > 1:
        if rank == 0:
            results_dict[0] = results
        cleanup()
    del model, optimizer, tokenizer
    torch.cuda.empty_cache()
    return results

def train_crossval(random_seed, args):
    # Load training data
    train_data = utils.get_train_data(args.dataset, truncation=args.truncation)
    indices = list(range(args.n_train))
    train_data = train_data.shuffle(seed=random_seed).select(indices)
    best_loss = float("inf")
    best_acc = -1
    best_norm = float("inf")
    best_wd = None
    best_l1_coef = None
    best_lr = None
    best_n_steps = None
    if args.regularization == "l2":
        weight_decays = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
        l1_norms = [0.0]
    elif args.regularization == "l1":
        weight_decays = [0.0]
        l1_norms = [0.0, 0.003, 0.01, 0.03, 0.1]

    for weight_decay in weight_decays:
        for l1_norm_coef in l1_norms:
            for lr in [3e-4, 3e-3, 3e-2]:#[1e-3, 3e-3, 1e-2, 3e-2, 1e-1]:
                if weight_decay*lr >= 1.0: #will explode params
                    continue
                print(f"Starting Training with lr={lr}, weight_decay={weight_decay}, l1_norm_coef={l1_norm_coef}")
                curr_losses = defaultdict(list)
                curr_accs = defaultdict(list)
                curr_norms = defaultdict(list)
                curr_l1s = defaultdict(list)
                for j in range(5):
                    #print(f"Starting Cross val: {j}/5")
                    start_id, end_id = int(j*len(train_data)/5), int((j+1)*len(train_data)/5)
                    train_subset = train_data.select([i for i in list(range(len(train_data))) if i not in list(range(start_id, end_id))])
                    val_subset = train_data.select([i for i in list(range(len(train_data))) if i in list(range(start_id, end_id))])
                    if args.n_gpus > 1:
                        manager = mp.Manager()
                        results_dict = manager.dict()
                        results = mp.spawn(
                            train_val,
                            args=(train_subset, val_subset, lr, weight_decay, l1_norm_coef, args, results_dict),
                            nprocs=args.n_gpus,
                            join=True
                        )
                        results = results_dict[0]
                    else:
                        results = train_val(rank=None, train_data=train_subset, val_data=val_subset, 
                                            lr=lr, wd=weight_decay, l1_norm_coef=l1_norm_coef, args=args)

                    for step in results["loss"]:
                        curr_losses[step].append(results["loss"][step])
                        curr_accs[step].append(results["acc"][step])
                        curr_norms[step].append(results["l2_norm"][step])
                        curr_l1s[step].append(results["l1_norm"][step])
                for step in curr_losses:
                    avg_loss = np.mean(curr_losses[step])
                    avg_acc = np.mean(curr_accs[step])
                    avg_norm = np.mean(curr_norms[step])
                    avg_l1 = np.mean(curr_l1s[step])
                    #print(f"LR: {lr}, WD: {weight_decay}, {step} steps - Avg Val Loss: {avg_loss:.4f}, Val Acc: {avg_acc*100:.2f}%, L2 Norm: {avg_norm:.4f}")
                    if args.criterion == "loss":
                        is_best = avg_loss < best_loss -1e-6
                    elif args.criterion == "accuracy":
                        is_best = avg_acc > best_acc + 1e-4 or (avg_acc>=best_acc and avg_norm < best_norm)
                    if is_best:
                        best_loss = avg_loss
                        best_acc = avg_acc
                        best_norm = avg_norm
                        best_wd = weight_decay
                        best_l1_coef = l1_norm_coef
                        best_lr = lr
                        best_n_steps = step
                        print(f"New Best - Val Acc: {best_acc*100:.2f}%, Val Loss: {best_loss:.4f}, L1 Norm: {avg_l1:.2f} " +
                              f"L2 Norm: {best_norm:.4f}, LR: {lr}, WD: {weight_decay}, L1 Coef: {best_l1_coef}, {best_n_steps} steps")
                print(" ")
    if args.n_gpus > 1:
        manager = mp.Manager()
        results_dict = manager.dict()
        mp.spawn(
            train_final,
            args=(train_data, best_lr, best_wd, best_l1_coef, best_n_steps, args, results_dict),
            nprocs=args.n_gpus,
            join=True
        )
        results = results_dict[0]
    else:
        results = train_final(rank=None, train_data=train_data, lr=best_lr, wd=best_wd, 
                              l1_norm_coef=best_l1_coef, n_steps=best_n_steps, args=args)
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
    parser.add_argument("--peft_type", type=str, default="ahr", help="Type of PEFT to use [ahr, lora, adalora, ia3, prompt_tuning, full_ft]")
    parser.add_argument("--save_dir", type=str, default="results/new", help="Parent directory to save the results and model")
    parser.add_argument("--n_gpus", type=int, default=1, help="Number of GPUs to use")
    parser.add_argument("--truncation", type=int, default=500, help="Truncation length for texts")
    
    args = parser.parse_args()
    
    args_for_caching = {k: v for k, v in vars(args).items() if k not in {'test_batch_size', 'device', 'save_dir'}}
    args_str = json.dumps(args_for_caching, sort_keys=True)
    hash_value = hashlib.sha256(args_str.encode()).hexdigest()[:16]
    clean_model_name = args.model.split('/')[-1].replace('.', '_')
    result_dir = f"{args.save_dir}/{args.peft_type}_{args.dataset}_{args.n_train}_{clean_model_name}_{hash_value}"

    os.makedirs(result_dir, exist_ok=True)
    
    #checks for any existing folder with the same args but diff batch size
    for folder in os.listdir(args.save_dir):
        try:
            saved_args = json.load(open(f"{args.save_dir}/{folder}/args.json", "r"))
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        same_args = True
        for key, value in vars(args).items():
            if key in ['test_batch_size', 'device', 'save_dir', 'batch_size', 'n_gpus']:
                continue
            elif key not in saved_args:
                #special case, old results didn't have regularization arg it just defaulted to l2
                if key == "regularization" and value == "l2":
                    continue
                same_args = False
                break
            elif str(value).lower() != str(saved_args[key]).lower():
                same_args = False
                break
        if same_args:
            print(f"Found matching args in {folder}")
            try:
                existing_results = pd.read_csv(f"{args.save_dir}/{folder}/results.csv")
                avg_acc = existing_results[existing_results["Seed"]=="Average"]["Test Accuracy"]
                print(f"Existing average test accuracy: {avg_acc.values[0]}, skipping training.")
                return
            except(FileNotFoundError, KeyError, IndexError):
                print("No existing results found, continuing to train...")
    
    args_dict = vars(args)
    with open(f"{result_dir}/args.json", "w") as f:
        json.dump(args_dict, f, indent=2)

    if args.n_gpus > 1:
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '12355'  # You can choose any free port number
        print(f"Using {args.n_gpus} GPUs for distributed training")
    
    all_results = {"Seed": [], "Test Accuracy": [], "Test Invalid": [],
                    "Best Learning Rate": [], "Best Weight Decay": [], 
                    "Best L1 coef": [], "Best Training Steps": []}
    for seed in range(args.n_seeds):
        print(f"\nStarting seed {seed}/{args.n_seeds}")
        torch.manual_seed(seed)
        results = train_crossval(seed, args)
        all_results["Seed"].append(seed)
        for key in results:
            all_results[key].append(results[key])
        results_df = pd.DataFrame(all_results)
        results_df.to_csv(f"{result_dir}/results.csv", index=False)
        print(f"Best lr: {results['Best Learning Rate']}, Best wd: {results['Best Weight Decay']}, " +
              f"Best L1 Coef: {results['Best L1 coef']}, Best n_steps: {results['Best Training Steps']}")
        print(f"Seed {seed} - Final Accuracy: {results['Test Accuracy']*100:.2f}% ")

    print(f"Model:{args.model}, Dataset:{args.dataset}, PEFT:{args.peft_type}")
    print(f"{args.n_train}-examples, {args.n_prompt}-shot prompt")
    test_acc_str = "{:.2f}% +- {:.2f}%".format(np.mean(all_results["Test Accuracy"]) * 100, np.std(all_results["Test Accuracy"]) * 100 / args.n_seeds**0.5)
    print(f"Average Test Accuracy: {test_acc_str}\n\n")
    all_results["Seed"].append("Average")
    all_results["Test Accuracy"].append(test_acc_str)
    for key in ["Test Invalid", "Best Learning Rate", "Best Weight Decay", "Best L1 coef", "Best Training Steps"]:
        all_results[key].append(np.mean(all_results[key]))
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(f"{result_dir}/results.csv", index=False)

if __name__ == "__main__":
    main()