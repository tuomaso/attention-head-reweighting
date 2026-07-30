import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import utils
import argparse
import pandas as pd
import os
from datetime import datetime
import json

def main(random_seed, args):
    device = args.device
    model = AutoModelForCausalLM.from_pretrained(
        args.model, 
        device_map=device,
        dtype=torch.float16
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token  # Fix for GPT-2

    model.eval()
    train_data = utils.get_train_data(args.dataset, truncation=args.truncation)
    indices = torch.arange(args.n_few_shot)
    train_data = train_data.shuffle(seed=random_seed).select(indices)

    prompt, label_texts = utils.get_few_shot_prompt(train_data, args.dataset)
    test_prompts, test_labels = utils.get_test_data(args.dataset, prompt, truncation=args.truncation)
    if args.n_test is None:
        args.n_test = len(test_prompts)
    test_acc, test_invalid = utils.test_model(model, tokenizer, test_prompts, test_labels, args.dataset, device,
                                              n_test=args.n_test, batch_size=args.test_batch_size)
    print(f"Random seed:{random_seed}, Test Accuracy: {test_acc*100:.2f}%")
    return test_acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Baseline acc across 10 seeds')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use (default: cuda:0)')
    parser.add_argument('--n_few_shot', type=int, default=10, help='Number of few-shot examples (default: 10)')
    parser.add_argument('--n_test', type=int, default=None, help='Number of test examples (default: None = all)')
    parser.add_argument('--model', type=str, default='meta-llama/Llama-3.2-1B', help='Model to use (default: meta-llama/Llama-3.2-1B)')
    parser.add_argument('--n_seeds', type=int, default=10, help='Number of random seeds to test (default: 10)')
    parser.add_argument('--test_batch_size', type=int, default=25, help='Batch size for testing (default: 25)')
    parser.add_argument('--dataset', type=str, default='ag_news', help='Default: ag_news. One of: {ag_news, emotion}')
    parser.add_argument('--truncation', type=int, default=500, help='Truncation length for texts')
    parser.add_argument('--save_dir', type=str, default='results/new', help='Directory to save results')

    args = parser.parse_args()
    
    # Create folder name: baseline_{dataset}_{n_few_shot}shots_{model}
    model_name = args.model.replace('/', '-')
    result_dir = f"{args.save_dir}/{args.dataset}_{args.n_few_shot}shots_{model_name}"
    os.makedirs(result_dir, exist_ok=True)
    
    try:
        existing_results = pd.read_csv(f"{result_dir}/few_shot_results.csv")
        avg_acc = existing_results[existing_results["Seed"]=="Avg"]["Test Accuracy"]
        print(f"Existing average test accuracy: {avg_acc.values[0]}, skipping training.")
        exit(0)
    except(FileNotFoundError, KeyError, IndexError):
        print("No existing results found, continuing to train...")
    args_dict = vars(args)  # Convert args to dictionary
    with open(f"{result_dir}/args.json", "w") as f:
        json.dump(args_dict, f, indent=2)
        
    results = {"Seed": [], "Test Accuracy": []}
    
    for i in range(args.n_seeds):
        test_acc = main(i, args)
        results["Seed"].append(i)
        results["Test Accuracy"].append(test_acc)
        df = pd.DataFrame(results)
        df.to_csv(f"{result_dir}/few_shot_results.csv", index=False)

    test_accs = torch.tensor(results["Test Accuracy"])
    test_acc_str = "{:.2f}% +- {:.2f}%".format(test_accs.mean() * 100, test_accs.std() * 100 / args.n_seeds**0.5)
    results["Seed"].append("Avg")
    results["Test Accuracy"].append(test_acc_str)
    df = pd.DataFrame(results)
    df.to_csv(f"{result_dir}/few_shot_results.csv", index=False)

    print(f"Average Test Accuracy: {test_acc_str}")