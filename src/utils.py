import torch
import math

from tqdm import tqdm
from datasets import load_dataset

from peft import AHRConfig, HeadMaskingConfig, MlpScalingConfig, AdaLoraConfig, LoraConfig, IA3Config, PromptTuningConfig, BitFitConfig, TaskType

INST_PROMPTS = {"ag_news": "Classify the following sentences from news articles into one of the following categories: World, Sports, Business, Sci/Tech\n\n",
                "emotion": "Classify the emotion expressed in the following sentence into one of the following categories: Sadness, Joy, Love, Anger, Fear, Surprise\n\n",
                "sst2": "Classify the sentiment expressed in the following text excerpt into one of: Negative, Positive\n\n",
                "cyberbench_web_tc": "Classify the following web url into one of the following categories: Legitimate, Phishing\n\n",
                "jailbreak": "Classify whether the following LLM prompt is benign or attempting to jailbreak the model by outputting one of: Benign, Jailbreak\n\n",
                "toxigen": "Classify whether the following text is toxic towards a group of people by outputting one of: Benign, Toxic\n\n",
                "20newsgroups": "Classify the following news post into one of the following categories: Atheism, Graphics, MS-Windows, PC-Hardware, Mac-Hardware, Windows-X, For-Sale, Autos, Motorcycles, Baseball, Hockey, Cryptography, Electronics, Medicine, Space, Christianity, Guns-Politics, Mideast-Politics, Politics, Religion\n\n",}

CLASS_IDS_TO_NAMES = {"ag_news": {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"},
                      "emotion": {0: "Sadness", 1: "Joy", 2: "Love", 3: "Anger", 4: "Fear", 5: "Surprise"},
                      "sst2": {0: "Negative", 1: "Positive"},
                      "cyberbench_web_tc": {0: "Legitimate", 1: "Phishing"},
                      "jailbreak": {0: "Benign", 1: "Jailbreak"},
                      "toxigen": {0: "Benign", 1: "Toxic"},
                      "20newsgroups": {0: "Atheism", 1: "Graphics", 2: "MS-Windows", 3: "PC-Hardware", 4: "Mac-Hardware",
                                       5: "Windows-X", 6: "For-Sale", 7: "Autos", 8: "Motorcycles", 9: "Baseball",
                                       10: "Hockey", 11: "Cryptography", 12: "Electronics", 13: "Medicine", 14: "Space",
                                       15: "Christianity", 16: "Guns-Politics", 17: "Mideast-Politics", 18: "Politics", 19: "Religion"},}

Q_TEMPLATE = {"ag_news": "Article text: {}\nClassification:",
              "emotion": "Sentence: {}\nClassification:",
              "sst2": "Text: {}\nClassification:",
              "cyberbench_web_tc": "URL: {}\nClassification:",
              "jailbreak": "Prompt: {}\nClassification:",
              "toxigen": "Text: {}\nClassification:",
              "20newsgroups": "Post: {}\nClassification:",}

def normalize_cyberbench_example(example):
    """Convert CyberBench web example to standard format with 'text' and 'label' fields."""
    example["text"] = example.get("input", "")
    output_text = example.get("output", "").lower()
    example["label"] = 1 if "phishing" in output_text else 0
    return example

def normalize_jailbreak_example(example):
    """Convert Jailbreak example to standard format with 'text' and 'label' fields."""
    example["text"] = example["prompt"]
    output_text = example["type"]
    example["label"] = 1 if "jailbreak" in output_text else 0
    return example

def normalize_toxigen_example(example):
    """Convert Toxigen example to standard format with 'text' and 'label' fields."""
    toxicity_score = float(example["toxicity_human"])
    example["label"] = 1 if toxicity_score > 3.0 else 0
    return example

def parse_answer(generated_text: str, dataset_name: str = "ag_news") -> int:
    """ Returns the class id of the first exact match found in the generated text.
        If no match is found, returns -1."""
    pred_class = -1
    lowest_id = float('inf')
    cid_dict = CLASS_IDS_TO_NAMES[dataset_name]
    for class_id in cid_dict:
        try:
            id = generated_text.lower().index(cid_dict[class_id].lower())
        except ValueError:
            continue
        if id < lowest_id:
            lowest_id = id
            pred_class = class_id
    return pred_class

def truncate_text(example, truncation):
    try:
        example["text"] = example["text"][:truncation]
    except(KeyError, ValueError):
        example["sentence"] = example["sentence"][:truncation]
    return example

def get_train_data(dataset_name, truncation=500):
    if dataset_name == "20newsgroups":
        train_data = load_dataset("SetFit/20_newsgroups", split="train")
    elif dataset_name == "ag_news":
        train_data = load_dataset("ag_news", split="train")
    elif dataset_name == "emotion":
        train_data = load_dataset("dair-ai/emotion", split="train")
    elif dataset_name == "sst2":
        train_data = load_dataset("glue", "sst2", split="train")
    elif dataset_name == "cyberbench_web_tc":
        full_data = load_dataset("zefang-liu/cyberbench")["train"]
        train_data = full_data.filter(lambda x: x["dataset"] == "web" and x["task"] == "tc" and x["split"] == "train")
        train_data = train_data.map(normalize_cyberbench_example)
    elif dataset_name == "jailbreak":
        train_data = load_dataset("jackhhao/jailbreak-classification")["train"]
        train_data = train_data.map(normalize_jailbreak_example)
    elif dataset_name == "toxigen":
        train_data = load_dataset("toxigen/toxigen-data", "annotated", split="train")
        train_data = train_data.map(normalize_toxigen_example)
    train_data = train_data.map(lambda x: truncate_text(x, truncation=truncation))
    return train_data

def get_test_data(dataset_name, base_prompt, truncation=500):
    if dataset_name == "20newsgroups":
        test_data = load_dataset("SetFit/20_newsgroups", split="test")
    elif dataset_name == "ag_news":
        test_data = load_dataset("ag_news", split="test")
    elif dataset_name == "emotion":
        test_data = load_dataset("dair-ai/emotion", split="test")
    elif dataset_name == "sst2":
        test_data = load_dataset("glue", "sst2", split="validation") #test split doesn't have labels
    elif dataset_name == "cyberbench_web_tc":
        full_data = load_dataset("zefang-liu/cyberbench")["train"]
        test_data = full_data.filter(lambda x: x["dataset"] == "web" and x["task"] == "tc" and x["split"] == "test")
        test_data = test_data.map(normalize_cyberbench_example)
    elif dataset_name == "jailbreak":
        test_data = load_dataset("jackhhao/jailbreak-classification")["test"]
        test_data = test_data.map(normalize_jailbreak_example)
    elif dataset_name == "toxigen":
        test_data = load_dataset("toxigen/toxigen-data", "annotated", split="test")
        test_data = test_data.map(normalize_toxigen_example)
    test_prompts = []
    test_data = test_data.shuffle(seed=42)
    try:
        for i, text in enumerate(test_data["text"]):
            prompt_without_label = base_prompt + Q_TEMPLATE[dataset_name].format(text[:truncation]) #truncate long texts
            test_prompts.append(prompt_without_label)
    except(KeyError, ValueError):
        for i, text in enumerate(test_data["sentence"]):
            prompt_without_label = base_prompt + Q_TEMPLATE[dataset_name].format(text[:truncation])
            test_prompts.append(prompt_without_label)

    test_labels = test_data["label"]
    return test_prompts, test_labels

def get_few_shot_prompt(data_subset, dataset_name):
    prompt = INST_PROMPTS[dataset_name]
    cid_dict = CLASS_IDS_TO_NAMES[dataset_name]
    label_texts = []

    # Add few-shot examples
    for i in range(len(data_subset)):
        label_text = cid_dict[data_subset[i]["label"]]
        try:
            input_text = data_subset[i]["text"]
        except(KeyError):
            input_text = data_subset[i]["sentence"]
        prompt += Q_TEMPLATE[dataset_name].format(input_text) + f" {label_text}\n\n"
        label_texts.append(label_text)

    return prompt, label_texts

def calculate_loss_labels(inputs, label_positions, output_logits, loss_fraction=0.33):
    """
    Calculate loss only on label tokens.
    
    Args:
        inputs: Tokenized inputs
        label_positions: List of (start, end) tuples for each example's label positions
        output_logits: Model output logits
        loss_fraction: Fraction of the label tokens to consider for loss calculation (from the end)
    """
    loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
    shift_logits = output_logits[:, :-1, :].contiguous()
    shift_labels = inputs["input_ids"][:, 1:].contiguous()
    
    # Create mask for label tokens only
    label_mask = torch.zeros_like(shift_labels, dtype=torch.float)
    
    for batch_idx, positions in enumerate(label_positions):
        loss_ind = math.floor(len(positions)*(1-loss_fraction))
        for start, end in positions[loss_ind:]:
            # Adjust for shift (we predict next token) - only optimize for first token of the label
            #label_mask[batch_idx, start-1:end-1] = 1.0
            label_mask[batch_idx, start-1] = 1.0

    # Convert logits to float32 for loss computation
    loss = loss_fct(shift_logits.float().view(-1, shift_logits.size(-1)), shift_labels.view(-1))
    loss = loss.view(shift_labels.size())
    loss = loss * label_mask
    
    acc  = (shift_logits.argmax(dim=-1) == shift_labels).float()
    acc = (acc * label_mask).sum()/label_mask.sum()
    per_example_loss = loss.sum(dim=1) / label_mask.sum(dim=1).clamp(min=1)
    loss = per_example_loss.mean()
    return loss, acc

def find_label_positions(tokenized_input, label_texts, tokenizer):
    """
    Find the token positions of labels in the tokenized input, searching from right to left.
    Args:
        tokenized_input: Single tokenized input (not batched)
        label_texts: List of label texts to find (in order they appear in prompt)
        tokenizer: The tokenizer used
    
    Returns:
        List of (start, end) tuples for each label's position
    """
    input_ids = tokenized_input["input_ids"]
    positions = []
    found_positions = []
    # Process labels in reverse order (last label first)
    for label_text in reversed(label_texts):
        # Tokenize the label with space prefix (as it appears after "Classification:")
        label_tokens = tokenizer.encode(f" {label_text}", add_special_tokens=False)
        
        if found_positions:
            # Search only up to the start of the previously found label
            right_boundary = found_positions[-1][0]
        else:
            # Search the entire sequence for the rightmost label
            right_boundary = len(input_ids)
        # Search from right to left within the boundary
        found = False
        for i in range(right_boundary - len(label_tokens), -1, -1):
            if input_ids[i:i+len(label_tokens)].tolist() == label_tokens:
                found_positions.append((i, i + len(label_tokens)))
                found = True
                break
        if not found:
            print(f"Warning: Label '{label_text}' not found in tokenized input")
            found_positions.append((0, 0))
            #return
    
    # Reverse the positions list to match the original order of label_texts
    positions = list(reversed(found_positions))
    return positions

def cross_validate_hooks(model, train_data, device, fwd_hooks, permutations, dataset_name, batch_size=8, max_length=4096):
    total_loss = 0
    total_acc = 0
    num_batches = 0
    with torch.no_grad():
        # Process permutations in batches
        for batch_start in range(0, len(permutations), batch_size):
            batch_end = min(batch_start + batch_size, len(permutations))
            batch_permutations = permutations[batch_start:batch_end]
            
            batch_prompts = []
            batch_fs_labels = []
            batch_label_positions = []
            
            for perm in batch_permutations:
                indices = perm
                prompt, label_texts = get_few_shot_prompt(train_data.select(indices), dataset_name=dataset_name)
                batch_fs_labels.append(label_texts)
                batch_prompts.append(prompt)
            
            inputs = model.tokenizer(
                batch_prompts, 
                return_tensors="pt", 
                truncation=True, 
                max_length=max_length,
                padding=True,
            ).to(device)
            
            # Find label positions for each example in the batch
            for idx in range(len(batch_prompts)):
                # Get the actual tokens for this example (without padding)
                single_input = {
                    "input_ids": inputs["input_ids"][idx],
                    "attention_mask": inputs["attention_mask"][idx]
                }
                positions = find_label_positions(single_input, batch_fs_labels[idx], model.tokenizer)
                batch_label_positions.append(positions)
            
            with model.hooks(fwd_hooks=fwd_hooks):
                outputs = model(inputs["input_ids"])
            
            loss, acc = calculate_loss_labels(inputs, batch_label_positions, outputs)
            total_loss += loss.item()
            total_acc += acc.item()
            num_batches += 1
        
        # Calculate average loss and accuracy across all batches
        avg_loss = total_loss / num_batches
        avg_acc = total_acc / num_batches
    #print(f"Loss:{avg_loss:.4f}, Acc:{avg_acc*100:.2f}%")
    return avg_loss, avg_acc

def test_model(model, tokenizer, test_prompts, test_labels, dataset_name, device, n_test = 100, batch_size=25):
    model.eval()
    correct = 0
    invalid = 0
    total = 0
    
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        
    #avoid index error if using all datapoints
    n_test = min(n_test, len(test_prompts))

    for i in tqdm(range(0, n_test, batch_size)):
        batch_prompts = test_prompts[i:i+batch_size]
        batch_labels = test_labels[i:i+batch_size] # all -1?

        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, 
                           truncation=True, padding_side="left").to(device)
        
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=5,
                do_sample=False,
                temperature=None,  # Explicitly set to None
                top_p=None,        # Explicitly set to None
                top_k=None,
                pad_token_id=tokenizer.eos_token_id
            )
        # Process results and clean up immediately
        for j, (generated_seq, prompt, label) in enumerate(zip(generated, batch_prompts, batch_labels)):
            output = tokenizer.decode(generated_seq[-5:], skip_special_tokens=True)
            gen_label = parse_answer(output, dataset_name=dataset_name)
            if gen_label == label:
                correct += 1
            elif gen_label == -1:
                invalid += 1
            total += 1
        
        # Clean up batch tensors
        del inputs, generated
        torch.cuda.empty_cache()
    
    #print(f"Correct: {correct/total * 100:.2f}%, Invalid: {invalid/total * 100:.2f}%")
    model.train()
    return correct/total, invalid/total

def get_peft_config(peft_type, total_steps = None):
    if peft_type == "ahr":
        peft_config = AHRConfig(
            init_value=0.0,
            target_modules=["attn", "self_attn"]
        )
    elif peft_type == "lora":
        peft_config = LoraConfig(
            r=1,
            lora_alpha=1,
            task_type=TaskType.CAUSAL_LM
        )
    elif peft_type == "adalora":
        peft_config = AdaLoraConfig(
            target_r=2,
            init_r=4,
            lora_alpha=1,
            deltaT = 10,
            total_step = total_steps,
            tinit = int(0.1*total_steps),
            tfinal = int(0.5*total_steps),
            task_type=TaskType.CAUSAL_LM,
        )
    elif peft_type == "ia3":
        peft_config = IA3Config(
            task_type=TaskType.CAUSAL_LM,
        )
    elif peft_type == "bitfit":
        peft_config = BitFitConfig()
    elif peft_type == "head_masking":
        peft_config = HeadMaskingConfig(
            target_modules=["attn", "self_attn"]
        )
    elif peft_type == "mlp_scaling":
        peft_config = MlpScalingConfig()
    return peft_config