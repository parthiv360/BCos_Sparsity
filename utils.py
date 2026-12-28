import torch
import pandas as pd
import random
import re

DATA_DIR = "data"

def get_logit_diff(model, tokenizer, prompt, correct, incorrect,device):
        """
        Computes the logit difference between the correct and incorrect tokens for a given prompt.
        """

        inputs = tokenizer(prompt, return_tensors='pt').to(device)
        correct_token = tokenizer(" " + correct, return_tensors='pt').input_ids.to(device)
        incorrect_token = tokenizer(" " + incorrect, return_tensors='pt').input_ids.to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits[:, -1, :]
        
        return logits[0, correct_token[0, 0]].item() - logits[0, incorrect_token[0, 0]].item()

def get_logit_diff_with_grad(logits, tokenizer, correct, incorrect, device):
    """
    Computes the logit difference between the correct and incorrect tokens for a given prompt.
    This function is used for attribution patching.
    """

    correct_token = tokenizer(" " + correct, return_tensors='pt').input_ids.to(device)
    incorrect_token = tokenizer(" " + incorrect, return_tensors='pt').input_ids.to(device)

    last_token_logits = logits[0, -1, :]

    return last_token_logits[correct_token[0, 0]] - last_token_logits[incorrect_token[0, 0]]

def load_dataset(dataset_type, dataset_name):
    dataset = {}
    data_path = f"{DATA_DIR}/{dataset_type}_with_targets/{dataset_name}.csv"
    # load the pandas dataframe
    df = pd.read_csv(data_path)
    one_sentence_prefixes = df['one_prefix_prefix'].tolist()
    one_word_targets = df['one_prefix_word_good'].tolist()
    one_word_foils = df['one_prefix_word_bad'].tolist()
    if 'target_phrase' in df.columns:
        evidences = df['target_phrase'].tolist()
    else:
        evidences = df['target'].tolist()
    indexes = list(range(len(one_sentence_prefixes)))
    dataset['prefix'] = one_sentence_prefixes
    dataset['target'] = one_word_targets
    dataset['foil'] = one_word_foils
    dataset['evidence'] = evidences
    dataset['index'] = indexes
    return dataset

def create_ioi_prompt_pairs(dataset, tokenizer, num_pairs=100, seed=42):

    prompt_pairs = []
    seen = set()

    for prefix, target, foil in zip(dataset["prefix"],dataset["target"],dataset["foil"]):

        clean = prefix.strip()
        correct = target.strip()
        incorrect = foil.strip()

        # Ensure distinct, single-token names.
        correct_ids = tokenizer.encode(" " + correct, add_special_tokens=False)
        incorrect_ids = tokenizer.encode(" " + incorrect, add_special_tokens=False)

        if correct == incorrect:
            continue
        if len(correct_ids) != 1 or len(incorrect_ids) != 1:
            continue
        # Find the repeated subject.
        matches = list(re.finditer(rf"\b{re.escape(incorrect)}\b", clean))
        if len(matches) != 2:
            continue
        if len(re.findall(rf"\b{re.escape(correct)}\b", clean)) != 1:
            continue
        # Replace the last occurrence of the subject.
        last = matches[-1]
        corrupted = (clean[:last.start()]+ correct+ clean[last.end():])

        # Check token alignment.
        clean_ids = tokenizer.encode(clean, add_special_tokens=False)
        corrupted_ids = tokenizer.encode(corrupted, add_special_tokens=False)

        if len(clean_ids) != len(corrupted_ids):
            continue

        if sum(c != x for c, x in zip(clean_ids, corrupted_ids)) != 1:
            continue

        # Avoid duplicate prompt pairs.
        if clean in seen or corrupted in seen:
            continue

        seen.update([clean, corrupted])

        prompt_pairs.append({
            "clean": clean,
            "corrupted": corrupted,
            "correct": correct,
            "incorrect": incorrect
        })

    print(f"Valid prompt pairs: {len(prompt_pairs)}/{len(dataset['prefix'])}")

    if len(prompt_pairs) < num_pairs:
        raise ValueError(
            f"Only {len(prompt_pairs)} valid pairs available."
        )

    return random.Random(seed).sample(prompt_pairs, num_pairs)