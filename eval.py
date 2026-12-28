import os
import torch
import json
import argparse

from transformers import AutoConfig, AutoTokenizer
from bcos_lm.gpt2 import GPT2LMHeadModel


class IOIEvaluator:

    def __init__(self, checkpoint):

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        config = AutoConfig.from_pretrained(checkpoint)
        config._attn_implementation = "eager"

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)

        self.model = GPT2LMHeadModel.from_pretrained(checkpoint,config=config).to(self.device)

        self.model.eval()

        print(f"Loaded checkpoint: {checkpoint}")
        print(f"Device: {self.device}")

    @torch.no_grad()
    def evaluate_prompt(self, prompt, correct, incorrect):

        inputs = self.tokenizer(prompt,return_tensors="pt").to(self.device)

        correct_ids = self.tokenizer.encode(" " + correct.strip(),add_special_tokens=False)

        incorrect_ids = self.tokenizer.encode(" " + incorrect.strip(),add_special_tokens=False)

        if len(correct_ids) != 1 or len(incorrect_ids) != 1:
            raise ValueError(f"Multi-token targets: {correct}, {incorrect}")

        outputs = self.model(**inputs, use_cache=False)

        logits = outputs.logits[0, -1, :]

        correct_logit = logits[correct_ids[0]].item()
        incorrect_logit = logits[incorrect_ids[0]].item()

        is_correct = correct_logit > incorrect_logit
        logit_diff = correct_logit - incorrect_logit

        return is_correct, logit_diff

    def evaluate_dataset(self, dataset_path):

        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

        with open(dataset_path, "r") as f:
            dataset = json.load(f)

        correct_count = 0
        total_logit_diff = 0.0

        for item in dataset:

            prompt = item["prompt"]
            correct = item["correct"]
            incorrect = item["incorrect"]

            is_correct, logit_diff = self.evaluate_prompt(prompt, correct, incorrect)

            correct_count += int(is_correct)
            total_logit_diff += logit_diff

        accuracy = correct_count / len(dataset)
        avg_logit_diff = total_logit_diff / len(dataset)

        return accuracy, avg_logit_diff

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",type=str,required=True)
    parser.add_argument("--dataset_path",type=str,default="dataset/ioi_dataset.json")
    args = parser.parse_args()

    evaluator = IOIEvaluator(args.checkpoint)
    print(f"Evaluating dataset: {args.dataset_path}")
    accuracy, avg_logit_diff = evaluator.evaluate_dataset(args.dataset_path)
    print("-" * 50)
    print(f"Checkpoint           : {args.checkpoint}")
    print(f"Accuracy             : {accuracy * 100:.2f}%")
    print(f"Avg Logit Difference : {avg_logit_diff:.4f}")
    print("-" * 50)