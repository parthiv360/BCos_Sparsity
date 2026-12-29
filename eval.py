import os
import torch
import pandas as pd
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
    def generate_text(self, prompt, max_new_tokens= 30):
        inputs = self.tokenizer(prompt, return_tensors = "pt").to(self.device)

        outputs = self.model.generate(**inputs, 
                                      max_new_tokens=max_new_tokens, 
                                      do_sample= False,
                                      use_cache = False, 
                                      pad_token_id=self.tokenizer.eos_token_id)
        
        generated_ids = outputs[0, inputs["input_ids"].shape[1]:]

        return self.tokenizer.decode(generated_ids,skip_special_tokens=True)
    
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

    def evaluate_dataset(self, dataset_path, output_path, max_new_tokens = 30):

        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

        dataset = pd.read_csv(dataset_path)

        correct_count = 0
        total_logit_diff = 0.0
        total = 0
        skipped = 0
        results = []

        for idx, item in dataset.iterrows():

            prompt = item["one_prefix_prefix"]
            correct = item["one_prefix_word_good"]
            incorrect = item["one_prefix_word_bad"]

            if not all(isinstance(x, str) for x in (prompt, correct, incorrect)):
                skipped += 1
                continue

            # Skip multi-token targets.
            correct_ids = self.tokenizer.encode(" " + correct.strip(), add_special_tokens=False)
            incorrect_ids = self.tokenizer.encode(" " + incorrect.strip(), add_special_tokens=False)

            if len(correct_ids) != 1 or len(incorrect_ids) != 1:
                skipped += 1
                continue

            if correct_ids == incorrect_ids:
                skipped += 1
                continue

            is_correct, logit_diff = self.evaluate_prompt(prompt, correct, incorrect)
            generated_text = self.generate_text(prompt,max_new_tokens)

            results.append({
                "prompt_id": int(idx),
                "prompt": prompt,
                "correct": correct,
                "incorrect": incorrect,
                "is_correct": is_correct,
                "logit_diff": logit_diff,
                "generated_text": generated_text,
                "full_text": prompt + generated_text
            })

            correct_count += int(is_correct)
            total_logit_diff += logit_diff
            total += 1

        if total == 0:
            raise ValueError("No valid examples found.")

        accuracy = correct_count / total
        avg_logit_diff = total_logit_diff / total

        print(f"Total examples     : {len(dataset)}")
        print(f"Evaluated examples : {total}")
        print(f"Skipped examples   : {skipped}")

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        pd.DataFrame(results).to_csv(output_path, index=False)

        return accuracy, avg_logit_diff

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",type=str,required=True)
    parser.add_argument("--dataset_path",type=str,default="data/ioi_with_targets/ioi_dataset.csv")
    parser.add_argument("--output_path",type=str,default="data/output")
    args = parser.parse_args()

    evaluator = IOIEvaluator(args.checkpoint)
    print(f"Evaluating dataset: {args.dataset_path}")
    accuracy, avg_logit_diff = evaluator.evaluate_dataset(args.dataset_path, args.output_path)
    print("-" * 50)
    print(f"Checkpoint           : {args.checkpoint}")
    print(f"Accuracy             : {accuracy * 100:.2f}%")
    print(f"Avg Logit Difference : {avg_logit_diff:.4f}")
    print("-" * 50)