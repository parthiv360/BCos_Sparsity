import argparse
import time
from pathlib import Path

import torch
import numpy as np

from transformers import AutoConfig, AutoTokenizer
from bcos_lm.gpt2 import GPT2LMHeadModel

from eap_prune import EapPrune, create_prompt_pairs
from utils import load_dataset, create_ioi_prompt_pairs

class EapRevPrune(EapPrune):
    def __init__(self, model, tokenizer, device):
        super().__init__(model, tokenizer, device)

        self.prompt_cache = []
        self.num_evals = 0

    def cache_prompts(self, prompt_pairs):
        """
        Caches the prompts and their corresponding logit differences beforehand and store it.
        """
        self.prompt_cache = []

        for i, pair in enumerate(prompt_pairs):
            clean_prompt = pair["clean"]
            corrupted_prompt = pair["corrupted"]

            correct_id = self.get_target_id(pair["correct"])
            incorrect_id = self.get_target_id(pair["incorrect"])

            clean_tokens = self.tokenize(clean_prompt)
            corrupted_tokens = self.tokenize(corrupted_prompt)

            assert clean_tokens.input_ids.shape == corrupted_tokens.input_ids.shape, "Input shapes must match"

            clean_logit_diff = self.get_logit_diff(clean_prompt, correct_id, incorrect_id)
            corrupted_logit_diff = self.get_logit_diff(corrupted_prompt, correct_id, incorrect_id)
            gap = clean_logit_diff - corrupted_logit_diff

            corrupted_cache = self.capture_c_proj_inputs(corrupted_prompt)
            self.prompt_cache.append({
                "prompt_id": i,
                "clean_prompt": clean_prompt,
                "corrupted_prompt": corrupted_prompt,
                "correct_id": correct_id,
                "incorrect_id": incorrect_id,
                "clean_logit_diff": clean_logit_diff,
                "corrupted_logit_diff": corrupted_logit_diff,
                "gap": gap,
                "corrupted_cache": corrupted_cache
            })

        if not self.prompt_cache:
            raise ValueError("No prompts were cached.")

    @torch.no_grad()
    def evaluate_edge_set(self, edges):
        if not self.prompt_cache:
            raise RuntimeError("Call cache_prompts() first")

        self.num_evals+=1
        recoveries = []
        circuit_logit_diffs = []
        prompt_results = []

        for pair in self.prompt_cache:
            circuit_logit_diff = self.evaluate_circuit(
                pair["clean_prompt"],
                pair["corrupted_cache"],
                edges,
                pair["correct_id"],
                pair["incorrect_id"]
            )

            recovery = (circuit_logit_diff - pair["corrupted_logit_diff"])/pair["gap"]
            recoveries.append(recovery)
            circuit_logit_diffs.append(circuit_logit_diff)

            prompt_results.append({
                "prompt_id": pair["prompt_id"],
                "circuit_logit_diff": circuit_logit_diff,
                "recovery": recovery
            })

        recoveries = np.array(recoveries)
        circuit_logit_diffs = np.array(circuit_logit_diffs)

        return {
            "mean_recovery": float(recoveries.mean()),
            "mean_circuit_logit_diff": float(circuit_logit_diffs.mean()),
            "accuracy": float(np.mean(circuit_logit_diffs > 0)),
            "prompt_results": prompt_results
        }

    def greedy_prune(self, edges, threshold, batch_size, min_batch_size):
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid recovery threshold.")

        if not 1 <= min_batch_size <= batch_size:
            raise ValueError("Invalid batch sizes.")

        sorted_edges = sorted(edges, key=lambda item: abs(item[1]))
        ordered_edges = [tuple(edge) for edge, score in sorted_edges]

        retained_edges = set(ordered_edges)
        total_edges = len(retained_edges)

        if total_edges != len(ordered_edges):
            raise ValueError("Duplicate edges detected.")

        self.num_evals = 0
        pruning_history = []

        current_metric = self.evaluate_edge_set(retained_edges)
        current_recovery = current_metric["mean_recovery"]

        if not np.isclose(current_recovery, 1.0, atol=1e-4):
            raise RuntimeError(f"Full circuit recovery should be 1.0, " f"got {current_recovery:.6f}")

        print(f"Starting greedy pruning")
        print(f"Recovery threshold: {threshold:.2%}")
        print(f"Initial batch size: {batch_size}")

        pruning_history.append({
            "evaluation": self.num_evals,
            "retained_edges": total_edges,
            "removed_edges": 0,
            "recovery": current_recovery,
            "accepted": True
        })

        def remove_batch(candidate_edges):
            nonlocal retained_edges
            nonlocal current_metric
            nonlocal current_recovery

            candidate_edges = [edge for edge in candidate_edges if edge in retained_edges]

            if not candidate_edges:
                return

            candidate_set = set(candidate_edges)

            unpruned_edges = retained_edges - candidate_set
            unpruned_metric = self.evaluate_edge_set(unpruned_edges)

            unpruned_recovery = unpruned_metric["mean_recovery"]
            accepted = (np.isfinite(unpruned_recovery) and unpruned_recovery >= threshold)

            pruning_history.append({
                "evaluation": self.num_evals,
                "attempted_removal": len(candidate_edges),
                "candidate_edges": candidate_edges,
                "unpruned_retained_edges": len(unpruned_edges),
                "unpruned_recovery": unpruned_recovery,
                "accepted": bool(accepted)
            })

            if accepted:
                retained_edges = unpruned_edges
                current_metric = unpruned_metric
                current_recovery = unpruned_recovery

                return

            # Removal fails
            if len(candidate_edges) <= min_batch_size:
                return

            mid = len(candidate_edges)//2
            left = candidate_edges[:mid]
            right = candidate_edges[mid:]

            remove_batch(left)
            remove_batch(right)

        for start in range(0, total_edges, batch_size):
            end = min(start+batch_size, total_edges)
            candidate_batch = ordered_edges[start:end]
            remove_batch(candidate_batch)

        final_metric = self.evaluate_edge_set(retained_edges)
        removed_edges = set(ordered_edges)-retained_edges
        final_result = {
            "threshold": threshold,
            "total_edges": total_edges,

            "num_retained_edges": len(retained_edges),
            "num_removed_edges": len(removed_edges),
            "mean_recovery": final_metric[ "mean_recovery"],
            "mean_circuit_logit_diff": final_metric["mean_circuit_logit_diff"],
            "accuracy": final_metric["accuracy"],
            "num_evaluations": self.num_evals,
            "pruning_history": pruning_history
        }

        print("Greedy pruning completed")
        print(f"Threshold: {threshold:.2%}")
        print(f"Retained edges: {len(retained_edges)}")
        print(f"Removed edges: {len(removed_edges)}")
        print(f"Final recovery: "f"{final_result['mean_recovery']:.4%}")

        return final_result

    def evaluate_thresholds(self, ranked_edges, thresholds, batch_size, min_batch_size):
        all_results = {}
        for threshold in thresholds:
            result = self.greedy_prune(ranked_edges,threshold, batch_size, min_batch_size)
            all_results[threshold] = result
        return all_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate EAP pruning.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the model checkpoint.")
    parser.add_argument("--eap_path", type=str, required=True, help="Path to the EAP edges file.")

    args = parser.parse_args()

    batch_size = 500
    min_batch_size =1
    thresholds = [0.95, 0.90, 0.80]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(args.checkpoint)
    config._attn_implementation = "eager"
    model = GPT2LMHeadModel.from_pretrained(args.checkpoint, config=config).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model.eval()

    evaluator = EapRevPrune(model, tokenizer, device)

    eap_results = torch.load(args.eap_path, map_location="cpu")
    ranked_edges = eap_results["ranked_edges"]

    print(f"Loaded {len(ranked_edges)} edges from {args.eap_path}")

    prompts = [
            "When John and Mary went to the shops, John gave the bag to",
            "When John and Mary went to the shops, Mary gave the bag to",
            "When Tom and James went to the park, James gave the ball to",
            "When Tom and James went to the park, Tom gave the ball to",
            "When Dan and Sid went to the shops, Sid gave an apple to",
            "When Dan and Sid went to the shops, Dan gave an apple to",
            "After Martin and Amy went to the park, Amy gave a drink to",
            "After Martin and Amy went to the park, Martin gave a drink to",
        ]
        
    answers = [
        (" Mary", " John"),
        (" John", " Mary"),
        (" Tom", " James"),
        (" James", " Tom"),
        (" Dan", " Sid"),
        (" Sid", " Dan"),
        (" Martin", " Amy"),
        (" Amy", " Martin"),
    ]

    dataset = load_dataset("ioi", "ioi_dataset")
            
    prompt_pairs = create_ioi_prompt_pairs(dataset,tokenizer,num_pairs=100, seed=42)

    evaluator.cache_prompts(prompt_pairs)

    results = evaluator.evaluate_thresholds(ranked_edges,thresholds, batch_size, min_batch_size)

    print("\nFinal aggregated greedy pruning results")

    for threshold, result in sorted(results.items(), reverse=True):
        print(
            f"Threshold={threshold:.0%} | "
            f"Retained={result['num_retained_edges']:5d} | "
            f"Removed={result['num_removed_edges']:5d} | "
            f"Recovery={result['mean_recovery']:.2%} | "
            f"Accuracy={result['accuracy']:.2%} | "
            f"Evaluations={result['num_evaluations']}"
        )

