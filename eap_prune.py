import argparse
from collections import defaultdict

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer
from bcos_lm.gpt2 import GPT2LMHeadModel
import numpy as np
from utils import load_dataset, create_ioi_prompt_pairs

class EapPrune:
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

        self.model.to(self.device)
        self.model.eval()

        self.layer = model.config.num_hidden_layers
        self.heads = model.config.num_attention_heads
        self.dim = model.config.hidden_size
        self.head_dim = self.dim // self.heads

        self.handles = []

    def tokenize(self, prompt):
        return self.tokenizer(prompt, return_tensors="pt").to(self.device)

    def get_target_id(self, target):
        ids = self.tokenizer.encode(" " + target.strip(), add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Target '{target}' should correspond to a single token, but got {len(ids)} tokens.")
        return ids[0]

    def logit_diff(self, logits, correct_id, incorrect_id):
        next_token_logits = logits[:, -1, :]
        return (next_token_logits[:, correct_id] - next_token_logits[:, incorrect_id]).mean()

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    @torch.no_grad()
    def get_logit_diff(self, prompt, correct_id, incorrect_id):
        tokens = self.tokenize(prompt)
        logits = self.model(**tokens).logits
        return self.logit_diff(logits, correct_id, incorrect_id).item()
    
    @torch.no_grad()
    def capture_c_proj_inputs(self, prompt):
        activations = {}

        def make_hook(layer):
            def hook(module, inputs):
                activations[layer] = inputs[0].detach().clone()
            return hook

        try:
            for layer in range(self.layer):
                module = self.model.transformer.h[layer].attn.c_proj
                handle = module.register_forward_pre_hook(make_hook(layer))
                self.handles.append(handle)

            tokens = self.tokenize(prompt)
            self.model(**tokens, use_cache=False)
        finally:
            self.remove_hooks()

        return activations

    def build_edge_mask(self, edges):
        edge_mask = {}
        for receiver_layer in range(self.layer):
            for sender_layer in range(receiver_layer):
                edge_mask[(sender_layer, receiver_layer)] = (
                    torch.zeros(self.heads, self.heads, dtype=torch.bool, device=self.device)
                )

        for edge in edges:
            sl, sh, rl, rh = edge
            if not(0<=sl<rl< self.layer):
                raise ValueError(f"Invalid edge {edge}")
            if not(0<=sh<self.heads and 0<=rh<self.heads):
                raise ValueError(f"Invalid edge {edge}")
            edge_mask[(sl, rl)][sh, rh] = True

        return edge_mask

    @torch.no_grad()
    def evaluate_circuit(self, clean_prompt, corrupted_cache, edges, correct_id, incorrect_id):
        edge_mask = self.build_edge_mask(edges)
        current_sender_cache = {}
        residual_cache = {}

        # Capturing the current sender activations.
        def make_sender_hook(layer):
            def hook(module, inputs):
                current_sender_cache[layer]= inputs[0].detach().clone()
            return hook

        # Capturing the residual before LN
        def make_residual_hook(layer):
            def hook(module, inputs):
                residual_cache[layer] = inputs[0].detach().clone()
            return hook

        def make_receiver_hook(receiver_layer):
            def hook(module,inputs, output):
                if receiver_layer == 0:
                    return output
                block = self.model.transformer.h[receiver_layer]
                residual = residual_cache[receiver_layer]
                batch, seq_len, d_model = residual.shape

                receiver_residuals = residual.unsqueeze(0).expand(self.heads, batch, seq_len, d_model).clone()
                for sender_layer in range(receiver_layer):
                    sender_block = self.model.transformer.h[sender_layer]
                    c_proj = sender_block.attn.c_proj
                    sender_cache = current_sender_cache[sender_layer]
                    corrupt_cache = corrupted_cache[sender_layer]

                    if sender_cache.shape != corrupt_cache.shape:
                        raise ValueError(f"Shape mismatch between sender_cache {sender_cache.shape} and corrupted_cache {corrupt_cache.shape} at layer {sender_layer}")

                    current_heads = sender_cache.reshape(batch, seq_len, self.heads, self.head_dim)
                    corrupt_heads = corrupt_cache.reshape(batch, seq_len, self.heads, self.head_dim)

                    mask = edge_mask[(sender_layer, receiver_layer)]
                    if mask.all():
                        continue
                    mask = mask.T[:,None,None,:,None] # shape is (receiver_heads, 1, 1, sender_heads, 1)

                    hybrid_heads = torch.where(mask, current_heads.unsqueeze(0), corrupt_heads.unsqueeze(0))
                    hybrid_heads = hybrid_heads.reshape(self.heads*batch, seq_len, d_model)

                    hybrid_projections = c_proj.forward(hybrid_heads).reshape(self.heads,batch,seq_len, d_model)
                    current_projection = c_proj.forward(sender_cache)
                    receiver_residuals += hybrid_projections - current_projection.unsqueeze(0)

                receiver_residuals = (receiver_residuals.reshape(self.heads *batch, seq_len, d_model))
                norm_residuals = block.ln_1.forward(receiver_residuals)
                qkv = module.forward(norm_residuals)
                qkv = qkv.reshape(self.heads, batch, seq_len, 3, self.heads, self.head_dim)
                patched_qkv = torch.empty_like(output).reshape(batch,seq_len, 3, self.heads, self.head_dim)

                for receiver_head in range(self.heads):
                    patched_qkv[:,:, :, receiver_head, :] = qkv[receiver_head, :, :, :, receiver_head, :]

                return patched_qkv.reshape_as(output)
            return hook

        try:
            for layer in range(self.layer):
                block = self.model.transformer.h[layer]
                self.handles.append(block.attn.c_proj.register_forward_pre_hook(make_sender_hook(layer)))
                self.handles.append(block.ln_1.register_forward_pre_hook(make_residual_hook(layer)))

                if layer>0:
                    self.handles.append(block.attn.c_attn.register_forward_hook(make_receiver_hook(layer)))

            tokens = self.tokenize(clean_prompt)
            output = self.model(**tokens, use_cache=False)
            circuit_logit_diff = self.logit_diff(output.logits, correct_id, incorrect_id).item()
        finally:
            self.remove_hooks()

        return circuit_logit_diff

    def evaluate_top_k(self, prompt_pairs, edges, k_values):
        results = defaultdict(list)

        for i, pair in enumerate(prompt_pairs):
            print(f"Evaluating prompt pair {i+1}/{len(prompt_pairs)}")
            clean_prompt = pair["clean"]
            corrupted_prompt = pair["corrupted"]

            correct_id = self.get_target_id(pair["correct"])
            incorrect_id = self.get_target_id(pair["incorrect"])

            clean_tokens = self.tokenize(clean_prompt)
            corrupted_tokens = self.tokenize(corrupted_prompt)

            assert clean_tokens.input_ids.shape == corrupted_tokens.input_ids.shape, "Clean and corrupted prompts must have the same length."

            clean_logit_diff = self.get_logit_diff(clean_prompt, correct_id, incorrect_id)
            corrupted_logit_diff = self.get_logit_diff(corrupted_prompt, correct_id, incorrect_id)

            gap = clean_logit_diff - corrupted_logit_diff

            print(f"Clean logit diff: {clean_logit_diff:.4f}")
            print(f"Corrupted logit diff: {corrupted_logit_diff:.4f}")
            print(f"Gap: {gap:.4f}")

            corrupted_cache = self.capture_c_proj_inputs(corrupted_prompt)

            for k in k_values:
                if not 0 <= k <= len(edges):
                    raise ValueError(f"k={k} is out of bounds for the number of edges {len(edges)}")
                selected_edges = {
                    edge for edge,score in edges[:k]
                }
                circuit_logit_diff = self.evaluate_circuit(
                    clean_prompt,
                    corrupted_cache,
                    selected_edges,
                    correct_id,
                    incorrect_id
                )

                recovery = (circuit_logit_diff - corrupted_logit_diff) / gap if gap != 0 else 0.0
                results[k].append({
                    "prompt_id": i,
                    "clean_logit_diff": clean_logit_diff,
                    "corrupted_logit_diff": corrupted_logit_diff,
                    "circuit_logit_diff": circuit_logit_diff,
                    "recovery": recovery
                })

                print(
                    f"k={k:5d} | "
                    f"Circuit LD={circuit_logit_diff:8.4f} | "
                    f"Recovery={recovery:8.4f} | "
                    f"{recovery * 100:7.2f}%"
                )

        return dict(results)

    def aggregate_results(results):
        final ={}
        for k, prompt_results in sorted(results.items()):
            recoveries = np.array([
                result["recovery"]
                for result in prompt_results
            ])

            circuit_logit_diffs = np.array([
                result["circuit_logit_diff"]
                for result in prompt_results
            ])

            final[k]={
                "mean_recovery": float(recoveries.mean()),
                "mean_circuit_logit_diff": float(circuit_logit_diffs.mean()),
                "num_prompts": len(recoveries)
            }

        return final

def create_prompt_pairs(prompts, answers):
    assert len(prompts) == len(answers)
    assert len(prompts) % 2 == 0

    prompt_pairs = []

    for i in range(0, len(prompts), 2):

        clean_prompt = prompts[i]
        corrupted_prompt = prompts[i + 1]

        correct_clean, incorrect_clean = answers[i]
        correct_corrupt, incorrect_corrupt = answers[i + 1]

        assert correct_clean == incorrect_corrupt
        assert incorrect_clean == correct_corrupt

        prompt_pairs.append({
            "clean": clean_prompt,
            "corrupted": corrupted_prompt,
            "correct": correct_clean.strip(),
            "incorrect": incorrect_clean.strip(),
        })

    return prompt_pairs

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate EAP pruning.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the model checkpoint.")
    parser.add_argument("--eap_path", type=str, required=True, help="Path to the EAP edges file.")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(args.checkpoint)
    config._attn_implementation = "eager"
    model = GPT2LMHeadModel.from_pretrained(args.checkpoint, config=config).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model.eval()

    evaluator = EapPrune(model, tokenizer, device)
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

    k_values = [1, 5, 10, 20, 50, 100, 200, 500, len(ranked_edges)]

    results = evaluator.evaluate_top_k(prompt_pairs, ranked_edges, k_values)
    final_results = EapPrune.aggregate_results(results)

    print("\nFinal aggregated results:")
    for k, metrics in final_results.items():
        print(f"k={k:5d} | Mean Recovery={metrics['mean_recovery']:.4f} | "
              f"Mean Circuit LD={metrics['mean_circuit_logit_diff']:.4f} | "
              f"Num Prompts={metrics['num_prompts']}")




