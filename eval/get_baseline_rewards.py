#!/usr/bin/env python3
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification, AutoModelForCausalLM, LlamaModel, LlamaConfig, PreTrainedModel, LlamaTokenizer
import math
import time
import os
import argparse
from tqdm import tqdm
import sys
from typing import Optional, List
from huggingface_hub import snapshot_download
import json
import torch
import torch.nn as nn

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils import *


class LlamaRewardModel(PreTrainedModel):
    config_class = LlamaConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = LlamaModel(config)
        self.regression_head = nn.Linear(self.config.hidden_size, 1, bias=False)

    def forward(  # args are the same as LlamaForCausalLM
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        transformer_outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
        )

        hidden_states = transformer_outputs[0]
        rewards = self.regression_head(hidden_states).squeeze(-1)

        ends = attention_mask.cumsum(dim=1).argmax(dim=1).view(-1, 1)
        rewards = torch.gather(rewards, 1, ends)

        return rewards


class GPTRewardModel(nn.Module):
    def __init__(self, model_path, torch_dtype=torch.bfloat16):
        super().__init__()
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch_dtype)
        self.config = model.config
        self.config.n_embd = self.config.hidden_size if hasattr(self.config, "hidden_size") else self.config.n_embd
        # Keep only the transformer backbone to avoid duplicate module registration in FLOPs profilers.
        self.transformer = model.model
        self.v_head = nn.Linear(self.config.n_embd, 1, bias=False, dtype=torch_dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer.pad_token = self.tokenizer.unk_token
        self.PAD_ID = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.encode(self.tokenizer.pad_token, add_special_tokens=False)[-1]

    def get_device(self):
        return next(self.transformer.parameters()).device

    def forward(
        self,
        input_ids=None,
        past_key_values=None,
        attention_mask=None,
        position_ids=None,
    ):
        """
        input_ids, attention_mask: torch.Size([bs, seq_len])
        return: scores: List[bs]
        """
        bs = input_ids.shape[0]
        transformer_outputs = self.transformer(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        hidden_states = transformer_outputs[0]
        scores = []
        rewards = self.v_head(hidden_states).squeeze(-1)
        for i in range(bs):
            if attention_mask is not None:
                active = attention_mask[i].nonzero(as_tuple=True)[0]
                last_idx = int(active[-1].item()) if active.numel() > 0 else input_ids.shape[1] - 1
            else:
                c_inds = (input_ids[i] == self.PAD_ID).nonzero(as_tuple=True)[0]
                last_idx = int(c_inds[0].item()) - 1 if c_inds.numel() > 0 else input_ids.shape[1] - 1
            scores.append(rewards[i, max(last_idx, 0)])
        return scores


def parse_args():
    """
    Parses command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Loads a JSON file containing samples, computes rewards using a reward model, and outputs a new JSON file with a 'score' field."
    )
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")
    parser.add_argument("--reward_name_or_path", type=str,
                        required=True,
                        help="Path or name of the reward model.")
    parser.add_argument("--dataset", type=str,
                        required=True,
                        help="Dataset name (for loading samples).")
    parser.add_argument("--input_file", type=str,
                        required=True,
                        help="Path to the input JSON file containing the samples.")
    parser.add_argument("--output_file", type=str,
                        default=None,
                        help="Path to the output JSON file with updated samples.")
    parser.add_argument("--max_samples", type=int,
                        default=None,
                        help="Maximum number of samples to process.")
    parser.add_argument("--model_type", type=str,
                        choices=["Eurus", "Skywork", "Ultra", "Starling", "Deepseek", "Shepherd"], required=True,
                        help="Model type (for formatting answer).")
    parser.add_argument("--shepherd_mode", type=str,
                        choices=["prm_min", "prm_prod", "orm"], default="prm_min",
                        help="Scoring mode for Math-Shepherd: step-level PRM (prm_min/prm_prod) or end-of-response ORM (orm).")

    return parser.parse_args()


def _find_marker_end_positions(token_ids, marker, start_index=0):
    m = len(marker)
    positions = []
    i = max(start_index, 0)
    while i <= len(token_ids) - m:
        if token_ids[i:i + m] == marker:
            positions.append(i + m - 1)
            i += m
        else:
            i += 1
    return positions


def compute_reward(sample, model, tokenizer, instruction, device, model_type, shepherd_mode="orm"):
    """
    Computes the reward score for a given sample.
    """
    prompt = instruction + sample["prompt"]
    response = sample["response"]

    if model_type == "Skywork":
        conversation = [{"content": prompt, "role": "user"}, {"content": response, "role": "assistant"}]
        input_ids = tokenizer.apply_chat_template(conversation, return_tensors="pt").to(device)
    elif model_type == "Eurus":
        input_text = f"[INST] {prompt} [/INST] {response}"
        inputs = tokenizer(input_text, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
    elif model_type == "Ultra":
        input_text = f"Human: {prompt}\n\nAssistant: {response}"
        inputs = tokenizer(input_text, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
    elif model_type == "Starling":
        input_text = f"<s>[INST] {prompt} </s> [/INST] {response}</s>"
        inputs = tokenizer(input_text, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
    elif model_type == "Deepseek":
        variants = []
        for sign in ("+", "-"):
            conversation = [{"content": prompt + " " + response, "role": "user"},
                            {"content": sign, "role": "assistant"}]
            ids = tokenizer.apply_chat_template(conversation, return_tensors="pt")
            if hasattr(ids, "input_ids"):
                ids = ids.input_ids
            variants.append(ids)
        plus, minus = variants
        if plus.ndim != 2 or plus.size(0) != 1 or plus.shape != minus.shape:
            raise ValueError("Reward completions must have the same token shape")
        changed = (plus[0] != minus[0]).nonzero(as_tuple=True)[0]
        if changed.numel() != 1 or changed.item() < 1:
            raise ValueError("Expected one distinct reward token following a shared prefix")
        position = int(changed.item())
        candidate_tokens = [int(ids[0, position]) for ids in variants]
        for token, sign in zip(candidate_tokens, ("+", "-")):
            if tokenizer.decode([token], skip_special_tokens=False).strip() != sign:
                raise ValueError("Unexpected sign in rendered reward template")
        input_ids = plus.to(device)
    elif model_type == "Shepherd":
        candidate_tokens = tokenizer.encode("+ -", add_special_tokens=False)
        if len(candidate_tokens) != 2 or len(set(candidate_tokens)) != 2:
            raise ValueError("Expected two distinct Shepherd score IDs")
        for token, sign in zip(candidate_tokens, ("+", "-")):
            if tokenizer.decode([token], skip_special_tokens=False).strip() != sign:
                raise ValueError("Unexpected Shepherd score token")
        marker = tokenizer.encode("ки", add_special_tokens=False)
        if not marker:
            raise ValueError("Empty Shepherd marker")
        steps = sample.get("steps")
        use_prm = shepherd_mode in ("prm_min", "prm_prod") and isinstance(steps, list) and len(steps) > 0
        if use_prm:
            step_text = "\n".join(f"{s.strip()} ки" for s in steps if isinstance(s, str) and s.strip())
            prompt_ids = tokenizer.encode(prompt)
            encoded = tokenizer.encode(f"{prompt} {step_text}")
            input_ids = torch.tensor([encoded], device=device)
            marker_positions = _find_marker_end_positions(encoded, marker, start_index=len(prompt_ids))
            if not marker_positions:
                raise ValueError("Shepherd step markers missing or split incorrectly")
        else:
            encoded = tokenizer.encode(f"{prompt} {response} ки")
            input_ids = torch.tensor([encoded], device=device)
            if input_ids[0, -len(marker):].tolist() != marker:
                raise ValueError("Shepherd final marker missing or split incorrectly")
            marker_positions = None
    else:
        raise ValueError(f"Unknown model type: {model_type}")


    with torch.no_grad():
        if model_type in ["Eurus", "Ultra"]:
            score_value = model(**inputs).item()
        elif model_type == "Skywork":
            score_value = model(input_ids).logits[0][0].item()
        elif model_type == "Starling":
            score_value = model(**inputs)[0].item()
        elif model_type == "Deepseek":
            # A causal LM predicts a token from the preceding position.
            logits = model(input_ids).logits[:, position - 1, candidate_tokens]
            score_value = logits.softmax(dim=-1)[:, 0].item()  # 0 means the prob of + (1 mean -)
        elif model_type == "Shepherd":
            logits = model(input_ids).logits[:, :, candidate_tokens]
            scores = logits.softmax(dim=-1)[:, :, 0]
            if marker_positions is not None:
                step_scores = [scores[0, pos].item() for pos in marker_positions]
                if shepherd_mode == "prm_prod":
                    score_value = math.prod(step_scores)
                else:
                    score_value = min(step_scores)
            else:
                # An answer may contain additional markers. Only score the appended one.
                score_value = scores[0, -1].item()
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    return score_value



def process_samples(args, model, tokenizer, samples, instruction, device):
    """
    Processes each sample in the list and computes the reward.
    """
    total_time = 0.0
    updated_samples = []

    for sample in tqdm(samples, desc="Processing samples"):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        score = compute_reward(
            sample, model, tokenizer, instruction, device, args.model_type,
            shepherd_mode=getattr(args, "shepherd_mode", "orm"),
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_time += time.perf_counter() - start_time

        sample["score"] = score
        updated_samples.append(sample)

        if args.max_samples is not None and len(updated_samples) >= args.max_samples:
            break

    print(f"Baseline scoring from text (excluding load and generation): {total_time:.4f} seconds")
    return updated_samples


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.output_file is None:
        args.output_file = os.path.splitext(args.input_file)[0] + f"_with_rewards_orm{args.reward_name_or_path.replace('/', '_')}.jsonl"

    instruction = get_instruction(args.dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = load_data(args.input_file)

    print(f"Loaded {len(samples)} samples")

    print("Loading reward model and tokenizer...")

    if args.model_type == "Eurus":
        tokenizer = AutoTokenizer.from_pretrained(args.reward_name_or_path)
        model = AutoModel.from_pretrained(
            args.reward_name_or_path, torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )
    elif args.model_type == "Skywork":
        tokenizer = AutoTokenizer.from_pretrained(args.reward_name_or_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.reward_name_or_path, torch_dtype=torch.bfloat16,
            trust_remote_code=True, attn_implementation="flash_attention_2", num_labels=1
        )
    elif args.model_type == "Ultra":
        tokenizer = LlamaTokenizer.from_pretrained(args.reward_name_or_path)
        model = LlamaRewardModel.from_pretrained(args.reward_name_or_path, torch_dtype=torch.bfloat16)
    elif args.model_type == "Starling":
        model = GPTRewardModel("meta-llama/Llama-2-7b-chat-hf", torch_dtype=torch.bfloat16)
        tokenizer = model.tokenizer
        tokenizer.truncation_side = "left"

        directory = snapshot_download(args.reward_name_or_path)
        checkpoint = None
        for fpath in os.listdir(directory):
            if fpath.endswith(".pt") or fpath.endswith("model.bin"):
                checkpoint = os.path.join(directory, fpath)
                break
        if checkpoint is None:
            raise FileNotFoundError(f"No checkpoint found in {directory}")

        state = torch.load(checkpoint, map_location="cpu")
        load_res = model.load_state_dict(state, strict=False)
        print(f"Starling load_state_dict: missing={len(load_res.missing_keys)}, unexpected={len(load_res.unexpected_keys)}")
        model.eval().requires_grad_(False)
    elif args.model_type in ["Deepseek", "Shepherd"]:
        tokenizer = AutoTokenizer.from_pretrained(args.reward_name_or_path)
        model = AutoModelForCausalLM.from_pretrained(
            args.reward_name_or_path, torch_dtype=torch.bfloat16,
            device_map="auto",
        ).eval()    
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Reward model parameter count: {num_params}")

    if args.model_type not in ("Deepseek", "Shepherd"):
        model.to(device)
    model.eval()

    updated_samples = process_samples(args, model, tokenizer, samples, instruction, device)

    with open(args.output_file, "w", encoding="utf-8") as outfile:
        for sample in updated_samples:
            outfile.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"Processing complete. Output saved to {args.output_file}")


if __name__ == "__main__":
    main()
