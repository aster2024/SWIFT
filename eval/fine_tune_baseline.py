import argparse
import os
import json
import math
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from transformers import AutoTokenizer, AutoModel
from peft import LoraConfig, get_peft_model, PeftModel
import numpy as np
import sys

# Ensure the utility functions from the parent directory can be imported
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils import *


class PairwiseRewardTrainDataset(Dataset):
    """
    Dataset for training a reward model with pairwise preference data.
    Reads records containing "prompt", "completions", and "correctness".
    """

    def __init__(self, file_path, tokenizer, max_length=2048, instruction="", max_train_samples=None,
                 pair_mode="one_per_problem", records=None):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length

        data = records if records is not None else load_data(file_path)

        num_processed_samples = 0
        for sample in data:
            if max_train_samples and num_processed_samples >= max_train_samples:
                break

            prompt = sample.get("prompt", "")
            completions = sample.get("completions", [])
            correctness_list = sample.get("correctness", [])
            if len(completions) != len(correctness_list):
                raise ValueError(
                    f"Completion count ({len(completions)}) != correctness count ({len(correctness_list)})"
                )

            correct_completions = [comp for comp, corr in zip(completions, correctness_list) if corr]
            incorrect_completions = [comp for comp, corr in zip(completions, correctness_list) if not corr]

            if correct_completions and incorrect_completions:
                if pair_mode == "one_per_problem":
                    chosen_list = [random.choice(correct_completions)]
                elif pair_mode == "all_positive":
                    chosen_list = correct_completions
                else:
                    raise ValueError(f"Unknown pair_mode: {pair_mode}")
                for chosen_comp in chosen_list:
                    rejected_comp = random.choice(incorrect_completions)
                    chosen_text = f"[INST] {instruction + prompt} [/INST] {chosen_comp}"
                    rejected_text = f"[INST] {instruction + prompt} [/INST] {rejected_comp}"
                    self.samples.append({"chosen_text": chosen_text, "rejected_text": rejected_text})

            num_processed_samples += 1

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]

        # Tokenize both the chosen and rejected texts
        tokenized_chosen = self.tokenizer(
            item["chosen_text"],
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        tokenized_rejected = self.tokenizer(
            item["rejected_text"],
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            "chosen_input_ids": tokenized_chosen["input_ids"].squeeze(0),
            "chosen_attention_mask": tokenized_chosen["attention_mask"].squeeze(0),
            "rejected_input_ids": tokenized_rejected["input_ids"].squeeze(0),
            "rejected_attention_mask": tokenized_rejected["attention_mask"].squeeze(0)
        }


class RewardEvalDataset(Dataset):
    """
    Each JSONL line should have keys:
        "task", "idx", "prompt", "response", "steps", "extracted_output",
        "reference", "correctness"
    The input text is formulated as:
        "[INST] {prompt} [/INST] {response}"
    """

    def __init__(self, file_path, tokenizer, max_length=2048, instruction="", max_eval_samples=None):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.instruction = instruction
        data = load_data(file_path)
        for i, sample in enumerate(data):
            if max_eval_samples and i >= max_eval_samples:
                break

            self.samples.append(sample)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        prompt = sample.get("prompt", "")
        response = sample.get("response", "")
        input_text = f"[INST] {self.instruction + prompt} [/INST] {response}"
        tokenized = self.tokenizer(
            input_text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        # Save tokenized output in the sample for use during evaluation.
        sample["tokenized"] = {
            "input_ids": tokenized["input_ids"].squeeze(0),
            "attention_mask": tokenized["attention_mask"].squeeze(0)
        }
        return sample


def pairwise_train_collate_fn(batch):
    """
    Pads variable-length sequences for pairwise training.
    It handles both chosen and rejected inputs separately.
    """
    # Create lists for each part of the paired data
    chosen_ids_list = [item["chosen_input_ids"] for item in batch]
    chosen_mask_list = [item["chosen_attention_mask"] for item in batch]
    rejected_ids_list = [item["rejected_input_ids"] for item in batch]
    rejected_mask_list = [item["rejected_attention_mask"] for item in batch]

    # Pad each list of tensors
    chosen_ids_padded = torch.nn.utils.rnn.pad_sequence(chosen_ids_list, batch_first=True, padding_value=0)
    chosen_mask_padded = torch.nn.utils.rnn.pad_sequence(chosen_mask_list, batch_first=True, padding_value=0)
    rejected_ids_padded = torch.nn.utils.rnn.pad_sequence(rejected_ids_list, batch_first=True, padding_value=0)
    rejected_mask_padded = torch.nn.utils.rnn.pad_sequence(rejected_mask_list, batch_first=True, padding_value=0)

    return {
        "chosen_input_ids": chosen_ids_padded,
        "chosen_attention_mask": chosen_mask_padded,
        "rejected_input_ids": rejected_ids_padded,
        "rejected_attention_mask": rejected_mask_padded
    }


def eval_collate_fn(batch):
    """
    Pads sequences for evaluation and returns the original sample dicts.
    """
    input_ids_list = [item["tokenized"]["input_ids"] for item in batch]
    attention_mask_list = [item["tokenized"]["attention_mask"] for item in batch]
    samples = batch  # preserve original sample dicts
    input_ids_padded = torch.nn.utils.rnn.pad_sequence(input_ids_list, batch_first=True, padding_value=0)
    attention_mask_padded = torch.nn.utils.rnn.pad_sequence(attention_mask_list, batch_first=True, padding_value=0)
    return {"input_ids": input_ids_padded, "attention_mask": attention_mask_padded, "samples": samples}


def _detect_reward_head_modules(model):
    candidates = ("regression_head", "v_head", "score")
    return [name for name in candidates if hasattr(model, name)]


def _split_prompt_records(records, ratio, seed):
    if ratio is None or ratio == 0:
        return records, []
    if not 0 < ratio < 1:
        raise ValueError("train_val_split_ratio must be in [0, 1)")
    groups = {}
    for row, record in enumerate(records):
        prompt = record.get("prompt", "")
        groups.setdefault(prompt, []).append(row)
    cut = int(len(groups) * (1 - ratio))
    if cut == 0 or cut == len(groups):
        raise ValueError("Need at least one distinct prompt in each split")
    order = torch.randperm(len(groups), generator=torch.Generator().manual_seed(seed)).tolist()
    grouped_rows = list(groups.values())
    train_idx = [r for idx in order[:cut] for r in grouped_rows[idx]]
    val_idx = [r for idx in order[cut:] for r in grouped_rows[idx]]
    return [records[i] for i in train_idx], [records[i] for i in val_idx]


def _compute_eurus_loss(chosen_rewards, rejected_rewards):
    margins = chosen_rewards - rejected_rewards
    loss_bt = -torch.nn.functional.logsigmoid(margins).mean()
    loss_dr_chosen = -torch.nn.functional.logsigmoid(chosen_rewards).mean()
    loss_dr_rejected = -torch.nn.functional.logsigmoid(-rejected_rewards).mean()
    return loss_bt + loss_dr_chosen + loss_dr_rejected


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    instruction = get_instruction(args.dataset)

    tokenizer = AutoTokenizer.from_pretrained(args.reward_name_or_path)

    all_records = load_data(args.train_file)
    if args.max_train_samples is not None:
        all_records = all_records[:args.max_train_samples]
    train_records, val_records = _split_prompt_records(all_records, args.train_val_split_ratio, args.seed)

    train_dataset = PairwiseRewardTrainDataset(
        args.train_file, tokenizer, max_length=args.max_length, instruction=instruction,
        pair_mode=args.pair_mode, records=train_records,
    )
    train_dataloader = DataLoader(train_dataset, batch_size=max(args.batch_size, 1),
                                  shuffle=True, collate_fn=pairwise_train_collate_fn)
    val_dataloader = None
    if val_records:
        val_dataset = PairwiseRewardTrainDataset(
            args.train_file, tokenizer, max_length=args.max_length, instruction=instruction,
            pair_mode=args.pair_mode, records=val_records,
        )
        if len(val_dataset) > 0:
            val_dataloader = DataLoader(val_dataset, batch_size=max(args.batch_size, 1),
                                        shuffle=False, collate_fn=pairwise_train_collate_fn)

    model = AutoModel.from_pretrained(
        args.reward_name_or_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )

    head_modules = _detect_reward_head_modules(model)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        modules_to_save=head_modules or None,
        lora_dropout=0.0,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model = model.to(device).to(torch.bfloat16)
    model.train()

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    trainable_keys = {name for name, p in model.named_parameters() if p.requires_grad}
    best_val_loss = float("inf")
    best_state = None
    patience = 3
    patience_counter = 0

    print("Starting training with pairwise preference loss...")
    for epoch in range(args.num_epochs):
        total_loss = 0.0
        progress = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{args.num_epochs}")
        for batch in progress:
            optimizer.zero_grad()

            chosen_input_ids = batch["chosen_input_ids"].to(device)
            chosen_attention_mask = batch["chosen_attention_mask"].to(device)
            rejected_input_ids = batch["rejected_input_ids"].to(device)
            rejected_attention_mask = batch["rejected_attention_mask"].to(device)

            chosen_rewards = model(input_ids=chosen_input_ids, attention_mask=chosen_attention_mask).squeeze(-1)
            rejected_rewards = model(input_ids=rejected_input_ids, attention_mask=rejected_attention_mask).squeeze(-1)

            loss = _compute_eurus_loss(chosen_rewards, rejected_rewards)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            progress.set_postfix({"Loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / max(len(train_dataloader), 1)
        print(f"Epoch {epoch + 1} average loss: {avg_loss:.4f}")

        if val_dataloader is not None:
            model.eval()
            val_loss_sum, val_pairs = 0.0, 0
            with torch.no_grad():
                for batch in val_dataloader:
                    chosen_input_ids = batch["chosen_input_ids"].to(device)
                    chosen_attention_mask = batch["chosen_attention_mask"].to(device)
                    rejected_input_ids = batch["rejected_input_ids"].to(device)
                    rejected_attention_mask = batch["rejected_attention_mask"].to(device)
                    chosen_rewards = model(input_ids=chosen_input_ids, attention_mask=chosen_attention_mask).squeeze(-1)
                    rejected_rewards = model(input_ids=rejected_input_ids, attention_mask=rejected_attention_mask).squeeze(-1)
                    loss = _compute_eurus_loss(chosen_rewards, rejected_rewards)
                    bs = chosen_input_ids.size(0)
                    val_loss_sum += loss.item() * bs
                    val_pairs += bs
            avg_val = val_loss_sum / max(val_pairs, 1)
            print(f"Epoch {epoch + 1} validation loss: {avg_val:.4f} (n={val_pairs})")
            model.train()
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                patience_counter = 0
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                    if k in trainable_keys
                }
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping triggered at epoch {epoch + 1}")
                    break

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)

    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    print(f"Fine tuned LoRA parameters saved to {args.output_dir}")


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    instruction = get_instruction(args.dataset)

    tokenizer = AutoTokenizer.from_pretrained(args.reward_name_or_path)

    eval_dataset = RewardEvalDataset(args.eval_file, tokenizer, max_length=args.max_length,
                                     instruction=instruction, max_eval_samples=args.max_eval_samples)
    eval_dataloader = DataLoader(eval_dataset, batch_size=args.batch_size,
                                 shuffle=False, collate_fn=eval_collate_fn)

    model = AutoModel.from_pretrained(
        args.reward_name_or_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    model = PeftModel.from_pretrained(model, args.output_dir)
    model = model.to(device).to(torch.bfloat16)
    model.eval()

    output_file = args.output_file
    if output_file is None:
        output_file = os.path.splitext(args.eval_file)[0] + "_with_scores.jsonl"

    with open(output_file, "w", encoding="utf-8") as fout:
        progress = tqdm(eval_dataloader, desc="Evaluating")
        for batch in progress:
            with torch.no_grad():
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                rewards = model(input_ids=input_ids, attention_mask=attention_mask).squeeze(-1)
                rewards = rewards.detach().cpu().tolist()
            samples = batch["samples"]
            for sample, score in zip(samples, rewards):
                sample["score"] = score
                if "tokenized" in sample:
                    del sample["tokenized"]
                fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"Evaluation results saved to {output_file}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine tune and evaluate the reward model with PEFT LoRA using pairwise preference loss. "
                    "The base model is assumed to directly output a reward scalar without an extra regression head."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--reward_name_or_path", type=str, required=True,
                        help="Pretrained base model name or path.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (for loading samples).")
    parser.add_argument("--train_file", type=str, help="Path to the training JSONL file.")
    parser.add_argument("--eval_file", type=str, help="Path to the evaluation JSONL file.")
    parser.add_argument("--output_dir", type=str, default="model/lora_reward_model_pairwise",
                        help="Directory to save the fine tuned LoRA parameters.")
    parser.add_argument("--output_file", type=str,
                        help="Output JSONL file to save evaluation results (with added 'score' field).")
    parser.add_argument("--max_length", type=int, default=2048, help="Maximum token length.")
    parser.add_argument("--num_epochs", type=int, default=4, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size (number of pairs for training, samples for evaluation).")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="Learning rate for fine tuning.")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay for AdamW optimizer.")
    parser.add_argument("--pair_mode", type=str, choices=["one_per_problem", "all_positive"], default="one_per_problem",
                        help="Pair construction strategy per problem.")
    parser.add_argument("--train_val_split_ratio", type=float, default=0.2,
                        help="Fraction of prompt groups reserved for validation and early stopping (0 disables validation).")
    parser.add_argument("--lora_r", type=int, default=4, help="LoRA rank.")
    parser.add_argument("--lora_alpha", type=int, default=8, help="LoRA alpha scaling factor.")
    parser.add_argument("--max_train_samples", type=int, default=None, help="Maximum number of training samples.")
    parser.add_argument("--max_eval_samples", type=int, default=None, help="Maximum number of evaluation samples.")
    parser.add_argument("--do_train", action="store_true", help="Run fine tuning.")
    parser.add_argument("--do_eval", action="store_true", help="Run evaluation.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.do_train:
        if args.train_file is None:
            raise ValueError("Training file must be provided when --do_train is set.")
        train(args)
    if args.do_eval:
        if args.eval_file is None:
            raise ValueError("Evaluation file must be provided when --do_eval is set.")
        evaluate(args)


if __name__ == "__main__":
    main()
