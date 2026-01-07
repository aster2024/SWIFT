import torch
import torch.nn as nn
import random
import numpy as np
import warnings
import json
import hashlib
from torch.nn.utils.rnn import pad_sequence
import re

def segment_token_ids(full_token_id_list, boundaries):
    """
    Segment token id sequence based on boundaries.
    """
    segments = []
    for start, end in boundaries:
        segments.append(full_token_id_list[start:end])
    return segments


def _tokenize_and_find_boundaries(prompt_text, reasoning_steps, separator, tokenizer):
    """
    Render a [user, assistant] conversation with add_generation_prompt=False and compute
    model-agnostic token boundaries for the prompt and each reasoning step without
    hardcoding model-specific special tokens (fixing Mistral/Ministral </s> prefix drift).
    """
    full_assistant_answer = separator.join(reasoning_steps)
    conversation = [
        {"role": "user", "content": prompt_text},
        {"role": "assistant", "content": full_assistant_answer},
    ]
    inputs = tokenizer.apply_chat_template(
        conversation,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
    )
    full_token_ids = inputs["input_ids"][0].tolist()
    full_len = len(full_token_ids)

    prefix_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=False,
    )

    if full_text.startswith(prefix_text):
        prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
        prompt_len = min(len(prefix_ids), full_len)
        boundaries = [(0, prompt_len)]
        last_length = prompt_len
        for i in range(len(reasoning_steps)):
            if (i + 1) == len(reasoning_steps):
                current_length = full_len
            else:
                partial = separator.join(reasoning_steps[: i + 1]) + separator
                current_ids = tokenizer.encode(prefix_text + partial, add_special_tokens=False)
                current_length = min(max(len(current_ids), last_length), full_len)
            boundaries.append((last_length, current_length))
            last_length = current_length
        return conversation, inputs, full_token_ids, boundaries

    # Fallback when template prefix does not literally prefix full_text
    prompt_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    prompt_len = min(len(prompt_ids), full_len)
    boundaries = [(0, prompt_len)]
    if reasoning_steps:
        boundaries.append((prompt_len, full_len))
    return conversation, inputs, full_token_ids, boundaries


def extract_detailed_info_for_reasoning_path(prompt, instruction, reasoning_steps, separator, layers, tokenizer, model,
                                             apply_norm=False, to_cpu=True):
    """
    For a given prompt and list of reasoning steps, construct a dialogue, obtain model outputs,
    and determine token boundaries using model-agnostic conversation prefix processing.
    """
    prompt_text = instruction + prompt
    conversation, inputs, full_token_ids, boundaries = _tokenize_and_find_boundaries(
        prompt_text, reasoning_steps, separator, tokenizer
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True, use_cache=False)
    hidden_states = outputs.hidden_states

    if apply_norm:
        norm_fn = get_norm(model)
        hidden_states = tuple(norm_fn(state) for state in hidden_states)

    if layers is None:
        layers_to_save = list(range(len(hidden_states)))
    else:
        layers_to_save = layers

    selected_hidden_states = {}
    if to_cpu:
        for layer in layers_to_save:
            if layer < len(hidden_states):
                selected_hidden_states[layer] = hidden_states[layer].detach().cpu()
            else:
                selected_hidden_states[layer] = None

        segments = segment_token_ids(full_token_ids, boundaries)

        detailed_info = {
            "conversations": conversation,
            "inputs": {k: v.detach().cpu().tolist() for k, v in inputs.items()},
            "hidden_states": selected_hidden_states,
            "boundaries": boundaries,
            "segments": segments
        }
    else:
        for layer in layers_to_save:
            if layer < len(hidden_states):
                selected_hidden_states[layer] = hidden_states[layer].detach()
            else:
                selected_hidden_states[layer] = None

        segments = segment_token_ids(full_token_ids, boundaries)

        detailed_info = {
            "conversations": conversation,
            "inputs": {k: v.detach().tolist() for k, v in inputs.items()},
            "hidden_states": selected_hidden_states,
            "boundaries": boundaries,
            "segments": segments
        }
    return detailed_info


def extract_detailed_info_for_reasoning_path_batch(prompts, reasoning_steps_list, instruction, separator, layers,
                                                   tokenizer, model, apply_norm=False, to_cpu=True):
    """
    Batch version of extract_detailed_info_for_reasoning_path.
    """
    batched_input_ids = []
    batched_attention_masks = []
    conversations_batch = []
    full_token_ids_batch = []
    boundaries_batch = []

    batch_size = len(prompts)

    for idx in range(batch_size):
        prompt = prompts[idx]
        reasoning_steps = reasoning_steps_list[idx]

        conversation, inputs, full_token_ids, boundaries = _tokenize_and_find_boundaries(
            instruction + prompt, reasoning_steps, separator, tokenizer
        )

        input_ids = inputs["input_ids"][0]  # shape: (L,)
        attention_mask = inputs["attention_mask"][0]  # shape: (L,)

        batched_input_ids.append(input_ids)
        batched_attention_masks.append(attention_mask)
        full_token_ids_batch.append(full_token_ids)
        conversations_batch.append(conversation)
        boundaries_batch.append(boundaries)

    # Pad the input_ids and attention masks to the maximum sequence length in the batch.
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    padded_input_ids = pad_sequence(batched_input_ids, batch_first=True, padding_value=pad_token_id)
    padded_attention_mask = pad_sequence(batched_attention_masks, batch_first=True, padding_value=0)

    batched_inputs = {
        "input_ids": padded_input_ids,
        "attention_mask": padded_attention_mask
    }
    batched_inputs = {k: v.to(model.device) for k, v in batched_inputs.items()}

    with torch.no_grad():
        outputs = model(**batched_inputs, output_hidden_states=True, use_cache=False)
    hidden_states = outputs.hidden_states  # Tuple of tensors; each tensor has shape (B, max_seq_length, hidden_size)

    if apply_norm:
        norm_fn = get_norm(model)
        hidden_states = tuple(norm_fn(state) for state in hidden_states)

    if layers is None:
        layers_to_save = list(range(len(hidden_states)))
    else:
        layers_to_save = layers

    detailed_infos = []
    for i in range(batch_size):
        selected_hidden_states = {}
        for layer in layers_to_save:
            if layer < len(hidden_states):
                h_state = hidden_states[layer][i].unsqueeze(0).detach()
                if to_cpu:
                    h_state = h_state.cpu()
                selected_hidden_states[layer] = h_state
            else:
                warnings.warn(f"Layer {layer} not found in hidden states.")
                selected_hidden_states[layer] = None

        segments = segment_token_ids(full_token_ids_batch[i], boundaries_batch[i])

        sample_inputs = {
            "input_ids": full_token_ids_batch[i],
            "attention_mask": batched_attention_masks[i].tolist()
        }

        detailed_info = {
            "conversations": conversations_batch[i],
            "inputs": sample_inputs,
            "hidden_states": selected_hidden_states,
            "boundaries": boundaries_batch[i],
            "segments": segments
        }
        detailed_infos.append(detailed_info)

    return detailed_infos


def get_norm(model):
    """
    Retrieve the appropriate normalization function and lm_head for logit lens extraction.
    """
    if model.config.is_encoder_decoder:
        pointer = model.decoder
    else:
        pointer = model

    if hasattr(pointer, "final_layer_norm"):
        norm_fn = pointer.final_layer_norm
    elif hasattr(pointer, "gpt_neox"):
        norm_fn = pointer.gpt_neox.final_layer_norm
    elif hasattr(pointer.model, "norm"):
        norm_fn = pointer.model.norm
    elif hasattr(pointer.model, "final_layernorm"):
        norm_fn = pointer.model.final_layernorm
    else:
        raise NotImplementedError("Could not find a suitable LayerNorm function.")

    return norm_fn


class LinearRewardModel(nn.Module):
    """
    A simple linear layer model for reward prediction using averaging.
    """

    def __init__(self, feature_dim, disable_gate=False):
        super(LinearRewardModel, self).__init__()
        self.disable_gate = disable_gate
        if not disable_gate:
            # Fused layer that predicts both a gate value and a reward.
            self.fused_layer = nn.Linear(feature_dim, 2)
        else:
            # Simple single-layer for reward prediction.
            self.reward_layer = nn.Linear(feature_dim, 1)

    def forward(self, x, lengths, is_eval=False, boundaries=None, reward_mode=None):
        """
        x: Tensor of shape (batch_size, max_seq_length, feature_dim).
        lengths: List of actual sequence lengths per example.
        is_eval, boundaries, reward_mode are deprecated and not used in this implementation.

        Returns:
            Averaged reward score per sample (one value per candidate).
        """
        batch_size, max_seq_len, _ = x.size()
        device = x.device

        mask = torch.zeros((batch_size, max_seq_seq_len := max_seq_len), dtype=torch.float32, device=device)
        for i, length in enumerate(lengths):
            mask[i, :length] = 1.0

        if not self.disable_gate:
            fused_output = self.fused_layer(x)  # (batch_size, seq_len, 2)
            gates = torch.sigmoid(fused_output[..., 0])  # (batch_size, seq_len)
            rewards = fused_output[..., 1]  # (batch_size, seq_len)
            sum_weighted_scores = torch.sum(gates * rewards * mask, dim=1)  # (batch_size)
            sum_gates = torch.sum(gates * mask, dim=1)  # (batch_size)
            avg_scores = sum_weighted_scores / sum_gates.clamp(min=1e-8)
        else:
            rewards = self.reward_layer(x).squeeze(-1)  # (batch_size, seq_len)
            masked_rewards = rewards * mask
            avg_scores = torch.sum(masked_rewards, dim=1) / torch.sum(mask, dim=1).clamp(min=1)
        return avg_scores


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def extract_candidate_features(summary_sample, detailed_sample, reasoning_idx):
    """
    Extract token features, candidate label, and sequence length for a given candidate
    (reasoning path) from a sample.

    When the candidate contains 'logits' (logits_mode), the function extracts token features from
    the final output logits instead of concatenated hidden states.

    Returns:
       token_features (Tensor): Token features of shape (seq_length, feature_dim)
       label: Correctness label for the candidate.
       candidate_length (int): Sequence length of the candidate.
    """
    reasoning_paths = detailed_sample.get("detailed_paths", [])
    labels = summary_sample.get("correctness", [])
    if reasoning_idx >= len(reasoning_paths) or reasoning_idx >= len(labels):
        warnings.warn(f"Index mismatch for sample, reasoning index {reasoning_idx}")
        return None
    path = reasoning_paths[reasoning_idx]
    label = labels[reasoning_idx]


    if "logits" in path:
        logits = path.get("logits")
        boundaries = path.get("boundaries", None)
        if boundaries is not None and len(boundaries) >= 2:
            reward_start = boundaries[1][0]
            reward_end = boundaries[-1][1]
        else:
            reward_start = 0
            token_seq_length = logits.shape[1]  # assuming shape: (1, seq_length, vocab_size)
            reward_end = token_seq_length

        token_features = logits[0][reward_start:reward_end].clone().detach().to(torch.float32)
        candidate_length = token_features.size(0)
        return token_features, label, candidate_length

    hidden_states = path.get("hidden_states", {})
    if not hidden_states:
        warnings.warn(f"No hidden states found for reasoning index {reasoning_idx}. Skipping.")
        return None

    boundaries = path.get("boundaries", None)
    if boundaries is not None and len(boundaries) >= 2:
        # Use the reward segment from the start of the first reasoning step to the end of the last step.
        reward_start = boundaries[1][0]
        reward_end = boundaries[-1][1]
    else:
        reward_start = 0
        first_layer_key = sorted(hidden_states.keys(), key=lambda x: int(x))[0]
        token_seq_length = len(hidden_states[first_layer_key][0])
        reward_end = token_seq_length

    # Concatenate hidden states from selected layers.
    sorted_layers = sorted(hidden_states.keys(), key=lambda x: int(x))
    layer_tensors = []
    for layer in sorted_layers:
        tensor = hidden_states[layer][0].clone().detach().to(torch.float32)  # shape: (seq_length, hidden_dim)
        tensor = tensor[reward_start:reward_end]
        layer_tensors.append(tensor)

    seq_lengths = [t.size(0) for t in layer_tensors]
    if len(set(seq_lengths)) != 1:
        warnings.warn(f"Sequence lengths do not match for reasoning index {reasoning_idx}. Skipping.")
        return None

    token_features = torch.cat(layer_tensors, dim=-1)
    candidate_length = token_features.size(0)
    return token_features, label, candidate_length

def candidate_digest(sample):
    """Match the raw response and the steps used to replay its features."""
    response, steps = sample.get("response"), sample.get("steps")
    if not isinstance(response, str) or not isinstance(steps, list) or not all(isinstance(s, str) for s in steps):
        raise ValueError("Expected a response string and a list of steps")
    text = json.dumps([response, steps], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def binary_label(value):
    if type(value) not in (bool, int, float) or value not in (0, 1):
        raise ValueError("Expected boolean or binary correctness")
    return int(value)


def load_data(file_name):
    """
    Load the dataset from a JSON file that contains a list of candidate outputs.
    """
    if file_name.endswith('json'):
        with open(file_name, encoding="utf-8") as f:
            data = json.load(f)
    else:
        with open(file_name, encoding="utf-8") as f:
            data = [json.loads(line) for line in f]
    return data


def get_token_features(detailed_info):
    """
    Extract token features for the candidate portion from detailed_info.
    Uses the boundaries returned in detailed_info to select the tokens
    corresponding to the assistant's (i.e. reasoning) part.

    This function supports both hidden states and logits based extraction.
    If 'logits' are present in detailed_info (i.e., logits_mode is enabled),
    the extracted token features will be taken from the logits.
    Otherwise, the hidden states will be concatenated.
    """
    if "logits" in detailed_info:
        logits = detailed_info["logits"]
        boundaries = detailed_info.get("boundaries", None)
        if boundaries is not None and len(boundaries) >= 2:
            reward_start = boundaries[1][0]
            reward_end = boundaries[-1][1]
        else:
            warnings.warn("No boundaries found in detailed_info, using all tokens from logits.")
            reward_start = 0
            reward_end = logits.shape[1]  # logits assumed to be of shape (1, seq_length, vocab_size)
        token_features = logits[0][reward_start:reward_end].clone().detach().to(torch.float32)
        return token_features

    hidden_states = detailed_info.get("hidden_states", None)
    if not hidden_states:
        return None

    boundaries = detailed_info.get("boundaries", None)
    if boundaries is not None and len(boundaries) >= 2:
        # Use tokens from the start of the first reasoning step to the end of the last step.
        reward_start = boundaries[1][0]
        reward_end = boundaries[-1][1]
    else:
        warnings.warn("No boundaries found in detailed_info, using all tokens from hidden states.")
        first_layer_key = sorted(hidden_states.keys(), key=lambda x: int(x))[0]
        reward_start = 0
        reward_end = len(hidden_states[first_layer_key][0])

    # Extract and concatenate hidden states from all saved layers.
    sorted_layers = sorted(hidden_states.keys(), key=lambda x: int(x))
    layer_tensors = []
    for layer in sorted_layers:
        tensor = hidden_states[layer][0].clone().detach().to(torch.float32)
        tensor = tensor[reward_start:reward_end]
        layer_tensors.append(tensor)
    if len(layer_tensors) == 0:
        warnings.warn("No valid token features extracted from hidden states, skipping.")
        return None
    token_features = torch.cat(layer_tensors, dim=-1)
    return token_features



def extract_avg_response_feature(prompt, reasoning_steps, separator, layers, tokenizer, model, apply_norm=False):
    """
    Extract an averaged hidden state feature vector for the response segment.

    For a given prompt and candidate reasoning steps, this function:
      1. Constructs a conversation by joining the reasoning steps with the provided separator.
      2. Tokenizes the conversation (using the custom chat template of the tokenizer).
      3. Obtains the hidden states from the model.
      4. Concatenates the hidden states from the specified layers.
      5. Determines the token boundaries so that only the assistant's response is considered.
      6. Averages the concatenated hidden states over the token dimension for the response part.

    Args:
        prompt (str): The input prompt.
        reasoning_steps (list): List of reasoning steps (strings) representing the candidate response.
        separator (str): String used to join the reasoning steps.
        layers (list or None): List of layer indices to use. If None, use all layers.
        tokenizer (transformers.PreTrainedTokenizer): The tokenizer.
        model (transformers.PreTrainedModel): The language model.
        apply_norm (bool): If True, apply layer normalization on the concatenated hidden states.

    Returns:
        np.ndarray: Averaged hidden state feature vector (1D numpy array) for the response.
    """
    full_answer = separator.join(reasoning_steps)
    conversation = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": full_answer}
    ]

    inputs = tokenizer.apply_chat_template(
        conversation,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt"
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    full_token_ids = inputs["input_ids"][0].tolist()

    model_output = model(**inputs, output_hidden_states=True, use_cache=False)
    hidden_states = model_output.hidden_states

    if layers is None:
        layers_to_use = list(range(len(hidden_states)))
    else:
        layers_to_use = layers

    layer_features = []
    for layer in layers_to_use:
        if layer < len(hidden_states) and hidden_states[layer] is not None:
            layer_features.append(hidden_states[layer].squeeze(0))  # shape: (seq_len, hidden_dim)

    concatenated_features = torch.cat(layer_features, dim=-1)

    if apply_norm:
        concatenated_features = torch.nn.functional.layer_norm(
            concatenated_features, concatenated_features.shape[-1:]
        )

    conversation_prefix = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": ""}
    ]

    conv_prefix = tokenizer.apply_chat_template(
        conversation_prefix,
        tokenize=False,
        add_generation_prompt=False
    ).strip()

    prefix_ids = tokenizer.encode(conv_prefix, add_special_tokens=False)
    prefix_length = len(prefix_ids)

    response_features = concatenated_features[prefix_length:]

    if response_features.size(0) == 0:
        warnings.warn("No response tokens detected. Returning a zero vector.")
        avg_feature = torch.zeros(concatenated_features.size(1))
    else:
        avg_feature = torch.mean(response_features, dim=0)

    return avg_feature.cpu().detach().float().numpy()


def extract_logits_info_for_reasoning_path(prompt, instruction, reasoning_steps, separator, tokenizer, model,
                                           to_cpu=True):
    """
    For a given prompt and list of reasoning steps, construct a dialogue, obtain model outputs,
    and extract local full-vocabulary logits (instead of hidden states).
    """
    prompt_text = instruction + prompt
    conversation, inputs, full_token_ids, boundaries = _tokenize_and_find_boundaries(
        prompt_text, reasoning_steps, separator, tokenizer
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, use_cache=False)
    # Extract the final logits from model outputs (shape: 1 x seq_length x vocab_size)
    logits = outputs.logits
    if to_cpu:
        logits = logits.detach().cpu()

    # Assume segmentation is computed similarly:
    segments = segment_token_ids(full_token_ids, boundaries)

    detailed_info = {
        "conversations": conversation,
        "inputs": {k: v.detach().cpu().tolist() for k, v in inputs.items()},
        "logits": logits,
        "boundaries": boundaries,
        "segments": segments
    }
    return detailed_info


def extract_logits_info_for_reasoning_path_batch(prompts, reasoning_steps_list, instruction, separator,
                                                 tokenizer, model, to_cpu=True):
    """
    Batch version for logits extraction. Constructs dialogues for a batch of prompts and reasoning steps,
    obtains model outputs, and extracts logits.
    """
    batched_input_ids = []
    batched_attention_masks = []
    conversations_batch = []
    full_token_ids_batch = []
    boundaries_batch = []
    batch_size = len(prompts)

    for idx in range(batch_size):
        prompt = prompts[idx]
        reasoning_steps = reasoning_steps_list[idx]

        conversation, inputs, full_token_ids, boundaries = _tokenize_and_find_boundaries(
            instruction + prompt, reasoning_steps, separator, tokenizer
        )

        input_ids = inputs["input_ids"][0]
        attention_mask = inputs["attention_mask"][0]

        batched_input_ids.append(input_ids)
        batched_attention_masks.append(attention_mask)
        full_token_ids_batch.append(full_token_ids)
        conversations_batch.append(conversation)
        boundaries_batch.append(boundaries)

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    padded_input_ids = pad_sequence(batched_input_ids, batch_first=True, padding_value=pad_token_id)
    padded_attention_mask = pad_sequence(batched_attention_masks, batch_first=True, padding_value=0)

    batched_inputs = {
        "input_ids": padded_input_ids,
        "attention_mask": padded_attention_mask
    }
    batched_inputs = {k: v.to(model.device) for k, v in batched_inputs.items()}

    with torch.no_grad():
        outputs = model(**batched_inputs, use_cache=False)
    logits = outputs.logits
    if to_cpu:
        logits = logits.detach().cpu()

    detailed_infos = []
    for i in range(batch_size):
        segments = segment_token_ids(full_token_ids_batch[i], boundaries_batch[i])
        sample_inputs = {
            "input_ids": full_token_ids_batch[i],
            "attention_mask": batched_attention_masks[i].tolist()
        }
        detailed_info = {
            "conversations": conversations_batch[i],
            "inputs": sample_inputs,
            "logits": logits[i].unsqueeze(0),  # Extract the i-th sample logits. Shape: (1, seq_length, vocab_size)
            "boundaries": boundaries_batch[i],
            "segments": segments
        }
        detailed_infos.append(detailed_info)

    return detailed_infos


def get_instruction(dataset):
    if dataset in ["math", "gsm8k"]:
        instruction = (
            "Solve the following math problem step-by-step.\n"
            "Simplify your answer as much as possible. Present your final answer as \\boxed{Your Answer}.\n"
        )
    elif dataset == "aqua_rat":
        instruction = (
            "You are given a multiple-choice question with five options (A–E).\n"
            "Solve it step by step, then present only one letter (A-E) in the form \\boxed{Letter}.\n"
            "Remember to output \\boxed{Letter} at the end of your answer or it will be considered incorrect.\n"
        )
    elif dataset == "imbue":
        instruction = (
            "Analyze the following problem step-by-step. The question includes a list of choices. "
            "Select the most appropriate choice from the provided options and output your final answer enclosed within \\boxed{...},\n"
            "ensuring that the content inside \\boxed{...} is valid Python literal syntax.\n"
        )
    elif dataset == "coinflip":
        instruction = (
            "Answer the following Boolean question with detailed reasoning.\n"
            "Explain your reasoning step-by-step and conclude with a final answer as \\boxed{Yes} or \\boxed{No}.\n"
        )
    elif dataset == "hellaswag":
        instruction = (
            "You are given a context and four possible continuations (A–D). Decide which option best continues the context.\n"
            "Explain your reasoning step by step, then present only one letter (A-D) in the form \\boxed{Letter}.\n"
            "Remember to output \\boxed{Letter} at the end of your answer or it will be considered incorrect.\n"
        )

    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    return instruction
