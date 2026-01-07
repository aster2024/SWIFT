# SWIFT: Mining Intrinsic Rewards from LLM Hidden States for Efficient Best-of-N Sampling (KDD 2026)

This repository is the official code release for **SWIFT** (*Simple Weighted Intrinsic Feedback Technique*), introduced in our KDD 2026 paper.

## Paper

Mining Intrinsic Rewards from LLM Hidden States for Efficient Best-of-N Sampling

- Status: **Accepted to KDD 2026 (Research Track)**
- Paper: [https://arxiv.org/abs/2505.12225](https://arxiv.org/abs/2505.12225)
- Project website: [https://aster2024.github.io/swift-website/](https://aster2024.github.io/swift-website/)
- Slides (promo): [Google Slides](https://docs.google.com/presentation/d/1MtUwGVC2xGDMu0b1TuJAujmfjxFn_TGt/edit?usp=sharing&ouid=101998927371723280988&rtpof=true&sd=true)

https://github.com/user-attachments/assets/f4121674-de22-4dc7-b84d-1faab6f0e5a6

SWIFT scores a candidate answer from the task model's token representations. A linear layer maps each token to a reward and a gate, and the gate-weighted average of the token rewards gives the answer score. Best-of-$N$ selection then picks the highest-scoring answer among the first $N$ candidates.

![SWIFT vs Traditional RM](Figures/overall_illustration.png)

## MATH results

Accuracy (%) from [Table 1](https://arxiv.org/pdf/2505.12225v3#page=5). **Mean @64** averages the three models at 64 candidates. The last column averages all nine combinations of model and candidate count ($N = 4, 16, 64$).

| Reward model | Llama-3.2-3B @64 | Llama-3.1-8B @64 | Ministral-8B @64 | Mean @64 | Mean over 3 models × 3 budgets (4, 16, 64) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eurus-7B | 46.8 | 52.2 | 55.0 | 51.3 | 51.0 |
| Skywork-Llama3.1-8B | 48.8 | 53.4 | 61.6 | 54.6 | 52.9 |
| Starling-7B | 39.8 | 49.0 | 47.0 | 45.3 | 46.7 |
| Ultra-13B | 44.4 | 50.4 | 54.0 | 49.6 | 50.1 |
| RLHFlow-8B-Deepseek | 47.6 | 49.8 | 57.8 | 51.7 | 51.1 |
| Math-Shepherd-7B | 43.6 | 49.0 | 54.8 | 49.1 | 49.8 |
| Fine-tuned Eurus-7B | 46.6 | 50.2 | 57.2 | 51.3 | 51.1 |
| SWIFT | 53.6 | 62.6 | 62.8 | 59.7 | 57.5 |

Across all nine settings, SWIFT averages 57.5%, ahead of Skywork by 4.6 percentage points and Eurus by 6.5 points. Relative to the Eurus mean of 51.0%, the gain is 12.7%.

## Repository layout

- `generate/`: generate candidate rollouts (reasoning paths) from task-performing LMs
- `preprocess/`: download and prepare datasets
- `train/`: train SWIFT reward models from intrinsic features
- `eval/`: score candidates with SWIFT / baselines and run Best-of-$N$ evaluation
- `script/train_and_eval.sh`: MATH experiment script

## Setup

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

The model pipeline requires a GPU with compatible builds of PyTorch, CUDA, FlashAttention and vLLM. The [offline tests](REPRODUCIBILITY.md#offline-tests) run on CPU.

### 2) Prepare datasets

- **MATH** is already provided under `data/`.
- For other datasets, use the scripts in `preprocess/` (e.g., `preprocess/process_gsm8k.py`, `preprocess/process_hellaswag.py`, ...).

## Run the MATH experiments

Use a fresh checkout with access to the model weights. The script writes checkpoints, rollouts and scores to fixed paths.

```bash
bash script/train_and_eval.sh
```

The script generates training and test candidates, runs the reward model baselines, trains SWIFT and scores the candidates. It writes Best-of-$N$ results to `eval_results/`.

## Single-model example

The commands below run Llama-3.1-8B-Instruct on MATH. See [training and evaluation](REPRODUCIBILITY.md) for data splits, checkpoint selection and timing.

### A) Generate candidate rollouts

Run the commands from the project root.

```bash
mkdir -p data/math model/math eval_results/math
python generate/generate_math.py \
  --model_name meta-llama/Llama-3.1-8B-Instruct \
  --split train \
  --batch_size 16 \
  --output_file data/math/train_math_Llama-3.1-8B-Instruct.json

python generate/generate_math.py \
  --model_name meta-llama/Llama-3.1-8B-Instruct \
  --split test \
  --batch_size 16 \
  --output_file data/math/test_math_Llama-3.1-8B-Instruct.json
```

### B) Train SWIFT

```bash
python train/extract_train.py \
  --dataset math \
  --model_name meta-llama/Llama-3.1-8B-Instruct \
  --max_samples 6000 \
  --methods ce \
  --output_model_file model/math/reward_model_ce-llama3-8b-6000.pt \
  --reward_batch_size 16 \
  --memory_efficient --save_last
```

### C) Score rollouts with SWIFT

```bash
python eval/get_rewards.py \
  --model_name meta-llama/Llama-3.1-8B-Instruct \
  --dataset math \
  --dataset_file data/math/test_math_Llama-3.1-8B-Instruct.json \
  --reward_model_load model/math/reward_model_ce-llama3-8b-6000.pt \
  --output_file data/math/extracted_rewards_ce-llama3-8b-6000.json
```

### D) Best-of-$N$ evaluation with SWIFT alone

```bash
python eval/bon_eval.py \
  --no_aggregate --expected_prompts 500 \
  --dataset_file data/math/test_math_Llama-3.1-8B-Instruct.json \
  --reward_file data/math/extracted_rewards_ce-llama3-8b-6000.json \
  --k_vals 1 2 4 8 16 32 64 \
  --output_file eval_results/math/bon_eval_ce-llama3-8b-6000.json
```

## Key options

- `--memory_efficient` (training): reduce peak memory by extracting intrinsic features **on-the-fly** per batch.
- `--layers` (training & scoring): select a subset of hidden layers to extract.
- `--logits_mode` (training & scoring): use the local model’s full vocabulary logits.
- `--apply_norm`: apply normalization in the hidden-state extraction path.
- `--disable_gate`: disable the token-level gating mechanism.

## Memory-efficient feature extraction

With `--memory_efficient`, the training loader replays each batch of prompts and reasoning steps through the task model to extract hidden states or logits. Use the same layer and feature settings for scoring. The scoring script reports two timings, one for the reward head alone and one including task-model replay.

## Citation

```bibtex
@misc{guo2025mining,
  title={Mining Intrinsic Rewards from LLM Hidden States for Efficient Best-of-N Sampling},
  author={Jizhou Guo and Zhaomin Wu and Hanchen Yang and Philip S. Yu},
  year={2025},
  eprint={2505.12225},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2505.12225}
}
```
