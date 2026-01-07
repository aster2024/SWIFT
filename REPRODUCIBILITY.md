# Training and evaluation

## Datasets

- The MATH generator reads `data/train_math.jsonl` and `data/test_math.jsonl` by default. They match the first 6,000 training records and all 500 test records in the [PRM800K split](https://github.com/openai/prm800k/tree/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/math_splits). The `test/` prefix on 2,251 training IDs identifies the source MATH partition. The packaged training and test files have no IDs or exact question strings in common.
- `preprocess/process_aqua_rat.py` forms its 500 evaluation examples from all 254 validation examples and the first 246 test examples in [AQuA-RAT](https://huggingface.co/datasets/deepmind/aqua_rat/blob/33301c6a050c96af81f63cad5562cb5363e88971/README.md).
- `preprocess/process_imbue.py` deduplicates records by normalized source question (ignoring choice permutations) before splitting into 6,000 training and 500 held-out test questions. Note that the earlier `KDD_camera_ready` snapshot (`69d450d`, archived on Zenodo as `10.5281/zenodo.18140886`) sliced `train[:6500]` directly without question-level deduplication, which caused source-question overlap between train and test.

## Training

The trainer groups identical prompts before splitting the training file. By default, it reserves 20% of the prompt groups for validation (`--train_val_split_ratio 0.2`, `--seed 42`). Each prompt's candidates and positive–negative pairs stay together, whether the trainer caches the features or extracts them by batch.

Validation loss averages over usable candidates for CE and hinge, over positive–negative pairs for the pairwise objective, and over prompt examples for InfoNCA and NCA. The code logs the count and stops on empty or non-finite validation. Candidate and label counts are validated strictly across all five objectives.

The option `--methods dpo` fits a scalar reward head with pairwise logistic loss, $-\log \sigma(r_+ - r_-)$. It uses no policy/reference probability ratio. Hinge loss converts the binary label $y \in \{0, 1\}$ to $2y - 1 \in \{-1, +1\}$.

Training and scoring both reject `--use_dim_reduction` and reject combining `--apply_norm` with `--logits_mode`.

### Checkpoint selection

Each time validation loss decreases below its previous minimum, the trainer copies the weights. It restores the weights with the lowest validation loss before writing the checkpoint. The default patience is three epochs. With `--train_val_split_ratio 0`, the trainer saves the final epoch. The training epoch is not recorded for every reported score.

## Scoring & Grading

Best-of-$N$ selects the highest-scoring answer among the first $N$ candidates for each question. Ties follow file order. When combining rankings, the evaluator chooses the candidate whose worse rank is lowest.

The evaluator matches the prompt index, prompt text, reference, correctness label and a digest of the response and steps for each row. If a score file lacks `candidate_sha256`, run `eval/get_rewards.py` on the corresponding rollouts and checkpoint to generate the scores and digests together.

For $N=1$, compute accuracy from the first candidate for each question in the corresponding dataset’s rollout file. The single-candidate values of 39.0%, 47.2% and 51.0% in Table 12 apply to MATH only (GSM8K is 53.0/80.4/79.6 and AQuA-RAT is 42.0/53.6/56.6).

- `generate/generate_utils/grader.py` applies 100× percentage equivalence only when `%` appears in either the prediction or reference, and uses safe AST arithmetic for `\pi` expressions instead of `eval()`.
- `generate/generate_coinflip.py` extracts the last `\boxed{...}` (supporting `\text{...}` and markdown wrappers) and uses whole-word boundary matching for fallback `Yes`/`No` extraction.

### Model inputs & Baselines

- Token boundary calculation in `utils.py` uses `add_generation_prompt=False` for full conversations and model-agnostic prefix matching rather than hard-coded Llama-3 markers, preserving the first response token for Mistral/Ministral templates as well as Llama-3.
- Full-layer feature extraction concatenates all $L+1$ hidden-state tensors returned by Transformers (embedding layer plus $L$ transformer blocks).
- `--logits_mode` requires full-vocabulary logits from a local model. [API log probabilities](https://developers.openai.com/cookbook/examples/using_logprobs) cover selected tokens. Because Llama-3.2-3B has a 128,256-token vocabulary, its `--logits_mode` head has 256,514 parameters (larger than its 178,178-parameter full-layer head); on Llama-3.1-8B (256,514 vs 270,338) and Ministral-8B (262,146 vs 303,106) the logits head is smaller.
- **Baselines (`eval/get_baseline_rewards.py`, `eval/fine_tune_baseline.py`)**:
  - `Starling` loads in `bfloat16` without duplicate backbone module references so latency and FLOPs accounting match the other `bfloat16` baselines.
  - `Ultra` formats prompts as `Human: {prompt}\n\nAssistant: {response}` without extra leading whitespace.
  - `Deepseek` compares the two signs in context and reads the causal logits immediately before the sign.
  - `Shepherd` supports both step-level PRM scoring (`--shepherd_mode prm_min` / `prm_prod`, inserting `ки` after each step in `steps`) and end-of-response ORM scoring (`--shepherd_mode orm`).
  - `eval/fine_tune_baseline.py` passes `--weight_decay` (default `1e-5`), defaults to 4 epochs and 1 pair per problem (`--pair_mode one_per_problem`), unfreezes the reward head (`modules_to_save`), and supports prompt-grouped validation with early stopping.

### Timing

`eval/get_rewards.py` measures both the reward head with features in memory and the total time to score stored text including task-model hidden-state replay. Baseline timing covers tokenization and reward-model inference. Both timers exclude model loading and candidate generation. Note that Figure 3 in the paper reflects reward-head scoring cost (assuming hidden states are already available in memory during decoding) rather than offline text replay.

## Release & Archive Correspondence

- Tag `KDD_camera_ready` (`69d450d`) matches the immutable Zenodo archive (`10.5281/zenodo.18140886`).
- Subsequent commits on `main` fix checkpoint restoration, prompt-grouped validation, baseline formatting/precision, data deduplication, grading edge cases, and add offline unit tests.

## Checkpoint comparison

Follow steps A–C in the [README](README.md). Create the comparison output directory with `mkdir -p eval_results/math` if needed. `--save_last` also saves the final epoch as `<checkpoint>.last`. Use the same task model revision, ordered rollouts and feature options for both passes.

```bash
python eval/get_rewards.py \
  --model_name meta-llama/Llama-3.1-8B-Instruct --dataset math \
  --dataset_file data/math/test_math_Llama-3.1-8B-Instruct.json \
  --reward_model_load model/math/reward_model_ce-llama3-8b-6000.pt.last \
  --output_file data/math/final.json

python eval/compare_checkpoints.py \
  --dataset_file data/math/test_math_Llama-3.1-8B-Instruct.json \
  --selected data/math/extracted_rewards_ce-llama3-8b-6000.json \
  --final data/math/final.json --expected_prompts 500 \
  --output_file eval_results/math/paired.json
```

The output gives correct counts, changes in candidate index and changes in correctness in each direction. It records the two zero-based choices per prompt and budget. With one candidate the choices must agree. Keep the run configuration, model revisions, training log, candidate files and both checkpoints with the results.

## Offline tests

Run `python -B -m unittest discover -s tests -v` from the project root with CPU PyTorch, Transformers, NumPy, huggingface_hub and tqdm. The tests use the packaged splits, simulated tokenization and synthetic features, weights and logits.
