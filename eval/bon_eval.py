#!/usr/bin/env python
import argparse
import json
import math
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils import load_data, binary_label, candidate_digest


def finite_score(row, key, line):
    value = row.get(key)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Row {line}: expected a finite {key}")
    return value


def aligned_groups(dataset, rewards, no_aggregate=False, expected_prompts=None):
    if not dataset or len(dataset) != len(rewards):
        raise ValueError("Candidate and reward files must have the same nonzero length")
    groups = {}
    for line, (sample, reward) in enumerate(zip(dataset, rewards), 1):
        idx = sample.get("idx")
        if type(idx) not in (int, str) or idx == "" or not isinstance(sample.get("prompt"), str):
            raise ValueError(f"Row {line}: invalid idx or prompt")
        if type(idx) is not type(reward.get("idx")) or idx != reward["idx"]:
            raise ValueError(f"Row {line}: idx mismatch")
        if sample["prompt"] != reward.get("prompt") or sample.get("reference", "") != reward.get("reference", ""):
            raise ValueError(f"Row {line}: prompt or reference mismatch")
        if "candidate_sha256" not in reward:
            raise ValueError(f"Row {line}: missing candidate_sha256. Re-score the original rollouts with get_rewards.py")
        if candidate_digest(sample) != reward["candidate_sha256"]:
            raise ValueError(f"Row {line}: response or steps mismatch")
        label = binary_label(sample.get("correctness"))
        if label != binary_label(reward.get("correctness")):
            raise ValueError(f"Row {line}: correctness mismatch")
        group = groups.setdefault(idx, [])
        if group and (sample["prompt"] != group[0]["prompt"] or
                      sample.get("reference", "") != group[0].get("reference", "")):
            raise ValueError(f"Row {line}: different problems share idx {idx}")
        merged = dict(sample, correctness=label, our_reward=finite_score(reward, "reward", line))
        if not no_aggregate:
            merged["ext_reward"] = finite_score(sample, "score", line)
        group.append(merged)
    if expected_prompts is not None and len(groups) != expected_prompts:
        raise ValueError(f"Expected {expected_prompts} prompts, found {len(groups)}")
    return groups


def compute_pass_at_k(groups, k_vals, integration_method):
    """BoN accuracy. Select one answer among the first k in file order, with stable ties."""
    if not groups or not k_vals or min(k_vals) < 1:
        raise ValueError("Expected nonempty groups and positive k")
    for idx, group in groups.items():
        if len(group) < max(k_vals):
            raise ValueError(f"Prompt {idx} has only {len(group)} candidates for k={max(k_vals)}")
    metrics = {}
    for k in k_vals:
        correct_count = 0
        total = 0
        for whole_group in groups.values():
            group = whole_group[:k].copy()  # Use first k candidates.

            for candidate in group:
                own = candidate.get("our_reward", None)
                if own is None:
                    raise ValueError("Candidate missing 'our_reward' field.")

                ext = candidate.get("ext_reward", None)
                if ext is None and integration_method != "our_only":
                    raise ValueError("Candidate missing 'ext_reward' field.")

            if integration_method == "our_only":
                sorted_candidates = sorted(group, key=lambda x: x["our_reward"], reverse=True)
                if binary_label(sorted_candidates[0]["correctness"]):
                    correct_count += 1

            elif integration_method == "ext_only":
                sorted_candidates = sorted(group, key=lambda x: x["ext_reward"], reverse=True)
                if binary_label(sorted_candidates[0]["correctness"]):
                    correct_count += 1

            elif integration_method == "ranking":
                # Compute ranking for our_reward and ext_reward separately.
                sorted_by_our = sorted(group, key=lambda x: x["our_reward"], reverse=True)
                our_ranks = {id(c): rank for rank, c in enumerate(sorted_by_our)}
                sorted_by_ext = sorted(group, key=lambda x: x["ext_reward"], reverse=True)
                ext_ranks = {id(c): rank for rank, c in enumerate(sorted_by_ext)}
                # Combined ranking: the worse (i.e. larger rank) of the two.
                for candidate in group:
                    candidate["combined_rank"] = max(
                        our_ranks.get(id(candidate), float('inf')),
                        ext_ranks.get(id(candidate), float('inf'))
                    )
                sorted_candidates = sorted(group, key=lambda x: x["combined_rank"])
                if binary_label(sorted_candidates[0]["correctness"]):
                    correct_count += 1

            elif integration_method == "scaling":
                # Scale our_reward and ext_reward to [0,1] and take their average.
                our_values = [c["our_reward"] for c in group]
                ext_values = [c["ext_reward"] for c in group]
                min_our, max_our = min(our_values), max(our_values)
                min_ext, max_ext = min(ext_values), max(ext_values)
                for candidate in group:
                    if max_our - min_our != 0:
                        norm_our = (candidate["our_reward"] - min_our) / (max_our - min_our)
                    else:
                        norm_our = 1.0
                    if max_ext - min_ext != 0:
                        norm_ext = (candidate["ext_reward"] - min_ext) / (max_ext - min_ext)
                    else:
                        norm_ext = 1.0
                    candidate["integrated_score"] = (norm_our + norm_ext) / 2.0
                sorted_candidates = sorted(group, key=lambda x: x["integrated_score"], reverse=True)
                if binary_label(sorted_candidates[0]["correctness"]):
                    correct_count += 1

            else:
                raise ValueError(f"Invalid integration method: {integration_method}")
            total += 1
        metrics[k] = round((correct_count / total) * 100, 1) if total > 0 else 0.0
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Compute Best-of-N accuracy on aligned candidates."
    )
    parser.add_argument("--dataset_file", type=str, required=True,
                        help="Path to the original dataset JSON file containing candidate outputs and external rewards (score).")
    parser.add_argument("--reward_file", type=str, required=True,
                        help="Path to the JSON file containing our computed reward model outputs.")
    parser.add_argument("--k_vals", type=int, nargs="+", default=[1, 4, 16, 64],
                        help="List of prefix lengths for Best-of-N evaluation.")
    parser.add_argument("--output_file", type=str, default=None,
                        help="Path to save the computed integration metrics.")
    parser.add_argument("--no_aggregate", action="store_true",
                        help="Do not use external reward scores. Evaluate only our reward model outputs.")

    parser.add_argument("--expected_prompts", type=int, help="Require this many distinct prompt indices.")
    args = parser.parse_args()

    if args.output_file is None:
        args.output_file = "res/" + os.path.basename(args.dataset_file).replace(".json", "_integration_metrics_orm.json")

    dataset = load_data(args.dataset_file)
    rewards = load_data(args.reward_file)
    groups = aligned_groups(dataset, rewards, args.no_aggregate, args.expected_prompts)
    print(f"Evaluating {len(groups)} prompts and {len(dataset)} candidate rows")

    integration_methods = ["our_only", "ext_only", "ranking", "scaling"] if not args.no_aggregate else ["our_only"]
    all_metrics = {}
    for method in integration_methods:
        metrics = compute_pass_at_k(groups, args.k_vals, method)
        all_metrics[method] = metrics
        print(f"\nIntegration method [{method}] BoN@k metrics:")
        for k, val in metrics.items():
            print(f"BoN@{k}: {val}%")

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    with open(args.output_file, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nMetrics saved to {args.output_file}")


if __name__ == "__main__":
    main()
