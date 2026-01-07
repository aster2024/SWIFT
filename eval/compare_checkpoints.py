"""Compare two SWIFT checkpoints on an identical ordered set of rollouts."""
import argparse
import json
from pathlib import Path

if __package__:
    from .bon_eval import aligned_groups, load_data
else:
    from bon_eval import aligned_groups, load_data


def compare(rows, selected, final, k_vals, expected_prompts=None):
    by_best = aligned_groups(rows, selected, True, expected_prompts)
    by_last = aligned_groups(rows, final, True, expected_prompts)
    if not k_vals or min(k_vals) < 1 or any(len(group) < max(k_vals) for group in by_best.values()):
        raise ValueError("Every prompt must have at least k candidates and k must be positive")
    summary, choices = {}, []
    for k in k_vals:
        counts = {"prompts": len(by_best), "selected_correct": 0, "final_correct": 0,
                  "changed_index": 0, "selected_only_correct": 0, "final_only_correct": 0}
        for idx, group in by_best.items():
            last = by_last[idx]
            a = max(range(k), key=lambda i: group[i]["our_reward"])
            b = max(range(k), key=lambda i: last[i]["our_reward"])
            x, y = group[a]["correctness"], last[b]["correctness"]
            counts["selected_correct"] += x
            counts["final_correct"] += y
            counts["changed_index"] += int(a != b)
            counts["selected_only_correct"] += int(x > y)
            counts["final_only_correct"] += int(y > x)
            choices.append({"idx": idx, "k": k, "selected_index": a, "final_index": b,
                            "selected_correct": x, "final_correct": y})
        summary[k] = counts
    return {"counts": summary, "choices": choices}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("dataset_file", "selected", "final", "output_file"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--k_vals", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--expected_prompts", type=int)
    args = parser.parse_args()
    result = compare(load_data(args.dataset_file), load_data(args.selected), load_data(args.final),
                     args.k_vals, args.expected_prompts)
    with Path(args.output_file).open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
    print(json.dumps(result["counts"], indent=2))
