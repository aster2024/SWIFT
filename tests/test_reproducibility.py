"""Offline CPU checks with synthetic logits and scores. Run from the project root."""
import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from eval import bon_eval as bon
from eval import get_rewards as swift
from eval.compare_checkpoints import compare
from eval.get_baseline_rewards import compute_reward
from train import extract_train as train
from generate.generate_math import math_input_file
from generate.generate_coinflip import evaluate_coinflip
from utils import (
    candidate_digest,
    LinearRewardModel,
    extract_candidate_features,
    _tokenize_and_find_boundaries,
)

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


class CheckpointTests(unittest.TestCase):
    def train_once(self, last_path=None, validation=True, nan=False, method="ce"):
        model = LinearRewardModel(1, disable_gate=True)
        with torch.no_grad():
            model.reward_layer.weight.zero_()
            model.reward_layer.bias.zero_()

        def step():
            with torch.no_grad():
                model.reward_layer.bias.add_(1)

        optimizer = NS(step=step, zero_grad=model.zero_grad)
        settings = NS(method=method, reward_batch_size=2, seed=3, memory_efficient=True,
                      train_val_split_ratio=0.5, reward_epochs=6)
        batch = (torch.ones(3, 1, 1), [1] * 3, torch.zeros(3))

        def collate(batch_rows):
            if not model.training:
                if not validation:
                    return None
                if nan:
                    return batch[:2] + (torch.full((3,), float("nan")),)
            return batch

        log = io.StringIO()
        with patch.object(train, "get_collate_fn_memory_efficient", return_value=collate), \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(io.StringIO()):
            result = train.train_reward_model(
                model, optimizer, None, None, settings, "cpu",
                raw_data=[{"prompt": str(i)} for i in range(4)], last_checkpoint=last_path)
        return result.reward_layer.bias.item(), log.getvalue()

    def test_best_epoch_and_last_are_distinct(self):
        with tempfile.TemporaryDirectory() as work:
            last = Path(work) / "probe.last"
            selected, log = self.train_once(last)
            self.assertEqual(selected, 1.0)
            self.assertEqual(torch.load(last, map_location="cpu", weights_only=True)["reward_layer.bias"].item(), 4.0)
            self.assertIn("Restored epoch 1", log)
            self.assertIn("n=3", log)
            self.assertIn("1.313261", log)  # BCE for three bad candidates from two source rows.

    def test_unusable_validation(self):
        with self.assertRaisesRegex(RuntimeError, "Validation"):
            self.train_once(validation=False)
        with self.assertRaisesRegex(FloatingPointError, "validation"):
            self.train_once(nan=True)

    def test_prompt_split(self):
        rows = [{"prompt": str(i)} for i in range(10)]
        a, b = train.split_prompt_rows(rows, .2, 42)
        reference = torch.utils.data.random_split(rows, [8, 2], generator=torch.Generator().manual_seed(42))
        self.assertEqual([a, b], [d.indices for d in reference])
        rows *= 2
        a, b = train.split_prompt_rows(rows, .2, 42)
        self.assertEqual(sorted(a + b), list(range(20)))
        self.assertFalse({rows[i]["prompt"] for i in a} & {rows[i]["prompt"] for i in b})
        self.assertRaises(ValueError, train.split_prompt_rows, rows, 1, 1)

    def test_cached_features_all_objectives(self):
        # Supply two candidates per training prompt. A row-level split of candidate
        # pairs would have a different denominator than the source prompt split.
        rows = [{"prompt": str(i), "correctness": [0, 1]} for i in range(6)]
        paths = [{"logits": torch.tensor([[[0.0], [x]]]), "boundaries": [(0, 1), (1, 2)]}
                 for x in (-1.0, 1.0)]
        details = [{"detailed_paths": paths} for _ in rows]
        for method in ("ce", "hinge", "dpo", "infonca", "nca"):
            with self.subTest(method=method), contextlib.redirect_stdout(io.StringIO()) as out, \
                    contextlib.redirect_stderr(io.StringIO()):
                args = NS(method=method, alpha=.2, reward_batch_size=2, seed=5,
                          memory_efficient=False, train_val_split_ratio=.5, reward_epochs=1)
                model = LinearRewardModel(1)
                train.train_reward_model(model, torch.optim.SGD(model.parameters(), lr=.01),
                                         rows, details, args, "cpu")
                self.assertIn("n=6" if method in ("ce", "hinge") else "n=3", out.getvalue())


class BaselineTests(unittest.TestCase):
    class Tokenizer:
        def encode(self, text, **kwargs):
            return {"+ -": [3, 4], "ки": [6, 7]}.get(text, [6, 7, 6, 7])

        def decode(self, tokens, **kwargs):
            return {3: "+", 4: "-"}[tokens[0]]

        def apply_chat_template(self, conversation, **kwargs):
            sign = conversation[-1]["content"]
            return torch.tensor([[1, 3 if sign == "+" else 4, 2, 2]])

    @staticmethod
    def model(ids):
        logits = torch.zeros(1, 4, 10)
        logits[0, 0, 3], logits[0, -1, 3] = 2, 1
        return NS(logits=logits)

    def score(self, kind, tokenizer):
        return compute_reward({"prompt": "q", "response": "a"}, self.model, tokenizer, "", "cpu", kind)

    def test_score_positions(self):
        for name, logit in (("Deepseek", 2), ("Shepherd", 1)):
            self.assertAlmostEqual(self.score(name, self.Tokenizer()), 1 / (1 + math.exp(-logit)), places=6)

    def test_template_drift(self):
        tokenizer = self.Tokenizer()
        tokenizer.apply_chat_template = lambda conv, **kw: torch.tensor(
            [[1, 3, 2, 2] if conv[-1]["content"] == "+" else [1, 4, 4, 2]])
        self.assertRaises(ValueError, self.score, "Deepseek", tokenizer)
        tokenizer.encode = lambda text, **kw: {"+ -": [3, 4], "ки": [6, 7]}.get(text, [8, 7])
        self.assertRaises(ValueError, self.score, "Shepherd", tokenizer)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(idx=i, prompt=f"q{i}", correctness=j, steps=[str(j)], response=str(j), score=1-j)
                     for i in (0, 1) for j in (0, 1)]
        self.rewards = [dict(idx=r["idx"], prompt=r["prompt"], correctness=r["correctness"],
                             candidate_sha256=candidate_digest(r), reward=r["correctness"]) for r in self.rows]

    def test_prefix_and_ties(self):
        groups = bon.aligned_groups(self.rows, self.rewards, expected_prompts=2)
        for mode, expected in [("our_only", 100), ("ext_only", 0), ("ranking", 0), ("scaling", 0)]:
            self.assertEqual(bon.compute_pass_at_k(groups, [1, 2], mode), {1: 0., 2: expected})
        with self.assertRaisesRegex(ValueError, "only 2"):
            bon.compute_pass_at_k(groups, [3], "our_only")
        with self.assertRaisesRegex(ValueError, "prompts"):
            bon.aligned_groups(self.rows, self.rewards, expected_prompts=3)

    def test_reject_bad_pairs(self):
        for change in ({"idx": 1}, {"prompt": "other"}, {"correctness": "0"}, {"reward": float("nan")},
                       {"reward": True}, {"correctness": 1}, {"candidate_sha256": "bad"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bon.aligned_groups(self.rows, [dict(self.rewards[0], **change)] + self.rewards[1:])
        del self.rewards[0]["candidate_sha256"]
        with self.assertRaisesRegex(ValueError, "Re-score"):
            bon.aligned_groups(self.rows, self.rewards)

    def test_same_prompt_and_label_with_different_answers(self):
        self.rows[1]["correctness"] = self.rewards[1]["correctness"] = 0
        self.rewards[:2] = reversed(self.rewards[:2])
        with self.assertRaisesRegex(ValueError, "response or steps"):
            bon.aligned_groups(self.rows, self.rewards)

    def test_compare(self):
        last = [dict(r, reward=1-r["reward"]) for r in self.rewards]
        result = compare(self.rows, self.rewards, last, [1, 2], 2)
        self.assertEqual(result["counts"][1]["changed_index"], 0)
        self.assertEqual(result["counts"][2]["selected_only_correct"], 2)
        self.assertEqual(result["counts"][2]["final_only_correct"], 0)
        self.assertEqual(len(result["choices"]), 4)

    def test_scorer_and_cli(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()) as log, \
                contextlib.redirect_stderr(io.StringIO()):
            root = Path(work)
            rows, scores, out = (root / name for name in ("rows.jsonl", "scores.json", "metrics.json"))
            rows.write_text("".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8")
            model = LinearRewardModel(1, disable_gate=True)
            model.reward_layer.weight.data.fill_(1)
            checkpoint = root / "model.pt"
            torch.save(model.state_dict(), checkpoint)

            def fake_features(prompt, instruction, steps, *args, **kwargs):
                return {"hidden_states": {0: torch.tensor([[[0.], [float(steps[0])]]])},
                        "boundaries": [(0, 1), (1, 2)]}

            with patch.object(swift.AutoTokenizer, "from_pretrained", return_value=None), \
                    patch.object(swift.AutoModelForCausalLM, "from_pretrained", return_value=NS(eval=lambda: None)), \
                    patch.object(swift, "extract_detailed_info_for_reasoning_path", fake_features), \
                    patch.object(sys, "argv", ["get_rewards.py", "--dataset_file", str(rows), "--disable_gate",
                                             "--model_name", "fake", "--reward_model_load", str(checkpoint),
                                             "--output_file", str(scores)]):
                swift.main()
            self.assertIn("Reward head only", log.getvalue())
            self.assertIn("Scoring from text", log.getvalue())
            with patch.object(sys, "argv", ["bon_eval.py", "--dataset_file", str(rows), "--reward_file", str(scores),
                                           "--output_file", str(out), "--k_vals", "1", "2", "--expected_prompts", "2"]):
                bon.main()
            self.assertEqual(json.loads(out.read_text())["our_only"], {"1": 0.0, "2": 100.0})


class PackagedDataTests(unittest.TestCase):
    def test_math_input_paths(self):
        for split in ("train", "test"):
            self.assertEqual(Path(math_input_file(split)).resolve(), ROOT / "data" / f"{split}_math.jsonl")
            self.assertEqual(math_input_file(split, "custom.jsonl"), "custom.jsonl")

    def test_math_split(self):
        data = [[json.loads(r) for r in (ROOT / "data" / f"{part}_math.jsonl").read_bytes().splitlines()]
                for part in ("train", "test")]
        self.assertEqual([len(rows) for rows in data], [6000, 500])
        self.assertEqual(sum(row["unique_id"].startswith("test/") for row in data[0]), 2251)
        for field in ("unique_id", "problem"):
            a, b = [{row[field] for row in rows} for rows in data]
            self.assertEqual([len(a), len(b)], [6000, 500])
            self.assertFalse(a & b)


class AuditRegressionTests(unittest.TestCase):
    def test_imbue_deduplicate_and_split(self):
        # Load without requiring the optional `datasets` package on CPU-only test environments.
        import types
        fake_datasets = types.SimpleNamespace(load_dataset=lambda *a, **kw: [])
        with patch.dict(sys.modules, {"datasets": fake_datasets}):
            from preprocess.process_imbue import deduplicate_and_split
        raw = [
            {"question": "def f(): return 1", "choices": ["1", "2"], "correct_answer": "1"},
            {"question": "def f(): return 1", "choices": ["2", "1"], "correct_answer": "1"},
            {"question": "def g(): return 2", "choices": ["2", "3"], "correct_answer": "2"},
            {"question": "def h(): return 3", "choices": ["3", "4"], "correct_answer": "3"},
        ]
        tr, te = deduplicate_and_split(raw, train_size=2, test_size=1)
        self.assertEqual((len(tr), len(te)), (2, 1))
        tr_q = {r["question"].split("\n\nChoices:")[0] for r in tr}
        te_q = {r["question"].split("\n\nChoices:")[0] for r in te}
        self.assertFalse(tr_q & te_q)
        with self.assertRaises(ValueError):
            deduplicate_and_split(raw, train_size=3, test_size=1)

    def test_coinflip_evaluator_fixes(self):
        self.assertEqual(evaluate_coinflip(r"Therefore $\boxed{\text{Yes}}$.", "Yes")[1:], (True, "Yes"))
        self.assertEqual(evaluate_coinflip("The answer is **Yes**.", "Yes")[1:], (True, "Yes"))
        self.assertEqual(evaluate_coinflip(r"Wait not \boxed{No}, actually \boxed{Yes}.", "Yes")[1:], (True, "Yes"))
        self.assertEqual(evaluate_coinflip("I play the piano.", "No")[1:], (False, ""))
        self.assertEqual(evaluate_coinflip("Final answer: No.", "No")[1:], (True, "No"))

    def test_math_grader_percentage_and_safe_pi(self):
        import importlib.util
        import types

        stubs = {}
        try:
            import sympy  # noqa: F401
        except ImportError:
            fake_sympy = types.ModuleType("sympy")
            fake_sympy.N = lambda x: x
            fake_sympy.simplify = lambda x: x
            fake_parsing = types.ModuleType("sympy.parsing")
            fake_latex = types.ModuleType("sympy.parsing.latex")
            fake_latex.parse_latex = lambda x: x
            fake_expr = types.ModuleType("sympy.parsing.sympy_parser")
            fake_expr.parse_expr = lambda x: x
            stubs = {
                "sympy": fake_sympy,
                "sympy.parsing": fake_parsing,
                "sympy.parsing.latex": fake_latex,
                "sympy.parsing.sympy_parser": fake_expr,
            }

        with patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location(
                "_swift_test_grader", ROOT / "generate" / "generate_utils" / "grader.py"
            )
            grader = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(grader)

        self.assertFalse(grader.math_equal("200", "2"))
        self.assertFalse(grader.math_equal("0.02", "2"))
        self.assertFalse(grader.math_equal("50%", "5000"))
        self.assertFalse(grader.math_equal("1%", "100%"))
        self.assertFalse(grader.math_equal("1+2*3", "(1+2)*3"))
        self.assertTrue(grader.math_equal("2", "2"))
        self.assertTrue(grader.math_equal("50%", "0.5"))
        self.assertTrue(grader.math_equal("0.5", "50%"))
        self.assertTrue(grader.math_equal(r"2\pi", "6.283185"))
        # Malicious expression with \pi must never execute arbitrary Python calls.
        self.assertEqual(
            grader.handle_pi(r"__import__('os').system('echo pwn') + \pi", 3.14),
            "__import__('os').system('echo pwn') + 1*3.14",
        )

    def test_imbue_boxed_brace_in_string_literal(self):
        import importlib.util
        import types
        stubs = {
            "vllm": types.SimpleNamespace(LLM=object, SamplingParams=object),
            "generate.generate_utils": types.ModuleType("generate.generate_utils"),
        }
        with patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location(
                "_swift_test_imbue", ROOT / "generate" / "generate_imbue.py"
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        self.assertEqual(mod.extract_boxed_content(r"Result: \boxed{'CONCRET}'}"), ["'CONCRET}'"])
        self.assertEqual(mod.extract_boxed_content(r"Result: \boxed{'atio}natio}n'}"), ["'atio}natio}n'"])

    def test_fine_tune_baseline_helpers_and_best_state(self):
        import types

        class TinyRewardModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.regression_head = torch.nn.Linear(1, 1, bias=False)
                torch.nn.init.zeros_(self.regression_head.weight)

            def forward(self, input_ids, attention_mask=None):
                return self.regression_head.weight.expand(input_ids.size(0), 1)

            def save_pretrained(self, out_dir):
                torch.save(self.state_dict(), Path(out_dir) / "saved.pt")

        fake_peft = types.SimpleNamespace(
            LoraConfig=lambda **kw: kw,
            get_peft_model=lambda m, cfg: m,
            PeftModel=None,
        )
        with patch.dict(sys.modules, {"peft": fake_peft}):
            from eval import fine_tune_baseline as ft
        dummy = NS(regression_head=object())
        self.assertEqual(ft._detect_reward_head_modules(dummy), ["regression_head"])
        records = [
            {"prompt": f"p{i}", "completions": ["a", "b", "c"], "correctness": [1, 1, 0]}
            for i in range(4)
        ]
        ds_one = ft.PairwiseRewardTrainDataset(None, None, pair_mode="one_per_problem", records=records)
        ds_all = ft.PairwiseRewardTrainDataset(None, None, pair_mode="all_positive", records=records)
        self.assertEqual(len(ds_one), 4)
        self.assertEqual(len(ds_all), 8)
        with self.assertRaises(ValueError):
            ft.PairwiseRewardTrainDataset(None, None, records=[{"prompt": "p", "completions": ["a"], "correctness": [1, 0]}])

        # Verify best validation checkpoint restoration actually captures trainable parameters
        # even though state_dict() tensors have requires_grad=False.
        class FakeTok:
            def __call__(self, text, **kw):
                return {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}

        tiny = TinyRewardModel()
        step_counter = {"n": 0}

        class IncOpt:
            def __init__(self, params, **kw):
                self.params = list(params)
            def zero_grad(self):
                pass
            def step(self):
                step_counter["n"] += 1
                with torch.no_grad():
                    for p in self.params:
                        p.fill_(float(step_counter["n"]))

        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            tr_path = Path(work) / "train.json"
            tr_path.write_text(json.dumps(records), encoding="utf-8")
            out_dir = Path(work) / "out"
            args = NS(
                seed=42, dataset="math", reward_name_or_path="fake", train_file=str(tr_path),
                output_dir=str(out_dir), max_length=32, num_epochs=4, batch_size=2,
                learning_rate=1e-5, weight_decay=1e-5, lora_r=4, lora_alpha=8,
                max_train_samples=None, pair_mode="one_per_problem", train_val_split_ratio=0.5,
            )
            with patch.object(ft, "AutoTokenizer", NS(from_pretrained=lambda *a, **kw: FakeTok())), \
                    patch.object(ft, "AutoModel", NS(from_pretrained=lambda *a, **kw: tiny)), \
                    patch.object(ft.optim, "AdamW", IncOpt):
                ft.train(args)
            saved = torch.load(out_dir / "saved.pt", map_location="cpu", weights_only=True)
            # Epoch 1 reaches weight=1.0 (lowest val loss since chosen-rejected=0 and |r| increases each epoch).
            self.assertEqual(saved["regression_head.weight"].item(), 1.0)

    def test_ultra_prompt_no_leading_spaces(self):
        captured = {}

        def fake_tokenizer(text, return_tensors="pt"):
            captured["text"] = text
            return {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}

        fake_model = lambda **kw: torch.tensor([[0.75]])
        score = compute_reward({"prompt": "1+1?", "response": "2"}, fake_model, fake_tokenizer, "", "cpu", "Ultra")
        self.assertAlmostEqual(score, 0.75)
        self.assertEqual(captured["text"], "Human: 1+1?\n\nAssistant: 2")

    def test_shepherd_prm_modes(self):
        class StepTokenizer:
            def encode(self, text, add_special_tokens=True):
                if text == "+ -":
                    return [3, 4]
                if text == "ки":
                    return [9]
                if text == "q":
                    return [1, 10]
                # "q s1 ки\ns2 ки" -> prompt [1, 10], step1 [11, 9], step2 [12, 9]
                return [1, 10, 11, 9, 12, 9]

            def decode(self, tokens, skip_special_tokens=False):
                return {3: "+", 4: "-"}[tokens[0]]

        def model(ids):
            logits = torch.zeros(1, ids.size(1), 15)
            # Step 1 marker at index 3 -> logit 2.0 (sigmoid ~0.8808), Step 2 at index 5 -> logit 0.0 (sigmoid 0.5)
            logits[0, 3, 3] = 2.0
            logits[0, 5, 3] = 0.0
            return NS(logits=logits)

        sample = {"prompt": "q", "response": "s1\ns2", "steps": ["s1", "s2"]}
        tok = StepTokenizer()
        p1, p2 = 1 / (1 + math.exp(-2.0)), 0.5
        self.assertAlmostEqual(compute_reward(sample, model, tok, "", "cpu", "Shepherd", "prm_min"), min(p1, p2), places=6)
        self.assertAlmostEqual(compute_reward(sample, model, tok, "", "cpu", "Shepherd", "prm_prod"), p1 * p2, places=6)

    def test_ministral_boundaries_preserve_first_token(self):
        class MinistralLikeTokenizer:
            def __init__(self):
                self.vocab = {"<s>": 1, "[INST]": 3, "[/INST]": 4, "</s>": 2}

            def _tok(self, text):
                out = []
                for piece in text.replace("<s>", " <s> ").replace("[INST]", " [INST] ").replace("[/INST]", " [/INST] ").replace("</s>", " </s> ").split():
                    if piece not in self.vocab:
                        self.vocab[piece] = len(self.vocab) + 10
                    out.append(self.vocab[piece])
                return out

            def apply_chat_template(self, conversation, tokenize=True, add_generation_prompt=False,
                                    return_dict=False, return_tensors=None):
                user = conversation[0]["content"]
                if len(conversation) == 1:
                    rendered = f"<s>[INST]{user}[/INST]"
                else:
                    rendered = f"<s>[INST]{user}[/INST]{conversation[1]['content']}</s>"
                if not tokenize:
                    return rendered
                ids = torch.tensor([self._tok(rendered)])
                return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

            def encode(self, text, add_special_tokens=False):
                return self._tok(text)

        tok = MinistralLikeTokenizer()
        _, _, full_ids, bounds = _tokenize_and_find_boundaries("Q", ["Alpha beta.", "Gamma."], "\n\n", tok)
        first_resp_id = full_ids[bounds[1][0]]
        self.assertEqual(first_resp_id, tok.vocab["Alpha"])
        self.assertEqual(bounds[-1][1], len(full_ids))

    def test_extract_candidate_features_empty_boundary_length(self):
        summary = {"correctness": [1]}
        detailed = {"detailed_paths": [{"hidden_states": {0: torch.ones(1, 7, 4)}, "boundaries": []}]}
        feat, label, length = extract_candidate_features(summary, detailed, 0)
        self.assertEqual((tuple(feat.shape), label, length), ((7, 4), 1, 7))

    def test_dataset_label_path_mismatch_rejected(self):
        summary = [{"prompt": "p", "correctness": [1, 0]}]
        detailed = [{"detailed_paths": [{"hidden_states": {0: torch.ones(1, 2, 1)}, "boundaries": [(0, 1), (1, 2)]}]}]
        for cls in (train.InMemoryRewardDataset, train.DPORewardDataset, train.MultiCandidateRewardDataset):
            with self.subTest(cls=cls.__name__), self.assertRaises(ValueError):
                cls(summary, detailed)


if __name__ == "__main__":
    unittest.main()
