"""Run: python -m unittest discover -s tests -v   (from the project root)"""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks import FAMILIES, LEVELS, Task, make_task, make_tasks, verify  # noqa: E402
from tasks.common import extract_answer, parse_int  # noqa: E402
from tasks.gen_codeexec import run_program  # noqa: E402
from tasks.verify import solution_key  # noqa: E402

N = 60  # tasks per (family, level) in the sweeps below


class TestDeterminismAndSplits(unittest.TestCase):
    def test_deterministic(self):
        for fam in FAMILIES:
            self.assertEqual(make_task(fam, 5, "eval", 7), make_task(fam, 5, "eval", 7))

    def test_partitions_disjoint_and_unique(self):
        # eval / calib / training partition must never share a problem;
        # train and fresh-r<k> share the training partition by design.
        part = {"eval": "eval", "calib": "calib", "train": "tr", "fresh-r0": "tr", "fresh-r1": "tr"}
        for fam in FAMILIES:
            seen = {}
            for split in part:
                tasks = make_tasks(fam, LEVELS, split, N)
                self.assertEqual(len({t.prompt for t in tasks}), len(tasks), f"{fam} {split} has duplicates")
                for t in tasks:
                    other = seen.setdefault(t.prompt, part[split])
                    self.assertEqual(other, part[split], f"{fam} prompt in {other} and {split}")

    def test_eval_size_300_feasible(self):
        for fam in FAMILIES:
            self.assertEqual(len(make_tasks(fam, LEVELS, "eval", 300)), 300 * len(LEVELS))

    def test_bad_split_rejected(self):
        with self.assertRaises(ValueError):
            make_task("arith", 1, "test", 0)

    def test_roundtrip_json(self):
        for fam in FAMILIES:
            t = make_task(fam, 4, "eval", 3)
            self.assertEqual(Task.from_dict(json.loads(json.dumps(t.to_dict()))), t)


class TestReferenceAnswers(unittest.TestCase):
    def test_reference_passes_verifier(self):
        for fam in FAMILIES:
            for t in make_tasks(fam, LEVELS, "eval", N):
                r = verify(t, f"some reasoning\nAnswer: {t.answer}")
                self.assertTrue(r["correct"], (t.uid, t.answer, r))

    def test_wrong_answer_fails(self):
        for fam in ("arith", "codeexec"):
            for t in make_tasks(fam, LEVELS, "eval", 20):
                self.assertFalse(verify(t, f"Answer: {int(t.answer) + 1}")["correct"])

    def test_codeexec_answer_matches_execution(self):
        for t in make_tasks("codeexec", LEVELS, "eval", 20):
            self.assertEqual(str(run_program(t.meta["code"])[t.meta["target"]]), t.answer)
            self.assertIn(f"`{t.meta['target']}`", t.prompt)
            self.assertTrue(0 <= int(t.answer) < 100)

    def test_difficulty_increases(self):
        arith = [len(str(abs(int(t.answer)))) for t in make_tasks("arith", (1, 8), "eval", 40)]
        self.assertLess(sum(arith[:40]), sum(arith[40:]))
        code = [len(make_task("codeexec", lv, "eval", 0).meta["code"].splitlines()) for lv in (1, 8)]
        self.assertLess(code[0], code[1])


class TestCountdown(unittest.TestCase):
    def setUp(self):
        self.t = make_task("countdown", 3, "eval", 0)
        self.nums, self.target = self.t.meta["numbers"], self.t.meta["target"]

    def test_target_in_range_and_not_trivial(self):
        for t in make_tasks("countdown", LEVELS, "eval", N):
            self.assertTrue(10 <= t.meta["target"] <= 999)
            self.assertNotIn(t.meta["target"], t.meta["numbers"])
            self.assertEqual(len(t.meta["numbers"]), {1: 3, 2: 3, 3: 4, 4: 4, 5: 5, 6: 5, 7: 6, 8: 6}[t.level])

    def test_accepts_equation_forms(self):
        ref = self.t.answer
        for s in (f"Answer: {ref} = {self.target}", f"Answer: {self.target} = {ref}", f"Answer: $\\boxed{{{ref}}}$"):
            self.assertTrue(verify(self.t, s)["correct"], s)

    def test_rejects_unavailable_or_reused_numbers(self):
        r = verify(self.t, f"Answer: {self.target} + 0")
        self.assertFalse(r["correct"])
        big = max(self.nums)
        if Counter(self.nums)[big] == 1:
            self.assertEqual(verify(self.t, f"Answer: {big} + {big}")["reason"], "number_not_available")

    def test_rejects_fraction_intermediate_and_code(self):
        t = Task("countdown", 1, "eval", 0, "", "", {"numbers": [3, 6, 4], "target": 8})
        self.assertFalse(verify(t, "Answer: 4 / 6 * 3 * 4")["correct"])  # 4/6 not integer
        self.assertTrue(verify(t, "Answer: 6 / 3 * 4")["correct"])
        self.assertTrue(verify(t, "Answer: (6 - 4) * 4")["correct"] is False)  # 4 used twice
        r = verify(t, "Answer: __import__('os')")  # never executed, only walked as an AST
        self.assertFalse(r["correct"])
        self.assertEqual(r["reason"], "disallowed_Call")

    def test_must_use_all_numbers(self):
        t = Task("countdown", 1, "eval", 0, "", "", {"numbers": [2, 3, 4, 5], "target": 20})
        self.assertEqual(verify(t, "Answer: 4 * 5")["reason"], "not_all_numbers_used")
        self.assertTrue(verify(t, "Answer: (2 + 3) * 4 * 5 / 5")["correct"] is False)  # 5 used twice

    def test_solution_key_distinguishes_modes(self):
        t = Task("countdown", 1, "eval", 0, "", "", {"numbers": [1, 2, 3, 4], "target": 10})
        k1 = solution_key(t, "Answer: 1 + 2 + 3 + 4")
        k2 = solution_key(t, "Answer: (4 * 3 - 2) * 1")
        self.assertNotEqual(k1, k2)
        self.assertTrue(k1.startswith("ok:") and k2.startswith("ok:"))


class TestExtraction(unittest.TestCase):
    def test_extract_last_marker(self):
        self.assertEqual(extract_answer("Answer: 3\nwait\nAnswer: 5"), "5")
        self.assertEqual(extract_answer("**Answer:** 1,234."), "1,234")
        self.assertIsNone(extract_answer("no marker here"))

    def test_parse_int(self):
        self.assertEqual(parse_int("1,234"), 1234)
        self.assertEqual(parse_int("a = 3 + 4 = 7"), 7)
        self.assertEqual(parse_int("-56"), -56)
        self.assertIsNone(parse_int("none"))


if __name__ == "__main__":
    unittest.main()
