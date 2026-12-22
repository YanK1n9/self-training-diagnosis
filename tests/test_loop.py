"""Selection and metric logic (no GPU). Run: python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loop.metrics import logit_p, score_problem, summarize  # noqa: E402
from loop.select import build_sft_data, mv_select, star_select  # noqa: E402
from tasks import make_task  # noqa: E402


def row(task, answers, finish=None):
    texts = [f"reasoning {i}\nAnswer: {a}" for i, a in enumerate(answers)]
    return {"uid": task.uid, "texts": texts, "finish": finish or ["stop"] * len(texts),
            "ntok": [10] * len(texts), "lp": [-0.5] * len(texts)}


class TestSelect(unittest.TestCase):
    def setUp(self):
        self.t = make_task("arith", 3, "train", 0)
        self.ok, self.bad = int(self.t.answer), int(self.t.answer) + 7

    def test_star_keeps_only_correct_and_caps(self):
        r = row(self.t, [self.bad, self.ok, self.ok, self.ok])
        s = star_select(self.t, r["texts"], r["finish"], max_per_problem=2)
        self.assertEqual(s["keep"], [1, 2])

    def test_star_skips_truncated(self):
        r = row(self.t, [self.ok, self.ok], finish=["length", "stop"])
        self.assertEqual(star_select(self.t, r["texts"], r["finish"])["keep"], [1])

    def test_mv_follows_plurality_even_if_wrong(self):
        r = row(self.t, [self.bad, self.bad, self.bad, self.ok, self.ok])
        s = mv_select(self.t, r["texts"], r["finish"], vote_k=5)
        self.assertEqual(s["keep"], [0, 1])
        self.assertFalse(s["label_correct"])

    def test_mv_requires_min_votes(self):
        r = row(self.t, [self.ok, self.bad, self.ok + 1, self.ok + 2])
        self.assertEqual(mv_select(self.t, r["texts"], r["finish"], vote_k=4)["keep"], [])

    def test_build_sft_precision(self):
        t2 = make_task("arith", 3, "train", 1)
        a2 = int(t2.answer)
        rows = [row(self.t, [self.bad] * 3 + [self.ok]), row(t2, [a2] * 4)]
        data, st = build_sft_data([self.t, t2], rows, "mv")
        self.assertEqual(st["n_problems_kept"], 2)
        self.assertEqual(st["label_precision"], 0.5)
        self.assertEqual(st["data_precision"], 0.5)
        data, st = build_sft_data([self.t, t2], rows, "star")
        self.assertEqual(st["data_precision"], 1.0)


class TestMetrics(unittest.TestCase):
    def test_score_and_summary(self):
        t = make_task("codeexec", 2, "eval", 0)
        ok = int(t.answer)
        s = score_problem(t, row(t, [ok, ok, (ok + 1) % 100, "x"], finish=["stop", "stop", "stop", "length"]))
        self.assertEqual((s["correct"], s["truncated"], s["n_distinct"]), (2, 1, 2))
        summ = summarize([s])
        self.assertAlmostEqual(summ["all"]["mean_p"], 0.5)
        self.assertEqual(summ["all"]["coverage"], 1.0)
        self.assertIn("codeexec-L2", summ["by_level"])

    def test_logit_finite_and_monotone(self):
        vals = [logit_p(c, 32) for c in range(33)]
        self.assertTrue(all(b > a for a, b in zip(vals, vals[1:])))
        self.assertAlmostEqual(logit_p(16, 32), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()


def test_head_row_matches_n():
    from loop.metrics import head_row
    r = {"uid": "u", "texts": list("abcd"), "finish": ["stop"] * 4, "ntok": [1, 2, 3, 4], "lp": [0.0] * 4}
    h = head_row(r, 2)
    assert h["uid"] == "u" and h["texts"] == ["a", "b"] and h["ntok"] == [1, 2]
    assert logit_p(0, 128) < logit_p(0, 32)  # the bias the matched x removes
