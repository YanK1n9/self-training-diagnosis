import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks import Task, verify  # noqa: E402
from tasks.bench import slice_bounds  # noqa: E402
from tasks.verify import solution_key  # noqa: E402


class TestBench(unittest.TestCase):
    def ok(self, text, ref="18"):
        return verify(Task("math", 1, "eval", 0, "q", ref), text)["correct"]

    def test_accepts_equivalent_integers(self):
        for a in ("18", "$18$", "\\$18", "$18.00", "**18**", "18 dollars", "\\boxed{18}", "$\\boxed{18}$", "x = 18", "3 + 15 = 18",
                  "18\\text{ cm}", "18^\\circ", "18%", "18.", "18 \\, \\text{cm}^2", "18\\text{ ft}^{3}"):
            self.assertTrue(self.ok(f"work\nAnswer: {a}"), a)
        self.assertTrue(self.ok("so we get \\[\\boxed{18}\\]"))
        self.assertTrue(self.ok("**Answer:** 18"))
        self.assertTrue(self.ok("Answer: 1,234", "1234"))
        self.assertTrue(self.ok("Answer: -7", "-7"))

    def test_rejects_non_integers_that_contain_the_number(self):
        for a in ("\\frac{1}{18}", "1/18", "18.5", "18\\sqrt{2}", "18\\pi", "2, 18", "2^{18}", "18x + 1", "18x^2", "(3, 18)"):
            self.assertFalse(self.ok(f"Answer: {a}"), a)
        self.assertFalse(self.ok("the total is 18"))

    def test_vote_keys(self):
        t = Task("math", 1, "eval", 0, "q", "18")
        self.assertEqual(solution_key(t, "Answer: $18.00"), solution_key(t, "Answer: \\boxed{18}"))
        self.assertNotEqual(solution_key(t, "Answer: \\frac{1}{18}"), solution_key(t, "Answer: 18"))

    def test_huge_numbers(self):
        t = Task("math", 1, "eval", 0, "q", "12345678901234567891")
        self.assertTrue(verify(t, "Answer: 12,345,678,901,234,567,891")["correct"])
        self.assertFalse(verify(t, "Answer: 12345678901234567890")["correct"])
        for n in (400, 5000):  # used to overflow float / int parsing
            self.assertFalse(verify(t, "Answer: " + "9" * n)["correct"])
            self.assertIsNotNone(solution_key(t, "Answer: " + "9" * n))
        self.assertEqual(solution_key(t, "Answer: 2.50"), solution_key(t, "Answer: 2.5"))

    def test_slices_never_overlap(self):
        spans = [slice_bounds(f"fresh-r{k}", 496, 4500)[1:] for k in range(1, 9)] + [slice_bounds("calib", 200, 4500)[1:]]
        for (a, b), (c, d) in zip(sorted(spans), sorted(spans)[1:]):
            self.assertLessEqual(b, c)
        self.assertEqual(slice_bounds("eval", 304, 4500)[0], "test")
        with self.assertRaises(ValueError):
            slice_bounds("fresh-r9", 496, 4500)


if __name__ == "__main__":
    unittest.main()
