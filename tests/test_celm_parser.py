import unittest
import experiments.train_answer_only_v3 as trainer
from experiments.train_answer_only_v3 import parse_qa, make_examples, IGNORE_ID, EOS_ID, PAD_ID

class FakeEncoding:
    def __init__(self, ids): self.ids = ids

class FakeTokenizer:
    def encode(self, text):
        # Stable toy IDs: prompt starts with 10; answer text maps to 20+.
        if text.startswith("Question: "):
            return FakeEncoding([10, 11, 12])
        return FakeEncoding([20, 21, 22, 23])
    def decode(self, ids): return str(ids)

class ParserTests(unittest.TestCase):
    def test_question_answer(self):
        self.assertEqual(parse_qa("Question: What is X? Answer: X is a concept."),
            ("What is X?", "X is a concept.", "question_answer"))

    def test_short_q_a(self):
        self.assertEqual(parse_qa("Q: Why? A: Because."),
            ("Why?", "Because.", "short_qa"))

    def test_instruction_and_explanation_are_preserved(self):
        parsed = parse_qa('Instruction: "Explain gravity."\\nAnswer:\\nGravity attracts masses.\\nExplanation: It acts between objects with mass.')
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed[0], "Explain gravity.")
        self.assertIn("Gravity attracts masses.", parsed[1])
        self.assertIn("Explanation: It acts between objects with mass.", parsed[1])
        self.assertEqual(parsed[2], "instruction_answer")

    def test_blank_or_malformed_rejected(self):
        self.assertIsNone(parse_qa(""))
        self.assertIsNone(parse_qa("Q: A:"))
        self.assertIsNone(parse_qa("unlabelled text"))

    def test_answer_only_alignment_eos_and_padding(self):
        audit = {}
        examples = make_examples(FakeTokenizer(), [("q", "a")], audit)
        x, y = examples[0]
        self.assertEqual(y[:3].tolist(), [IGNORE_ID, IGNORE_ID, 20])
        self.assertEqual(int(y[6]), EOS_ID)
        self.assertTrue(all(v == IGNORE_ID for v in y[7:].tolist()))
        self.assertEqual(audit["examples"], 1)

    def test_answer_truncation_is_reported(self):
        audit = {}
        original = trainer.SEQ_LEN
        try:
            trainer.SEQ_LEN = 6
            make_examples(FakeTokenizer(), [("q", "long answer")], audit)
        finally:
            trainer.SEQ_LEN = original
        self.assertEqual(audit["answer_truncated"], 1)
        self.assertLess(audit["answer_token_retention"], 1.0)

if __name__ == "__main__":
    unittest.main()
