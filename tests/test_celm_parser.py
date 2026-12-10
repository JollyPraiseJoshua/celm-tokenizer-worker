import unittest
from experiments.train_answer_only_v3 import parse_qa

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

if __name__ == "__main__":
    unittest.main()
