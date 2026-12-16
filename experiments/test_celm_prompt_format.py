"""Regression tests for CELM shared retrieval prompt parsing."""
import json
import unittest
from pathlib import Path
from celm_prompt_format import split_retrieval_prompt

class RetrievalPromptParserTests(unittest.TestCase):
    def test_all_retrieval_training_rows_parse(self):
        path = Path(__file__).parent / "data" / "experimental-learning-v1.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        retrieval = [row for row in rows if row.get("category") == "retrieval_decision"]
        self.assertEqual(len(retrieval), 12)
        for row in retrieval:
            with self.subTest(record_id=row["id"]):
                question, evidence = split_retrieval_prompt(row["prompt"])
                self.assertTrue(question)
                self.assertTrue(evidence)
                self.assertNotIn("Choose the next action", evidence)

    def test_missing_evidence_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Evidence"):
            split_retrieval_prompt("Question: Explain photosynthesis.")

    def test_missing_question_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Question"):
            split_retrieval_prompt("Evidence: none. Choose the next action.")

if __name__ == "__main__":
    unittest.main()
