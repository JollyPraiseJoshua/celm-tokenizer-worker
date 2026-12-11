import unittest
from experiments.celm_retrieval import BM25Index, build_documents, split_into_chunks, tokenize

class RetrievalTests(unittest.TestCase):
    def test_tokenizer_keeps_domain_terms(self):
        self.assertIn("photosynthesis", tokenize("How does photosynthesis work?"))

    def test_chunking_overlaps_and_covers_tail(self):
        words = [f"word{i}" for i in range(400)]
        chunks = split_into_chunks(" ".join(words), chunk_words=100, overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertIn("word399", chunks[-1])

    def test_retrieves_relevant_passage_first(self):
        rows = [
            {"id": 1, "dataset_id": "general", "content_hash": "a"*64,
             "text_content": "Metal conducts heat away from your hand quickly. Wood is a poor thermal conductor."},
            {"id": 2, "dataset_id": "general", "content_hash": "b"*64,
             "text_content": "The water cycle includes evaporation condensation and precipitation."},
        ]
        index = BM25Index(build_documents(rows))
        results = index.search("Why does a metal spoon feel colder than wood because of thermal conductivity?", 2)
        self.assertTrue(results)
        self.assertEqual(results[0]["record_id"], "1")

    def test_qa_question_and_answer_are_indexed_together(self):
        rows = [{"id": 3, "dataset_id": "qa", "content_hash": "c"*64,
                 "text_content": "Question: What is photosynthesis? Answer: Plants use light energy to make sugars."}]
        index = BM25Index(build_documents(rows))
        results = index.search("How do plants use light energy to make sugars?", 1)
        self.assertEqual(results[0]["record_id"], "3")

    def test_empty_index_rejected(self):
        with self.assertRaises(ValueError):
            BM25Index([])

if __name__ == "__main__":
    unittest.main()

# CI trigger: verify the committed retrieval workflow against this test suite.
