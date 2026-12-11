import unittest
from experiments.celm_question_planner import make_plan

class QuestionPlannerTests(unittest.TestCase):
    def test_explanation_question(self):
        plan = make_plan("Why does metal feel colder than wood at the same temperature?")
        self.assertEqual(plan["intent"], "explanation")
        self.assertIn("causes or mechanisms", plan["information_needed"])
        self.assertIn("conversational", plan["response_style"])

    def test_comparison_question(self):
        plan = make_plan("Compare encryption and hashing.")
        self.assertEqual(plan["intent"], "comparison")
        self.assertIn("important similarities and differences", plan["information_needed"])

    def test_practical_guidance(self):
        plan = make_plan("How can I start a small poultry business?")
        self.assertEqual(plan["intent"], "practical_guidance")
        self.assertIn("ordered practical steps", plan["information_needed"])

    def test_affordability_question_extracts_cost_needs(self):
        plan = make_plan("How can a farmer improve soil fertility without spending too much money?")
        self.assertEqual(plan["intent"], "practical_guidance")
        self.assertIn("lower-cost alternatives", plan["information_needed"])

    def test_current_information_flag(self):
        plan = make_plan("What is the latest exchange rate today?")
        self.assertTrue(plan["requires_current_information"])

    def test_contextual_follow_up_flag(self):
        plan = make_plan("What about its effects?", "We were discussing soil erosion.")
        self.assertTrue(plan["conversation_context_used"])

    def test_short_follow_up_requests_context(self):
        plan = make_plan("Why is that?")
        self.assertTrue(plan["needs_clarification_or_context"])

    def test_empty_question_rejected(self):
        with self.assertRaises(ValueError):
            make_plan("  ")

if __name__ == "__main__":
    unittest.main()
