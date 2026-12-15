#!/usr/bin/env python3
"""Question-based qualitative test of the trained CELM checkpoint."""
import json, os, sys
from pathlib import Path

# Running a file under experiments/ puts that directory first on sys.path.
# Add the repository root so the inference package can be imported reliably.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from inference.celm_chat import CELMChat

QUESTIONS = [
    "What is photosynthesis, and why is it important?",
    "Explain how a computer program uses a loop.",
    "Why do objects fall toward the Earth?",
    "What is the difference between a country and a continent?",
    "How can clean drinking water be made safer?",
    "Explain the idea of supply and demand with a simple example.",
    "What causes day and night on Earth?",
    "How would you plan a simple personal budget?",
    "What is an algorithm, and give a real-life example.",
    "Why should scientific claims be tested with evidence?",
]

def main():
    chat = CELMChat()
    results = []
    for i, question in enumerate(QUESTIONS, 1):
        prompt = "Question: " + question + "\nAnswer:"
        answer = chat.generate(prompt, max_new_tokens=90)
        results.append({"number": i, "question": question, "generated_answer": answer})
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)

    controller_question = "What is photosynthesis?"
    controller_raw = chat.generate(
        "CELM RESEARCH CONTROLLER. Output one JSON object only. Choose exactly one action: "
        "search_internal, search_web, read_webpage, answer, insufficient. "
        "You decide whether evidence is sufficient. "
        "QUESTION: " + controller_question +
        "\nRETRIEVED EVIDENCE: []\nYOUR NEXT ACTION JSON:",
        max_new_tokens=105,
    )
    report = {
        "status": "completed",
        "model_checkpoint": os.getenv("CELM_CHECKPOINT"),
        "tokenizer": os.getenv("CELM_TOKENIZER"),
        "tokenizer_version": "celm-byte-bpe-0.3",
        "question_count": len(results),
        "questions_are_novel_probes": True,
        "training_performed": False,
        "held_out_evaluation_records_used": 0,
        "question_results": results,
        "controller_probe": {
            "question": controller_question,
            "raw_model_output": controller_raw,
        },
        "limitations": [
            "This is a qualitative question probe, not a statistically representative benchmark.",
            "The checkpoint was trained for one epoch and has not yet been instruction-tuned.",
            "Generated text must be reviewed for factual accuracy; tokenizer linkage alone does not establish answer quality."
        ]
    }
    Path("celm-question-test-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("REPORT_WRITTEN=celm-question-test-report.json", flush=True)

if __name__ == "__main__":
    main()

# Test-only probe suite; never reads or modifies the held-out evaluation dataset.
