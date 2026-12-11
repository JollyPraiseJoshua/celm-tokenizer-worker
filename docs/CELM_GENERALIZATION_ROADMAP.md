# CELM generalisation development roadmap

## Objective

Move CELM from reproducing familiar question-answer pairs toward answering unfamiliar questions with relevant, coherent explanations. Passing a training workflow is not evidence of this capability.

## Baseline findings

The combined pilot used a roughly 2.92-million-parameter TinyGPT model, about 1.36 million general-language tokens, 8,192 Q&A training examples and 2,504 Q&A validation examples. It ran successfully, but its generated answers were frequently repetitive and its unseen-validation reference-token overlap F1 was about 0.10. These results establish a weak baseline, not general language competence.

## Non-negotiable evaluation rules

1. Keep the protected 101-record final test set inaccessible during development and tuning.
2. Keep a fixed development validation suite, plus a separate challenge suite written after training and kept out of training data.
3. Report workflow execution, training metrics, and answer quality separately.
4. Judge generated answers for relevance, factual correctness, explanation quality, coverage of the question, and whether the answer admits uncertainty.
5. Compare exact familiar examples, paraphrased questions, unseen questions within known subjects, and questions from held-out subjects.
6. Preserve every baseline checkpoint and its report. Never overwrite the best known checkpoint.
7. Do not add synthetic or scraped data without provenance, license/usage review, deduplication, quality checks, and contamination checks.

## Development phases

### Phase 1 — Data inventory and quality audit

Before another training run, inventory the approved general corpus and Q&A corpus by source, subject, content type, language, document/answer length, duplicate rate, and train/validation split. Identify subject gaps and records that are too short, malformed, repetitive, or answer only by copying a phrase. Confirm that no validation or protected-test content leaks into training.

Deliverable: a machine-readable corpus audit and a reviewed list of high-priority gaps. Do not change existing records during the audit.

### Phase 2 — Expand high-quality general-language pretraining

Increase the volume and breadth of licensed English text substantially. Prioritise explanatory prose, educational material, reference-style writing, science, mathematics, history, computing, everyday practical knowledge, and clear long-form passages. Keep source metadata and deduplicate at document and passage level. The current pilot corpus is too small to support broad language generalisation.

Deliverable: a reproducible, provenance-aware corpus build with stable train/validation partitions.

### Phase 3 — Improve the model only alongside data

The current 2.9M-parameter model is a pilot. Test larger decoder-only transformer configurations only after measuring available training tokens and compute. Run controlled scaling experiments (for example, several parameter sizes) on the same data and token budget. Track training/validation loss, tokens processed, throughput, memory, and generation quality. Do not assume that adding parameters alone creates intelligence; model size, data quantity/quality, and training compute must be balanced.

Deliverable: a scaling comparison and a selected architecture justified by measured results.

### Phase 4 — Instruction and reasoning training

Build a separate, quality-controlled instruction dataset covering:
- direct factual questions with explanations;
- paraphrases and alternate wording;
- multi-step arithmetic and logic with worked reasoning;
- comparisons, causes, consequences, and definitions;
- applying concepts to new scenarios;
- summarisation and explanation at different levels;
- multi-turn context, topic changes, and follow-up references;
- safe uncertainty responses when evidence is insufficient.

Use answer rubrics and independent quality checks. Avoid training CELM to expose hidden chain-of-thought; train it to provide concise, useful explanations and verifiable steps instead.

Deliverable: instruction-tuning data with subject and task coverage reports.

### Phase 5 — Blind generalisation evaluation

Construct challenge questions after the training corpus and split are frozen. Include paraphrases, unfamiliar combinations of known concepts, held-out subjects, practical scenarios, and multi-turn conversations. Have answers graded against explicit rubrics, preferably by independent human review. Automated token overlap is a diagnostic only, not a reliable measure of answer correctness.

Deliverable: a report showing performance by task and subject, with examples of successes and failures.

## Gate before claiming progress

Do not claim CELM can answer general questions until it consistently produces relevant, coherent, factually supported explanations on the blind challenge suite. If it fails, diagnose whether the limiting factor is data coverage, model capacity, optimization, context length, or decoding before changing several things at once.

## Immediate next action

Run Phase 1: a read-only inventory and quality audit of the current approved general-language and Q&A training/validation records. Preserve the 101-record protected test set and make no database writes. Use that audit to decide exactly what data to add before choosing a larger model.
