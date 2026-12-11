# CELM generalisation development plan

## Objective

Build an English-first, decoder-only language model that can produce useful answers to unfamiliar questions, explain its answers, and later support project construction. Do not treat recall of training prompts as evidence of generalisation.

## Verified starting point (2026-12-11)

Read-only database counts from `celm.training_examples`, restricted to the two current datasets and rows with `review_status='approved'` and `quality_status='passed'`:

- Q&A dataset `05ed0fa6-6e6f-42ad-80d9-415c87abbc8f`: 22,489 train rows (19,099 `instruction_qa` + 3,390 `qa`; 22,475 distinct hashes) and 2,511 validation rows (2,301 `instruction_qa` + 210 `qa`; 2,510 distinct hashes).
- General dataset `13df9c14-bcde-455d-a417-8018031a5f18`: 603 approved/passed train rows across prose, explanatory prose, educational explanation, textbook sections/chapters and literature/paratext; 30 validation prose rows.
- The combined pilot used 8,192 Q&A train examples, not all currently approved Q&A rows. It used 363 general-language documents (approximately 1.36M tokens) after excluding 240 pending-rights/quality literary and paratext rows.
- Baseline architecture: TinyGPT, 2.92M parameters, width 128, 2 layers, 4 heads, sequence length 256, 19,474-token byte-level BPE.
- Baseline generation was incoherent on unfamiliar validation prompts (mean reference token-overlap F1 about 0.10). This is a failed generalisation result, even though the training workflow completed.

## Non-negotiable data boundaries

- Never train on the protected 101-record evaluation set.
- Keep validation examples out of training and do not tune repeatedly against them.
- Preserve the combined-pilot checkpoint and report as an immutable baseline.
- Do not modify Supabase rows or approve pending records as part of training.
- Record source, licence/permission, language, domain, deduplication and split provenance for every new corpus.
- Do not ingest copyrighted books or scraped material without a clear lawful basis and documented permission.

## Development sequence

### Phase 1 — Expand and audit general-language pretraining corpus

The current general corpus is too small and narrow to teach broad language modelling. Acquire substantially more clean English text from sources whose licences/permissions permit model training. Prioritise:
- clear explanatory prose and educational material across mathematics, science, computing, history, geography, civics, health information and everyday practical topics;
- coherent long-form text, definitions, examples, descriptions, comparisons and cause/effect explanations;
- diverse sentence structures and vocabulary, not only Q&A templates.

Deduplicate at document and near-duplicate levels. Keep source-level provenance and a source-held-out validation set. Report total documents, words, tokenizer tokens, domain distribution, average length, duplicates and licence status before training.

### Phase 2 — Establish a credible model-capacity experiment

Do not blindly enlarge the model. Create a controlled comparison with the same tokenizer, corpus, data split and training-token budget:
- baseline: existing 2.92M parameter model;
- candidate: a larger decoder-only transformer (initial target around 20–30M parameters if available compute permits);
- document memory, sequence length, optimizer, learning-rate schedule, batch/gradient accumulation, total training tokens, wall time and peak memory.

If the larger model cannot be trained within available CPU/GPU resources, report the constraint and use a smaller intermediate size. Do not silently change the data or evaluation split between runs.

### Phase 3 — Train language modelling before instruction tuning

First train next-token prediction on the expanded general corpus. Then fine-tune on a balanced, quality-controlled instruction mixture. Use the approved Q&A corpus fully only after parsing and deduplication checks; the present pipeline's fixed 8,192 cap leaves many approved examples unused.

Instruction mixture should include:
- direct factual questions with complete answers;
- explain-why and explain-how answers;
- multi-step arithmetic and logic with worked reasoning;
- definitions, comparisons, summaries and classification;
- multi-turn context retention and topic changes;
- paraphrased questions and unfamiliar combinations of known concepts;
- appropriate uncertainty and refusal when information is insufficient.

Avoid answer-only memorisation as the sole training objective. Keep complete explanations, but ensure answer lengths fit the context window; use longer context windows in the larger-model experiment.

### Phase 4 — Generalisation evaluation

Create a new sealed evaluation set with source-held-out and question-template-held-out examples. Include domains and task types not present in the training sources. Score:
- relevance to the question;
- factual correctness against references;
- explanation completeness and logical consistency;
- ability to handle paraphrases and novel combinations;
- multi-turn context tracking and topic changes;
- hallucination/uncertainty calibration;
- fluency and repetition.

Use human review for answer quality. Token overlap and validation loss are diagnostic metrics only, not proof of correctness. Report results by domain and task, plus failure examples. Do not tune on the final sealed test set.

## Acceptance gate

Do not call CELM broadly capable until it consistently produces relevant, factually sound, explanation-rich answers on unseen questions across multiple domains and question forms, with independently reviewed evaluation results. Training workflow success alone is never an acceptance criterion.

## Immediate next actions

1. Build a corpus inventory and quality report for all approved general and Q&A data, including source labels and per-domain coverage.
2. Acquire and document a lawful, much larger English general-text corpus.
3. Implement a configurable model-size and context-length experiment, retaining the current checkpoint as baseline.
4. Train a general-language model first, then instruction-tune.
5. Evaluate only on new sealed generalisation tests.
