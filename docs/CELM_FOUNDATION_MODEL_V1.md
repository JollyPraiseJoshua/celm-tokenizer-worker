# CELM Foundation Model v1 — engineering direction

## Product objective

CELM is CODE EASIER's general-purpose language model. It must learn transferable language and conceptual patterns, understand instructions and context, and generate coherent answers to unfamiliar questions. Coding and project construction are later capabilities built on the same model plus execution tools; they are not separate foundation models.

Retrieval is supporting infrastructure. It may provide evidence the model does not know, but must not substitute for the model's own language modelling and generation.

## What the repository proves today

- The persisted byte-level BPE tokenizer release is `celm-byte-bpe-0.1-dev`, vocabulary size **19,474**, with PAD ID 1 and EOS ID 4. The release manifest records held-out tokenizer round-trip verification.
- The TinyGPT used by the current combined pilot is only 2 layers, width 128, 4 heads, context 256, approximately 2.92M parameters.
- The combined pilot already has the correct broad *sequence* of objectives: general-text next-token pretraining followed by Q&A instruction fine-tuning. But it uses a very small model and a small general corpus.
- A separate 101-record final test set exists and must remain untouched during data preparation, architecture selection, training, and tuning.
- Earlier unfamiliar-question generation was largely incoherent. The current model is therefore an experimental baseline, not a capable general-purpose assistant.

## Non-negotiable training design

### 1. One causal decoder language model

Use one decoder-only Transformer trained with causal next-token prediction. The same model learns language, concepts, code syntax, and response generation. Do not bolt rule-based intent detection on as a substitute for learned representations.

The next implementation should use a configurable, well-tested decoder architecture with:
- causal self-attention and correct padding/target masks;
- pre-normalization, residual connections, GELU or SwiGLU feed-forward blocks;
- tied token embeddings/output head where appropriate;
- configurable width, depth, heads, context length, dropout and optimizer;
- deterministic checkpoints containing model and tokenizer manifests;
- gradient clipping, learning-rate warmup/decay, validation and best-checkpoint selection.

Do not claim that any chosen parameter count guarantees ChatGPT-like capability. Model size must be chosen against actual token volume, hardware, runtime and budget.

### 2. Two training phases, one model

**Phase A — general pretraining:** causal next-token prediction over coherent, rights-cleared, diverse English documents. Preserve document boundaries with EOS. Keep train and validation splits separate. Avoid over-weighting repeated or near-duplicate sources.

**Phase B — instruction fine-tuning:** continue training the same weights on high-quality instructions, questions, conversations, explanations and worked solutions. Mask loss on prompt tokens so the model learns to generate the response. Preserve complete explanations; measure truncation and do not silently cut long answers.

Instruction tuning complements pretraining. It cannot compensate for a weak language foundation or a tiny, unbalanced corpus.

### 3. Evaluation that tests capability

Use a protected test set only once the model and evaluation protocol are frozen. Add a separate, human-authored evaluation suite covering unfamiliar topics, explanation, comparison, arithmetic, multi-step reasoning, code, instruction following and follow-up context. Score semantic correctness, relevance, reasoning, completeness, coherence and uncertainty with a human rubric. Loss/perplexity and token overlap are diagnostics, not proof of intelligence.

No test examples may enter training, retrieval tuning, prompt design or repeated model selection.

## Current data and feasibility gate

The repository has roughly 1.3 million words of general text and 25,000 Q&A records in the previously audited corpus. The general set is heavily skewed toward literature/prose, and only a small fraction is explicit educational explanation. This is not enough diverse text to train a competitive general-purpose model from scratch. More parameters on the same small corpus would likely worsen overfitting rather than create broad capability.

Therefore the immediate implementation is a **read-only corpus readiness audit**. It measures the exact usable token volume, split balance, domain/content-type balance, Q&A parse rate, answer lengths and cross-dataset duplicate hashes using the persisted tokenizer. It does not train, write to Supabase, or read the protected 101-record test set.

The audit result is the evidence needed to choose a realistic first model size and decide how much additional clean text is required. Do not start another training run until this gate is reviewed.

## Scope boundaries

In this milestone:
- add a reproducible read-only readiness audit and report;
- document the unified foundation-model training direction;
- preserve the existing model checkpoint, datasets and protected test set;
- do not mutate Supabase, alter the tokenizer release, or launch training.

After the audit:
1. establish a rights-cleared, balanced pretraining corpus and token target;
2. choose a model configuration that the available compute can actually train;
3. implement the unified pretraining + instruction fine-tuning pipeline;
4. run small controlled experiments and evaluate generations before scaling.

## Success definition

CELM is progressing only when a frozen model produces correct, relevant, coherent and explanatory answers to genuinely unfamiliar questions, with reliable follow-up handling. A successful workflow, lower loss, retrieved passage or memorized training answer alone is not success.
