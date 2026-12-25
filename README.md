# CELM Tokenizer Worker

A GitHub Actions worker for training CELM's first English byte-level BPE tokenizer from the approved Supabase corpus view.

## Safety and scope

- Reads only `celm.tokenizer_training_corpus_v1`.
- Fetches corpus text at runtime; no dataset text or credentials are committed.
- Verifies the expected record count, character count, normalized SHA-256 hashes, duplicate hashes, and initial token IDs.
- Exports tokenizer artifacts and an audit report as a GitHub Actions artifact.
- Persists versioned tokenizer artifacts in the private `celm-tokenizer-artifacts` Supabase Storage bucket and registers metadata in `celm.tokenizer_versions` after verifying the uploaded tokenizer SHA-256.
- Committing these files does not start training. Training starts only when you manually run the workflow.

## Trained CELM tokenizer

- Tokenizer version: `celm-byte-bpe-0.3`
- Algorithm: byte-level BPE
- Source: `celm.tokenizer_training_snapshot_v1`
- Verified corpus: 187,673 records and 264,259,439 characters
- Vocabulary: 32,000 tokens (256 byte tokens and 5 reserved special tokens before learned merges)
- Learned merges: 31,739 (including three merge rules whose text begins with `#`; only the first line of `celm-merges.txt` is a format header)
- Special-token IDs: `<|endoftext|>` 0, `<|pad|>` 1, `<|unk|>` 2, `<|bos|>` 3, `<|eos|>` 4

The worker stops if the prepared snapshot differs from the expected record or character counts or fails integrity checks.

## GitHub Actions secrets

Open **Settings → Secrets and variables → Actions** and add:

1. `SUPABASE_URL` = `https://xyuqahhcfcqnpvvxppkf.supabase.co`
2. `SUPABASE_SERVICE_ROLE_KEY` = the service-role key from the Supabase project API settings.

Keep the service-role key secret. Never commit it or print it in logs. It is used only inside the GitHub-hosted runner. Because it bypasses RLS, keep repository access limited to trusted collaborators.

## Run manually

1. Add both Actions secrets.
2. Open **Actions**.
3. Select **Train CELM tokenizer** → **Run workflow**.
4. Keep the first-run defaults: vocabulary size 32,000 and minimum pair frequency 2.
5. Download `celm-tokenizer-artifacts` and inspect `training-report.json`.

## Output

- `celm-tokenizer.json`
- `celm-vocab.json`
- `celm-merges.txt`
- `training-report.json`

The worker persists the artifacts under a versioned SHA-256 path and records the paths, vocabulary size, merge count, and special-token IDs in `celm.tokenizer_versions`.

## Local run

Python 3.11:

```bash
python -m pip install -r requirements.txt
export SUPABASE_URL="https://xyuqahhcfcqnpvvxppkf.supabase.co"
export SUPABASE_SERVICE_ROLE_KEY="YOUR_SECRET"
python trainer/train_tokenizer.py
```

## Important

Tokenizer training learns subword merge rules. It does not train CELM to answer questions or reason. The held-out 101-record evaluation set is not fetched by this worker.

## CELM language-model pilot (separate from tokenizer training)

A small, CPU-only next-token prediction experiment is provided separately:

- Script: `experiments/train_tiny_lm.py`
- Workflow: `.github/workflows/train-tiny-lm.yml`
- Dependencies: `requirements-lm.txt`
- Loads `celm-byte-bpe-0.3` from the private Supabase Storage bucket through the `celm.tokenizer_versions` registry, verifies the tokenizer SHA-256, and checks the 32,000-token vocabulary and special-token IDs.
- Runs `experiments/test_tokenizer_integration.py` before any model training to verify text round trips, token ID bounds, embedding/output dimensions, and finite network logits.
- Reads the deduplicated union of the approved training snapshot and the former validation snapshot: 191,414 source rows, 191,214 unique records, and 265,682,006 characters. It does not read the held-out test split.
- Uses sequence length 128, batch size 16, and one initial epoch in the first full-corpus run.
- Deduplicates using stored content hashes within each split.
- Never reads the held-out test split or the separate 101-record evaluation set.
- Initializes token and position embeddings with a small normal distribution, with the padding embedding kept at zero.
- Records initial validation loss and logit scale, and includes eight fixed greedy-generation diagnostic prompts covering definitions, explanations, lists, science, basic maths, coding, grammar, and instructions. The report records continuation length, token diversity, and whether generation stopped at EOS or reached its token limit.
- Writes a small model checkpoint and report as a 14-day GitHub Actions artifact.
- Does not write model weights, training status, or any training examples to Supabase; the checkpoint and report are uploaded as a GitHub Actions artifact.

To run it, open **Actions → CELM tiny language-model pilot → Run workflow** and keep the default inputs for the first experiment. This is a pipeline smoke test, not a claim that CELM is already a capable assistant. Review the validation loss and training report before deciding whether to scale up.

The tokenizer integrity evaluation and this language-model experiment measure different things: successful token encode/decode does not demonstrate language understanding.
