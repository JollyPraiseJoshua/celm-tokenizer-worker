# CELM Tokenizer Worker

A GitHub Actions worker for training CELM's first English byte-level BPE tokenizer from the approved Supabase corpus view.

## Safety and scope

- Reads only `celm.tokenizer_training_corpus_v1`.
- Fetches corpus text at runtime; no dataset text or credentials are committed.
- Verifies the expected record count, character count, normalized SHA-256 hashes, duplicate hashes, and initial token IDs.
- Exports tokenizer artifacts and an audit report as a GitHub Actions artifact.
- Does not write tokens, merges, or status changes back to Supabase.
- Committing these files does not start training. Training starts only when you manually run the workflow.

## Prepared CELM baseline

- Tokenizer version: `celm-byte-bpe-0.1-dev`
- Algorithm: byte-level BPE
- Source: `celm.tokenizer_training_corpus_v1`
- Expected corpus: 22,682 records and 6,367,475 characters
- Initial vocabulary: 256 byte tokens + 5 reserved special tokens = 261
- Existing database state: draft, 0 merges, 0 trained records

The worker stops if the source differs from this baseline. Update expected values deliberately if the approved corpus changes.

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

Review the artifacts before any database persistence or downstream model training.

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
