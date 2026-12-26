import json
import tempfile
import unittest
from pathlib import Path

import torch

from experiments.train_celm_neural_network import (\n    CHECKPOINT_CHUNK_BYTES, persist_remote_checkpoint, restore_remote_checkpoint,\n    save_recovery_checkpoint,\n)


class RecoveryCheckpointTests(unittest.TestCase):
    def test_atomic_checkpoint_round_trip_preserves_training_state(self):
        torch.manual_seed(17)
        model = torch.nn.Linear(4, 3)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        x = torch.randn(2, 4)
        loss = model(x).square().mean()
        loss.backward()
        optimizer.step()

        expected = {key: value.detach().clone() for key, value in model.state_dict().items()}
        config = {"architecture": "test", "tokenizer_sha256": "test-hash"}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            save_recovery_checkpoint(
                path, model, optimizer,
                epoch=1, step=200, global_step=200,
                loss_sum=12.5, steps=200, target_tokens=25000,
                history=[], config=config,
            )

            self.assertTrue(path.is_file())
            self.assertFalse(path.with_suffix(".pt.tmp").exists())
            progress = json.loads((Path(directory) / "training-progress.json").read_text())
            self.assertEqual(progress["global_step"], 200)
            self.assertEqual(progress["step_in_epoch"], 200)

            saved = torch.load(path, map_location="cpu", weights_only=False)
            restored = torch.nn.Linear(4, 3)
            restored.load_state_dict(saved["state_dict"])
            for key, value in restored.state_dict().items():
                self.assertTrue(torch.equal(value, expected[key]), key)

            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=2e-4)
            restored_optimizer.load_state_dict(saved["optimizer_state_dict"])
            self.assertEqual(saved["config"], config)
            self.assertEqual(saved["epoch"], 1)
            self.assertEqual(saved["step"], 200)
            self.assertEqual(saved["global_step"], 200)
            self.assertEqual(saved["steps"], 200)
            self.assertEqual(saved["target_tokens"], 25000)
            self.assertIn("state", saved["optimizer_state_dict"])


    def test_chunked_remote_checkpoint_round_trip_and_integrity(self):
        class FakeBucket:
            def __init__(self):
                self.objects = {}
            def upload(self, path, data, file_options=None):
                self.objects[path] = bytes(data)
            def download(self, path):
                if path not in self.objects:
                    raise RuntimeError("Object not found")
                return self.objects[path]

        class FakeStorage:
            def __init__(self):
                self.bucket = FakeBucket()
            def from_(self, _name):
                return self.bucket

        class FakeClient:
            def __init__(self):
                self.storage = FakeStorage()

        client = FakeClient()
        payload = bytes((index % 251 for index in range(CHECKPOINT_CHUNK_BYTES + 12345)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            path.write_bytes(payload)
            persist_remote_checkpoint(client, path)
            path.unlink()
            restore_remote_checkpoint(client, path)
            self.assertEqual(path.read_bytes(), payload)
            manifest = json.loads(client.storage.bucket.objects[
                "first-combined-corpus/latest.pt.manifest.json"
            ])
            self.assertEqual(len(manifest["parts"]), 2)
            self.assertEqual(manifest["total_size"], len(payload))

    def test_chunked_restore_rejects_corrupt_chunk(self):
        class FakeBucket:
            def __init__(self):
                self.objects = {}
            def upload(self, path, data, file_options=None):
                self.objects[path] = bytes(data)
            def download(self, path):
                if path not in self.objects:
                    raise RuntimeError("Object not found")
                return self.objects[path]
        class FakeStorage:
            def __init__(self):
                self.bucket = FakeBucket()
            def from_(self, _name):
                return self.bucket
        class FakeClient:
            def __init__(self):
                self.storage = FakeStorage()

        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            path.write_bytes(b"small checkpoint payload")
            persist_remote_checkpoint(client, path)
            client.storage.bucket.objects["first-combined-corpus/latest.pt.part-00000"] = b"corrupt"
            path.unlink()
            with self.assertRaisesRegex(RuntimeError, "Could not restore verified CELM checkpoint"):
                restore_remote_checkpoint(client, path)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
