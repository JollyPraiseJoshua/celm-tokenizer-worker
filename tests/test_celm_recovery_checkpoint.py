import json
import tempfile
import unittest
from pathlib import Path

import torch

from experiments.train_celm_neural_network import save_recovery_checkpoint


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


if __name__ == "__main__":
    unittest.main()
