"""Model search, deployment and data partitioning contracts."""

from dataclasses import asdict
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the training extra")
class SearchTests(unittest.TestCase):
    def test_selected_shape_and_rate_propagate(self):
        """A search must follow the best score, even if a later trial regresses."""
        from pitch_accent.autoresearch import propose

        for winner in (0, 1, 2):
            rows = []
            for index in range(7):
                candidate = propose(rows)
                if index >= 3:
                    expected = rows[winner]["recipe"]
                    self.assertEqual(candidate.width, expected["width"])
                    self.assertEqual(candidate.blocks, expected["blocks"])
                if index >= 5:
                    self.assertEqual(candidate.lr, rows[3]["recipe"]["lr"])
                score = 0.1 if index == 3 else 0.2 if index == winner else 0.3
                rows.append(dict(recipe=asdict(candidate), score=score, parameters=100))
            self.assertEqual(len({tuple(r["recipe"].items()) for r in rows}), 7)

    def test_models_survive_export_inference_and_adaptation(self):
        """Using the original 96-channel layout on a wider or deeper model loses layers."""
        import torch
        from pitch_accent.adapt_mora import restore
        from pitch_accent.local_model import BANDS, load_mora_model, predict
        from pitch_accent.train_kokoro import TOKENS, export, network

        with TemporaryDirectory() as temp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            prior = np.zeros((len(TOKENS),) * 3, dtype=np.float32)
            for width, blocks in [(128, 5), (96, 7), (112, 6)]:
                net = network(width=width, blocks=blocks, dropout=0.2).eval()
                path = Path(temp) / f"{width}-{blocks}.npz"
                export(net, path, prior)
                _, layers, _ = load_mora_model(path)
                restored, _ = restore(path)
                with torch.no_grad():
                    x = torch.randn(1, BANDS, 81)
                    expected = net(x)[0].T.numpy()
                    np.testing.assert_allclose(
                        predict(x[0].T.numpy(), layers), expected, atol=2e-5
                    )
                    np.testing.assert_allclose(
                        restored(x)[0].T.numpy(), expected, atol=2e-5
                    )

    def test_resume_ignores_test_data_but_rejects_changed_dev(self):
        """Changing held-out data cannot affect the search, changing selection data must invalidate it."""
        from pitch_accent.autoresearch import QUOTAS, fingerprint

        with TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base.npz"
            base.write_bytes(b"checkpoint")
            for corpus in QUOTAS:
                (root / corpus).mkdir()
                for split in ("train", "dev"):
                    (root / corpus / f"{split}.jsonl").write_text('{"id": "a"}\n')
            before = fingerprint(root, base)
            (root / "jsut/test.jsonl").write_text('{"id": "b"}\n')
            self.assertEqual(before, fingerprint(root, base))
            (root / "fleurs/dev.jsonl").write_text('{"id": "c"}\n')
            self.assertNotEqual(before, fingerprint(root, base))
