"""Small correctness checks; no training loop or dataset fit is run."""
import tempfile
import unittest
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from herb_transformer import HerbSetTransformer
from transformer_train import predict, save_checkpoint, main, vocabulary_hash
from types import SimpleNamespace


class TransformerChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(11)
        self.sv, self.hv = torch.randn(8, 512), torch.randn(12, 512)
        self.config = dict(dim=16, heads=4, encoder_layers=2, decoder_layers=2, dropout=0.)
        self.model = HerbSetTransformer(self.sv, self.hv, **self.config).eval()

    def test_set_order_padding_and_single_symptom(self):
        # Internal 1 corresponds to competition symptom ID 0, not padding.
        x = torch.tensor([[1, 3, 4, 0], [2, 0, 0, 0]])
        a = self.model(x)
        b = self.model(torch.tensor([[4, 1, 3, 0, 0], [2, 0, 0, 0, 0]]))
        self.assertEqual(tuple(a.shape), (2, 12))
        self.assertTrue(torch.isfinite(a).all())
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(a[1:], self.model(torch.tensor([[2]])), atol=2e-6, rtol=1e-5)
        self.assertGreater(float((a[:1] - self.model(torch.tensor([[3, 4]]))).detach().abs().max()), 1e-5)

    def test_gradients_and_checkpoint(self):
        x = torch.tensor([[1, 2], [4, 0]])
        y = torch.zeros(2, 12)
        y[0, 1] = 1
        loss = torch.nn.functional.binary_cross_entropy_with_logits(self.model(x), y)
        loss.backward()
        for p in [self.model.symptom_id.weight, self.model.encoder.layers[0].self_attn.in_proj_weight,
                  self.model.decoder[0].attention.in_proj_weight, self.model.herb_query.weight]:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().sum()), 0.)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pt'
            save_checkpoint(path, self.model, self.config, np.zeros(12), 'vocab', 2, -.1, 0.)
            ck = torch.load(path, weights_only=True)
            restored = HerbSetTransformer(self.sv, self.hv, **ck['config']).eval()
            restored.load_state_dict(ck['state_dict'])
            args = SimpleNamespace(eval_batch_size=1)
            np.testing.assert_allclose(predict(restored, x, args, torch.device('cpu')),
                                       self.model(x).detach().numpy(), atol=2e-6, rtol=1e-5)

    def test_cli_predict_submission(self):
        # Exercise complete inference/export on a temporary tiny dataset.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, features = root / 'data', root / 'features'
            data.mkdir()
            features.mkdir()
            symptoms, herbs = [f's{i}' for i in range(8)], [f'h{i}' for i in range(12)]
            tables = {
                'symptoms.csv': (['symptom_id', 'symptom_name'], list(enumerate(symptoms))),
                'items.csv': (['item_id', 'herb_name'], list(enumerate(herbs))),
                'user_features.csv': (['user_id', 'symptom_ids'], [[0, '[0,1]'], [1, '[2]'], [2, '[0]']]),
                'train_interactions.csv': (['user_id', 'item_id'], [[0, 1], [1, 2]]),
                'test.csv': (['user_id', 'symptom_ids'], [[2, '[0]']])}
            for name, (header, rows) in tables.items():
                with (data / name).open('w', encoding='utf-8-sig', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(header)
                    writer.writerows(rows)
            np.savez(features / 'symptom_bge.npz', symptom_ids=np.arange(8), symptom_names=symptoms, vectors=self.sv.numpy())
            np.savez(features / 'herb_bge.npz', item_ids=np.arange(12), herb_names=herbs, vectors=self.hv.numpy())
            checkpoint = root / 'model.pt'
            save_checkpoint(checkpoint, self.model, self.config, np.zeros(12), vocabulary_hash(symptoms, herbs), 2, -.1, 0.)
            out = root / 'out'
            argv = ['transformer_train.py', '--mode', 'predict', '--device', 'cpu',
                    '--data-dir', str(data), '--features-dir', str(features),
                    '--checkpoint', str(checkpoint), '--output-dir', str(out)]
            with patch('sys.argv', argv), patch('builtins.print'):
                main()
            with (out / 'submission.csv').open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r['user_id'] for r in rows], ['2'])
            items = json.loads(rows[0]['item_ids'])
            self.assertEqual(len(set(items)), 5)
            self.assertTrue(all(0 <= h < 12 for h in items))


if __name__ == '__main__':
    unittest.main()
