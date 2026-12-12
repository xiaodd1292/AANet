"""CPU regressions for the published cross-camera training recipe."""
from contextlib import nullcontext
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import engine
from model.crosssham import cross_camera_loss


class CrossShamTest(unittest.TestCase):
    def setUp(self):
        # Only rows 0 and 1 can be paired. The others have respectively one
        # camera per identity, an unknown camera, and a repeated image key.
        self.labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        self.cameras = torch.tensor([1, 2, 0, 0, -1, 2, 1, 2])
        self.keys = torch.tensor([0, 1, 2, 3, 4, 5, 6, 6])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2026)
            self.classifiers = nn.ModuleList(nn.Linear(8, 4, bias=False) for _ in range(5))
            self.heads = [torch.randn(8, 8, requires_grad=True) for _ in self.classifiers]

    def loss(self, epoch, cameras=None):
        return cross_camera_loss(self.heads, self.classifiers, self.labels,
                                 self.cameras if cameras is None else cameras,
                                 self.keys, epoch, 3, 2026)

    def test_same_vessel_displacement_and_gradients_with_partial_coverage(self):
        terms = []
        for head, classifier in zip(self.heads, self.classifiers):
            eligible = head[:2]
            with torch.no_grad():
                delta = eligible.flip([0]) - eligible
                radius = .08 * eligible.norm(dim=1, keepdim=True)
                delta = delta * (radius / delta.norm(dim=1, keepdim=True)).clamp(max=1)
            logits = classifier(eligible + delta)
            terms.append(F.cross_entropy(logits, self.labels[:2], reduction='sum') / len(self.labels))
        rng = torch.get_rng_state()
        reference = .04 * torch.stack(terms).mean()
        actual, count = self.loss(10)
        self.assertEqual(count, 2)
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        variables = self.heads + list(self.classifiers.parameters())
        expected = torch.autograd.grad(reference, variables)
        observed = torch.autograd.grad(actual, variables)
        for a, b in zip(observed, expected):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_schedule_and_warship_fallback(self):
        plateau, _ = self.loss(10)
        for epoch, factor in ((6, .2), (8, .6), (59, 1.)):
            loss, count = self.loss(epoch)
            self.assertEqual(count, 2)
            torch.testing.assert_close(loss, plateau * factor)
        for epoch, cameras in ((5, self.cameras), (60, self.cameras), (100, self.cameras),
                               (20, self.labels)):
            loss, count = self.loss(epoch, cameras)
            self.assertEqual(count, 0)
            self.assertEqual(float(loss), 0.)
            self.assertFalse(loss.requires_grad)

    def test_training_entry_enables_crosssham(self):
        # Stop at model construction after running the regular setup. No GPU,
        # exported training images or generated caption cache are needed here.
        root = Path('__crosssham_test_fixture__')
        rows = [(str(root / f'{i}.jpg'), i // 4, i % 2) for i in range(24)]
        splits = rows, [], [], list(range(6))
        with (patch.object(engine, 'output_lock', return_value=nullcontext()),
              patch.object(engine, 'bind_manifest') as manifest,
              patch.object(engine, 'get_splits', return_value=splits),
              patch.object(engine, 'load_teacher', return_value=({}, {})),
              patch.object(engine, 'manifest', return_value={}),
              patch.object(engine, 'build_training', side_effect=StopIteration) as build):
            with self.assertRaises(StopIteration):
                engine.run('CMshipReID', root, root / 'weights.pth', root / 'run',
                           materials_dir=root, workers=0, device='cpu')
        self.assertTrue(build.call_args.kwargs['crosssham'])
        self.assertEqual(manifest.call_args.args[1]['arm'], 'crosssham')


if __name__ == '__main__':
    unittest.main()
