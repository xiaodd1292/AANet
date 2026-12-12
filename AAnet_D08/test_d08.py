"""Small regression checks for the published recipe; no experiment data required."""
from pathlib import Path
import unittest

import numpy as np
import torch

from metrics import evaluate
from model import PRETRAINED_SHA256, build_inference, build_training, descriptors, inference_state, loss_factors
from run_state import file_hash


class D08Test(unittest.TestCase):
    def test_alternation_crosses_epoch_boundary_and_stops_at_epoch_60(self):
        # warship has an odd number of batches, so the first slot changes each epoch.
        self.assertEqual(loss_factors(1, 186, 187), (2., 0.))
        self.assertEqual(loss_factors(2, 0, 187), (0., 2.))
        self.assertEqual(loss_factors(59, 186, 187), (2., 0.))
        for epoch in (60, 100):
            for step in (0, 1, 186):
                self.assertEqual(loss_factors(epoch, step, 187), (1., 1.))

    def test_same_camera_negative_remains_in_ranking(self):
        # In ascending order: excluded same ID/camera, valid negative, valid positive.
        scores = evaluate(np.array([[0., .1, .2]]), [5], [5, 2, 5], [0], [0, 0, 1])
        self.assertEqual(scores["valid_queries"], 1)
        self.assertEqual((scores["mAP"], scores["Rank-1"], scores["mINP"]), (50., 0., 50.))

    def test_bundled_initialization_and_image_only_reload(self):
        weight = Path(__file__).resolve().parent / "weights/regnet_y_1_6gf-b11a554e.pth"
        self.assertEqual(file_hash(weight), PRETRAINED_SHA256)
        generator = torch.Generator().manual_seed(2026)
        values = torch.nn.functional.normalize(torch.randn(6, 384, generator=generator), dim=1)
        teacher = dict(content=values, content_valid=torch.ones(6, dtype=torch.bool),
                       train_labels=torch.tensor([0, 0, 0, 1, 1, 1]))
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(2026)
            model, _, _ = build_training(2, weight, teacher, 3, "cpu")
            images = torch.randn(1, 3, 384, 128, generator=generator)
            expected = descriptors(model.eval(), images)
            state = inference_state(model)
            self.assertTrue(any(key.startswith("sam.") for key in state))
            self.assertFalse(any(key.startswith(("sap.", "tar.")) for key in state))
            actual = descriptors(build_inference(2, state, "cpu"), images)
            self.assertEqual(actual.shape, (1, 1280))
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)


if __name__ == "__main__":
    unittest.main()
