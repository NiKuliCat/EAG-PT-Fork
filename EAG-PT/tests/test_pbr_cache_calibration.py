import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _scripts.fit_pbr_cache import select_train_frames
from libraries.pbr_cache_calibration import METHOD, calibrated_radiance, fit_gain, load_cache_gain


class CacheCalibrationTests(unittest.TestCase):
    def test_weighted_l1_keeps_emission_fixed(self):
        light = np.array([[2, 4, 8], [4, 3, 2], [0, 0, 0]], dtype=np.float64)
        incident_gain = np.array([0.7, 1.1, 0.9])
        emission = np.array([[0.2, 0.3, 0.9], [0.8, 0.5, 1.5], [8.0, 9.0, 10.0]])
        total = emission + light
        target = emission + light * incident_gain
        np.testing.assert_allclose(fit_gain(total - emission, target - emission), incident_gain)
        payload = json.dumps({"method": METHOD, "gain": incident_gain.tolist()})
        with patch.object(Path, "read_text", return_value=payload):
            np.testing.assert_allclose(load_cache_gain("gain.json"), incident_gain)

    def test_tensor_gain_changes_only_reflection(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        pixels = torch.tensor([[5., 6., 3.], [8., 9., 4.]], requires_grad=True)
        emission = torch.tensor([[1., 4., 2.], [8., 9., 4.]])
        gain = (0.5, 0.25, 2.0)
        with patch("libraries.pbr_cache_calibration.primary_emission", return_value=emission):
            corrected = calibrated_radiance(None, None, None, pixels, gain)
        torch.testing.assert_close(corrected, torch.tensor([[3., 4.5, 4.], [8., 9., 4.]]))
        corrected.sum().backward()
        torch.testing.assert_close(pixels.grad, torch.tensor(gain).expand_as(pixels))

    def test_split_uses_manifest_position(self):
        manifest = {"frames": [{"file_name": str(25 - i)} for i in range(25)]}
        names = select_train_frames(manifest, 12, 0)
        self.assertEqual(names, select_train_frames(manifest, 12, 0))
        self.assertEqual(len(set(names)), 12)
        self.assertFalse(set(names) & {"25", "17", "9", "1"})


if __name__ == "__main__":
    unittest.main()
