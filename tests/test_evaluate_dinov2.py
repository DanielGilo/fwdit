"""The DINOv2 metrics on synthetic features (no download):  pytest tests/test_evaluate_dinov2.py"""
import numpy as np
import torch

from evaluate_dinov2 import frechet_distance, load_images, precision_recall


def test_load_images_streams_arr_0(tmp_path):
    x = np.random.default_rng(0).integers(0, 256, (7, 8, 8, 3), dtype=np.uint8)
    np.savez(tmp_path / "x.npz", arr_0=x)
    batches = list(load_images(tmp_path / "x.npz", batch_size=3))
    assert [len(b) for b in batches] == [3, 3, 1]
    assert np.array_equal(np.concatenate(batches), x)


def test_frechet_distance():
    feats = torch.randn(2000, 16, dtype=torch.float64)
    x = feats.numpy()
    own = {"mu": x.mean(0), "sigma": np.cov(x, rowvar=False)}
    assert abs(frechet_distance(feats, own)) < 1e-6
    shifted = {"mu": own["mu"] + 1, "sigma": own["sigma"]}
    assert abs(frechet_distance(feats, shifted) - 16) < 1e-6   # ||mu - mu_r||^2 = 16 x 1^2


def test_precision_recall():
    torch.manual_seed(0)
    ref = torch.randn(500, 8)
    assert precision_recall(ref, ref.clone()) == (1.0, 1.0)
    far = ref + 100
    assert precision_recall(ref, far) == (0.0, 0.0)
    precision, recall = precision_recall(ref, torch.randn(800, 8) * 0.1)   # a collapsed sample set
    assert precision > 0.9 and recall < 0.2
