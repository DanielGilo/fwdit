"""DINOv2 metrics of generated ImageNet samples: FD_DINOv2, precision and recall in DINOv2 feature space.

They complement the Inception metrics of the ADM evaluator (evaluate.md), following Stein et al. (NeurIPS 2023):
  features    the 1024-d class token of DINOv2 ViT-L/14, with the preprocessing of EDM2 (bicubic antialiased resize
              to 224 x 224, ImageNet mean / std);
  FD_DINOv2   the Frechet distance to the statistics of the full ImageNet training set, center-cropped to the sample
              resolution like the ADM reference batches (downloaded from the Hugging Face dataset danielgilo/fwdit-eval);
  precision / recall  the ADM evaluator's k = 3 manifold estimator, against the images of the ADM reference batch,
              i.e. the same reference images as the Inception precision and recall.

  python evaluate_dinov2.py --samples samples.npz --ref VIRTUAL_imagenet256_labeled.npz [--out metrics.json]
"""
import argparse
import json
import os
import zipfile

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from scipy import linalg

DINOV2 = "facebookresearch/dinov2:e1277af2ba9496fbadf7aec6eba56e8d882d1e35"   # 2024-02, the code EDM2 used
STATS = "danielgilo/fwdit-eval"


def load_images(path, batch_size=250):
    """Yields arr_0 of an ADM-style .npz in uint8 N x H x W x 3 batches, without loading the whole array."""
    with zipfile.ZipFile(path) as z, z.open("arr_0.npy") as f:
        version = np.lib.format.read_magic(f)
        shape, _, _ = (np.lib.format.read_array_header_1_0 if version == (1, 0) else
                       np.lib.format.read_array_header_2_0)(f)
        for i in range(0, shape[0], batch_size):
            n = min(batch_size, shape[0] - i)
            yield np.frombuffer(f.read(n * int(np.prod(shape[1:]))), np.uint8).reshape(n, *shape[1:])


def image_size(path):
    return next(load_images(path, 1)).shape[1]


@torch.no_grad()
def dinov2_features(path, device):
    """N x 1024 class tokens of the images in an ADM-style .npz."""
    model = torch.hub.load(DINOV2, "dinov2_vitl14", trust_repo=True, skip_validation=True, verbose=False)
    model.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    feats = []
    for x in load_images(path):
        x = torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float()
        x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bicubic", antialias=True)
        feats.append(model((x / 255 - mean) / std).float().cpu())
    return torch.cat(feats)


def frechet_distance(feats, ref):
    """||mu - mu_r||^2 + tr(S + S_r - 2 (S S_r)^(1/2)), with the statistics accumulated in float64."""
    x = feats.double().numpy()
    mu = x.mean(0)
    sigma = (x.T @ x - len(x) * np.outer(mu, mu)) / (len(x) - 1)
    root, _ = linalg.sqrtm(sigma @ ref["sigma"], disp=False)
    return float(np.real(np.square(mu - ref["mu"]).sum() + np.trace(sigma + ref["sigma"] - 2 * root)))


def blocks(n, size=10000):
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


def squared_distances(u, v):
    return ((u * u).sum(1, keepdim=True) - 2 * u @ v.T + (v * v).sum(1)).clamp_min(0)


def radii(x, k):
    """Squared distance from each point to its k-th nearest other point."""
    return torch.cat([torch.cat([squared_distances(x[r], x[c]) for c in blocks(len(x))], 1).kthvalue(k + 1, 1).values
                      for r in blocks(len(x))])


@torch.no_grad()
def precision_recall(ref, samples, k=3):
    """Precision: the fraction of samples inside the k-NN ball of some reference image; recall: vice versa."""
    ref_radii, sample_radii = radii(ref, k), radii(samples, k)
    ref_in = torch.zeros(len(ref), dtype=torch.bool, device=ref.device)
    sample_in = torch.zeros(len(samples), dtype=torch.bool, device=ref.device)
    for r in blocks(len(ref)):
        for c in blocks(len(samples)):
            d = squared_distances(ref[r], samples[c])
            ref_in[r] |= (d <= sample_radii[c]).any(1)
            sample_in[c] |= (d <= ref_radii[r, None]).any(0)
    return sample_in.float().mean().item(), ref_in.float().mean().item()


def main(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ref_feats = a.ref + ".dinov2.npy"   # cached features of the reference batch
    if os.path.exists(ref_feats):
        ref = torch.from_numpy(np.load(ref_feats))
    else:
        ref = dinov2_features(a.ref, device)
        try:
            np.save(ref_feats, ref.numpy())
        except OSError:
            pass
    feats = dinov2_features(a.samples, device)
    stats = np.load(hf_hub_download(STATS, f"dinov2_imagenet{image_size(a.samples)}_train.npz", repo_type="dataset"))
    precision, recall = precision_recall(ref.to(device), feats.to(device))
    metrics = {"fd_dinov2": frechet_distance(feats, stats), "precision": precision, "recall": recall,
               "num_samples": len(feats)}
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}" if isinstance(value, float) else f"{name}: {value}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", required=True, help="generated images: an .npz with arr_0, N x H x W x 3 uint8")
    p.add_argument("--ref", required=True, help="the ADM reference batch at the same resolution")
    p.add_argument("--out", help="optional JSON file for the metrics")
    main(p.parse_args())
