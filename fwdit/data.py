"""ImageNet for fine-tuning, prepared as each backbone was trained: ADM's center crop, a random horizontal flip (DiT, SiT;
not REPA), and SD-VAE posterior samples x 0.18215. The VAE runs on the GPU in the training loop, or reads posteriors
written once by prepare_latents.py.

Exact resume: the data order is DistributedSampler's (one permutation per seed and epoch) and the flip of an image is a
fixed function of (seed, epoch, index), so a run resumed at any step sees the same batches as an uninterrupted one.
"""
import json
import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import ImageFolder

LATENT_SCALE = 0.18215


def center_crop_arr(pil_image, image_size):
    """ADM's center crop (openai/guided-diffusion, image_datasets.py), as used by DiT, SiT and REPA."""
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    crop_y, crop_x = (arr.shape[0] - image_size) // 2, (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


class ImageNet(Dataset):
    """An ImageFolder (e.g. ImageNet's train/) and/or the posteriors of prepare_latents.py.
    Item (index, flip) -> {"label"; "image": uint8 (3, H, W), with images; "posterior": the VAE's (2 x 4, h, w) mean and
    log-variance, with latents}."""

    def __init__(self, image_size, root=None, latents=None):
        assert root or latents, "--data-path and/or --latents"
        self.image_size, self.folder, self.posteriors = image_size, None, None
        if root:
            self.folder = ImageFolder(root)
            self.labels = np.array(self.folder.targets)
        if latents:
            meta = json.load(open(os.path.join(latents, "meta.json")))
            assert meta["image_size"] == image_size, f"{latents}: {meta['image_size']} px, not {image_size}"
            self.meta = meta
            self.posteriors = np.load(os.path.join(latents, "posteriors.npy"), mmap_mode="r")
            labels = np.load(os.path.join(latents, "labels.npy"))
            assert self.folder is None or np.array_equal(labels, self.labels), "--latents was not made from --data-path"
            self.labels = labels

    def __len__(self):
        return len(self.labels)

    def image(self, index, flip=False):
        img = center_crop_arr(self.folder.loader(self.folder.samples[index][0]), self.image_size)
        if flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        return torch.from_numpy(np.array(img)).permute(2, 0, 1)

    def __getitem__(self, item):
        index, flip = item
        out = {"label": int(self.labels[index])}
        if self.folder is not None:
            out["image"] = self.image(index, flip)
        if self.posteriors is not None:
            out["posterior"] = torch.from_numpy(np.array(self.posteriors[index, int(flip)]))
        return out


class Sampler(DistributedSampler):
    """DistributedSampler (same order) yielding (index, flip). flip: a fair coin per image, drawn once per epoch from
    (seed, epoch) (always False without hflip). `start` skips the first samples of the epoch (resume)."""

    def __init__(self, dataset, hflip, seed, num_replicas, rank):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=True, seed=seed)
        self.hflip, self.start = hflip, 0

    def __iter__(self):
        indices = list(super().__iter__())[self.start:]
        flips = np.random.default_rng([self.seed, self.epoch]).integers(0, 2, len(self.dataset)) if self.hflip else None
        return iter([(i, bool(flips[i]) if self.hflip else False) for i in indices])


def to_vae_input(image):
    """uint8 images -> [-1, 1] (= torchvision's ToTensor + Normalize(0.5, 0.5), bit for bit)."""
    return image.float().div(255) * 2 - 1


def sample_posterior(posterior):
    """A sample of the VAE's posterior from its (mean, log-variance), x 0.18215 (as diffusers' DiagonalGaussianDistribution
    .sample(); the noise from the global generator)."""
    mean, logvar = posterior.chunk(2, dim=1)
    std = torch.exp(0.5 * torch.clamp(logvar, -30.0, 20.0))
    return (mean + std * torch.randn(mean.shape, device=mean.device, dtype=mean.dtype)) * LATENT_SCALE
