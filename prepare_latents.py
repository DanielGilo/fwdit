"""Encode the training images once with the config's VAE, for train.py --latents (saves the VAE in every step; the
posteriors are stored, so each step still draws a fresh sample, as with on-the-fly encoding).

  torchrun --nproc_per_node=8 prepare_latents.py --model sit-xl-2-256 --data-path /path/to/imagenet/train --out latents/sit-256
Writes <out>/posteriors.npy (N x F x 8 x h x w float32: the posterior's mean and log-variance; F = 2 with horizontal
flips [original, flipped], else 1; 256 px: 42 GB per F), labels.npy and meta.json. Configs that share the image size,
VAE and flips (DiT and SiT at 256 px) can share it.
"""
import argparse, json, os
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from fwdit import training
from fwdit.data import ImageNet, to_vae_input


def main(a):
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    cfg = training.load_config(a.model)
    data = ImageNet(cfg["image_size"], root=a.data_path)
    flips = [False, True] if cfg["hflip"] else [False]
    r = cfg["image_size"] // 8
    path = os.path.join(a.out, "posteriors.npy")
    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
        np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(data), len(flips), 8, r, r))
        np.save(os.path.join(a.out, "labels.npy"), data.labels)
    dist.barrier()
    out = np.load(path, mmap_mode="r+")
    from diffusers.models import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{cfg['vae']}").to(device).eval()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cfg["tf32"]
    indices = list(range(rank, len(data), world))
    loader = DataLoader(Subset(data, [(i, f) for i in indices for f in flips]), batch_size=a.batch_size,
                        num_workers=a.num_workers)
    done = 0
    with torch.no_grad():
        for batch in loader:
            post = vae.encode(to_vae_input(batch["image"].to(device))).latent_dist.parameters.cpu().numpy()
            for j, p in enumerate(post):
                k = done + j
                out[indices[k // len(flips)], k % len(flips)] = p
            done += len(post)
            if rank == 0 and (done // a.batch_size) % 100 == 0:
                print(f"  {done * world}/{len(data) * len(flips)}", flush=True)
    out.flush()
    dist.barrier()
    if rank == 0:
        json.dump({"vae": cfg["vae"], "image_size": cfg["image_size"], "hflip": cfg["hflip"]},
                  open(os.path.join(a.out, "meta.json"), "w"))
        print(f"saved {a.out}")
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="sit-xl-2-256", help="a config in configs/ (image size, VAE, flips)")
    p.add_argument("--data-path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    main(p.parse_args())
