"""Generate N samples on all GPUs and write them as an ADM-style .npz (arr_0: N x H x W x 3 uint8) for evaluate.md.

  torchrun --nproc_per_node=8 generate.py --model danielgilo/fwdit-sit-xl-2-256 --out fwdit-sit-256.npz
Defaults follow the paper's protocol: 50,000 samples, uniformly random class labels, the model's default preset from
config.json (override with --preset or the knobs, as in sample.py), seed 1. GPU r draws its noise and labels from a
generator seeded with seed * 1000 + r and also seeds the global RNG with it (the solvers' per-step noise). TF32
matmuls on, as in the paper's runs (--no-tf32 for full fp32).
"""
import argparse, datetime, math, os
import numpy as np
import torch
import torch.distributed as dist

from fwdit import FwDiT, sample, settings, load_vae, decode


def main(a):
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=3))   # writing 50k 512-px samples to network storage can take long
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = a.tf32   # the paper's runs: TF32 matmuls
    model = FwDiT.from_pretrained(a.model).to(device)
    vae = load_vae(device)
    knobs = dict(steps=a.steps, s=a.s, fcfg=a.fcfg, fcfg_t_min=a.fcfg_t_min, cfg=a.cfg)
    if rank == 0:
        print(f"{a.model}: {settings(model, a.preset, **knobs)}; {a.num_samples} samples on {world} GPUs", flush=True)
    n = math.ceil(a.num_samples / world)
    seed = a.seed * 1000 + rank
    g = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    r = model.image_size // 8
    images = []
    for i in range(0, n, a.batch_size):
        b = min(a.batch_size, n - i)
        z = torch.randn(b, model.base.in_channels, r, r, device=device, generator=g)
        y = torch.randint(0, model.backbone.null_label, (b,), device=device, generator=g)
        images.append(decode(vae, sample(model, y, z=z, preset=a.preset, merge=not a.no_merge, **knobs)))
        if rank == 0:
            print(f"  {(i + b) * world}/{n * world}", flush=True)
    part = f"{a.out}.rank{rank}.npy"
    np.save(part, np.concatenate(images))
    dist.barrier()
    if rank == 0:
        parts = [f"{a.out}.rank{k}.npy" for k in range(world)]
        arr = np.concatenate([np.load(p) for p in parts])[:a.num_samples]
        np.savez(a.out, arr_0=arr)
        for p in parts:
            os.remove(p)
        print(f"saved {a.out}: {arr.shape}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Hugging Face repo id or local directory")
    p.add_argument("--out", required=True, help="output .npz")
    p.add_argument("--num-samples", type=int, default=50_000)
    p.add_argument("--batch-size", type=int, default=64, help="per GPU")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--preset", default=None)
    p.add_argument("--steps", type=int)
    p.add_argument("--adapter-scale", type=float, dest="s", help="adapter scale s")
    p.add_argument("--fcfg", type=float)
    p.add_argument("--fcfg-t-min", type=float)
    p.add_argument("--cfg", type=float)
    p.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--no-merge", action="store_true", help="keep the adapters unmerged (as the paper's runs; ~1.4x slower)")
    main(p.parse_args())
