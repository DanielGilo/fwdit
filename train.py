"""Fine-tune a pre-trained diffusion transformer into fwDiT with the paper's recipe (configs/<model>.json).

  torchrun --nproc_per_node=4 train.py --model sit-xl-2-256 --data-path /path/to/imagenet/train --out runs/sit-xl-2-256
Starts from the backbone's original checkpoint (downloaded to --pretrained-dir on first use) and trains psi and phi
with AdamW, the base frozen (fwdit/training.py). No EMA: the paper evaluates the raw fine-tuned weights. Writes
  <out>/log.txt                  the training loss every --log-every steps
  <out>/checkpoints/<step>.pt    the training state every --ckpt-every steps; --resume <file> continues it exactly (the
                                 same batches, noise and weights as without the interruption; same number of GPUs)
  <out>/model/                   the final model (config.json + model.safetensors) for sample.py and generate.py;
                                 export.py converts any checkpoint
Data: --data-path (an ImageFolder, VAE-encoded on the fly) or --latents (from prepare_latents.py); REPA also reads the
images (for its alignment target). --micro-batch-size accumulates gradients (the same step up to float rounding).
"""
import argparse, contextlib, os, time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from fwdit import training
from fwdit.data import ImageNet, Sampler, sample_posterior, to_vae_input


def main(a):
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    state = torch.load(a.resume, map_location="cpu", weights_only=False) if a.resume else None
    cfg = state["config"] if state else training.load_config(a.model)
    for k in ("steps", "global_batch_size", "lr"):
        if getattr(a, k) is not None:
            assert state is None or k == "steps" or getattr(a, k) == cfg[k], f"--{k.replace('_', '-')}: not when resuming"
            cfg[k] = getattr(a, k)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cfg["tf32"]
    local = cfg["global_batch_size"] // world
    micro = a.micro_batch_size or local
    accum = local // micro
    assert local * world == cfg["global_batch_size"] and micro * accum == local, "batch sizes do not divide"
    if state:
        assert (state["world_size"], state["micro_batch_size"]) == (world, micro), \
            f"exact resume needs the same layout: {state['world_size']} GPUs, --micro-batch-size {state['micro_batch_size']}"

    if rank == 0:
        training.pretrained_path(cfg, a.pretrained_dir)
    dist.barrier()
    torch.manual_seed(cfg["seed"])   # the initialisation (LoRA A), the same on every rank
    net = training.build(cfg, training.pretrained_path(cfg, a.pretrained_dir, download=False)).to(device)
    params = net.trainable()
    opt = torch.optim.AdamW(params.values(), lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=cfg["weight_decay"])
    step = 0
    if state:
        net.load_trainable(state["trainable"])
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
    ddp = DDP(net, device_ids=[device.index])
    loss_fn = training.Loss(cfg)
    repa = cfg["loss"] == "repa"
    encoder = training.DINOv2(device) if repa else None

    data = ImageNet(cfg["image_size"], root=a.data_path if (repa or not a.latents) else None, latents=a.latents)
    vae = None
    if a.latents:
        assert data.meta["vae"] == cfg["vae"] and data.meta["hflip"] >= cfg["hflip"], f"{a.latents}: other VAE / no flips"
    else:
        from diffusers.models import AutoencoderKL
        vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{cfg['vae']}").to(device).eval()
    sampler = Sampler(data, cfg["hflip"], cfg["seed"], world, rank)
    loader = DataLoader(data, batch_size=local, sampler=sampler, num_workers=a.num_workers, pin_memory=True,
                        drop_last=True, persistent_workers=a.num_workers > 0,
                        generator=torch.Generator())   # (its worker seeds would otherwise draw from the training stream)
    steps_per_epoch = len(sampler) // local

    # the training randomness (posterior samples, noise, timesteps, label dropout): one stream per rank
    torch.manual_seed(cfg["seed"] * world + rank)
    if state:
        torch.set_rng_state(state["rng"][rank]["cpu"])
        torch.cuda.set_rng_state(state["rng"][rank]["cuda"], device)
    os.makedirs(os.path.join(a.out, "checkpoints"), exist_ok=True)
    log = open(os.path.join(a.out, "log.txt"), "a") if rank == 0 else None

    def say(msg):
        if rank == 0:
            print(msg, flush=True)
            log.write(msg + "\n"); log.flush()

    def save(path):
        rng = [None] * world
        dist.all_gather_object(rng, {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device)})
        if rank == 0:
            torch.save({"step": step, "config": cfg, "world_size": world, "micro_batch_size": micro, "rng": rng,
                        "trainable": {n: p.detach().cpu() for n, p in params.items()}, "optimizer": opt.state_dict()},
                       path + ".tmp")
            os.replace(path + ".tmp", path)
            say(f"saved {path}")
        dist.barrier()

    say(f"{cfg['backbone']} {cfg['image_size']}px, K={cfg['K']}, rank {cfg['rank']}: "
        f"{sum(p.numel() for p in params.values()) / 1e6:.1f}M trainable | batch {cfg['global_batch_size']} = "
        f"{micro} x {accum} x {world} GPUs | lr {cfg['lr']} | {steps_per_epoch} steps/epoch | step {step} -> {cfg['steps']}")
    running, n_run, t0 = torch.zeros((), device=device), 0, time.time()
    while step < cfg["steps"]:
        epoch, pos = divmod(step, steps_per_epoch)
        sampler.set_epoch(epoch)
        sampler.start = pos * local
        batches = iter(loader)
        for _ in range(pos, steps_per_epoch):
            batch = next(batches)
            y = batch["label"].to(device, non_blocking=True)
            xs, zs = [], []
            with torch.no_grad():
                for i in range(accum):
                    part = slice(i * micro, (i + 1) * micro)
                    if a.latents:
                        posterior = batch["posterior"][part].to(device, non_blocking=True)
                    else:
                        posterior = vae.encode(to_vae_input(batch["image"][part].to(device))).latent_dist.parameters
                    xs.append(sample_posterior(posterior))
                    if repa:
                        zs.append(encoder(batch["image"][part].to(device)))
            opt.zero_grad(set_to_none=True)
            for i in range(accum):
                with ddp.no_sync() if i < accum - 1 else contextlib.nullcontext():
                    loss = loss_fn(ddp, xs[i], y[i * micro:(i + 1) * micro], zs[i] if repa else None)
                    (loss / accum).backward()
                running += loss.detach() / accum
            n_run += 1
            if cfg["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(params.values(), cfg["grad_clip"])
            opt.step()
            step += 1
            if step % a.log_every == 0:
                dist.all_reduce(running)
                say(f"step {step:7d}  loss {running.item() / world / n_run:.6f}  "
                    f"{n_run / (time.time() - t0):.3f} steps/s  |W| {net.model.psi.proj.weight.norm():.4f}  "
                    f"{torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB")
                running.zero_(); n_run, t0 = 0, time.time()
            if step % a.ckpt_every == 0 or step == cfg["steps"]:
                save(os.path.join(a.out, "checkpoints", f"{step:07d}.pt"))
            if step == cfg["steps"]:
                break
    if rank == 0:
        net.model.cpu().save_pretrained(os.path.join(a.out, "model"))
        say(f"saved {os.path.join(a.out, 'model')}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="sit-xl-2-256", help="a config in configs/ (or a path to one)")
    p.add_argument("--data-path", help="ImageNet training images (an ImageFolder)")
    p.add_argument("--latents", help="VAE posteriors from prepare_latents.py (instead of encoding --data-path)")
    p.add_argument("--out", required=True)
    p.add_argument("--resume", help="a checkpoint of this run (<out>/checkpoints/<step>.pt)")
    p.add_argument("--steps", type=int, help="override the config's")
    p.add_argument("--global-batch-size", type=int, help="override the config's")
    p.add_argument("--lr", type=float, help="override the config's")
    p.add_argument("--micro-batch-size", type=int, help="per GPU and forward pass (default: the whole per-GPU batch)")
    p.add_argument("--pretrained-dir", default="pretrained", help="where the original backbone checkpoints are kept")
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--num-workers", type=int, default=8, help="data loading processes per GPU")
    main(p.parse_args())
