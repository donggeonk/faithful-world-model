"""Headless smoke test of DIAMOND's pretrained Breakout world model (mirrors src/play.py)."""
import sys
import time
from pathlib import Path

DIAMOND = Path(sys.argv[1]).resolve()
DEVICE = sys.argv[2] if len(sys.argv) > 2 else "cpu"
OUT = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else Path.cwd()
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(DIAMOND / "src"))

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import DataLoader

from agent import Agent
from coroutines.collector import make_collector, NumToCollect
from data import BatchSampler, collate_segments_to_batch, Dataset
from envs import make_atari_env, WorldModelEnv

OmegaConf.register_new_resolver("eval", eval)


def download(filename):
    return Path(hf_hub_download(repo_id="eloialonso/diamond", filename=filename))


@torch.no_grad()
def main():
    game, n_collect, n_steps = "Breakout", 200, 60
    with initialize_config_dir(version_base="1.3", config_dir=str(DIAMOND / "config")):
        cfg = compose(config_name="trainer")
    path_ckpt = download(f"atari_100k/models/{game}.pt")
    cfg.agent = OmegaConf.load(download("atari_100k/config/agent/default.yaml"))
    cfg.env = OmegaConf.load(download("atari_100k/config/env/atari.yaml"))
    cfg.env.train.id = cfg.env.test.id = f"{game}NoFrameskip-v4"
    cfg.world_model_env.horizon = 10_000

    device = torch.device(DEVICE)
    test_env = make_atari_env(num_envs=1, device=device, **cfg.env.test)
    agent = Agent(instantiate(cfg.agent, num_actions=test_env.num_actions)).to(device).eval()
    agent.load(path_ckpt)
    n_params = sum(p.numel() for p in agent.denoiser.parameters())
    print(f"device={device} denoiser params={n_params/1e6:.1f}M actions={test_env.num_actions}")

    dataset = Dataset(OUT / f"dataset_{DEVICE}")
    dataset.load_from_default_path()
    if len(dataset) == 0:
        collector = make_collector(test_env, agent.actor_critic, dataset, epsilon=0)
        collector.send(NumToCollect(steps=n_collect))

    bs = BatchSampler(dataset, 0, 1, 1, cfg.agent.denoiser.inner_model.num_steps_conditioning, None, False)
    dl = DataLoader(dataset, batch_sampler=bs, collate_fn=collate_segments_to_batch)
    wm_env = WorldModelEnv(agent.denoiser, agent.rew_end_model, dl, instantiate(cfg.world_model_env, num_batches_to_preload=1))

    obs, _ = wm_env.reset()
    print("obs", tuple(obs.shape), "range", round(obs.min().item(), 2), round(obs.max().item(), 2))
    frames = [obs]
    wm_env.step(torch.randint(0, test_env.num_actions, (1,), device=device))  # warm-up
    t0 = time.time()
    for _ in range(n_steps):
        act = torch.randint(0, test_env.num_actions, (1,), device=device)
        obs, rew, end, trunc, _ = wm_env.step(act)
        frames.append(obs.clone())
    dt = time.time() - t0
    print(f"{n_steps} imagined frames in {dt:.1f}s -> {n_steps/dt:.1f} fps")

    strip = torch.cat([f[0] for f in frames[::6]], dim=2)  # every 6th frame, side by side
    img = ((strip.clamp(-1, 1) + 1) / 2 * 255).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(img).resize((img.shape[1] * 3, img.shape[0] * 3), Image.NEAREST).save(OUT / f"imagined_{DEVICE}.png")
    print("saved", OUT / f"imagined_{DEVICE}.png")


if __name__ == "__main__":
    main()
