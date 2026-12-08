"""Shared helpers: load the pretrained DINO-WM Push-T model, dataset and environments."""
import os
import sys
import random
import functools

import numpy as np
import torch

DINO_WM = os.environ.get("DINO_WM", "/content/dino_wm")
CKPT_BASE = os.environ.get("CKPT_BASE", "/content/ckpt")
os.environ.setdefault("DATASET_DIR", "/content/data")
if DINO_WM not in sys.path:
    sys.path.insert(0, DINO_WM)

# The checkpoint pickles whole nn.Modules; torch>=2.6 defaults to weights_only=True.
torch.load = functools.partial(torch.load, weights_only=False)

import gym  # noqa: E402
import hydra  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import env as _register_envs  # noqa: E402,F401  (registers "pusht" with gym)
from env.venv import SubprocVectorEnv  # noqa: E402
from preprocessor import Preprocessor  # noqa: E402
import plan as dwm_plan  # noqa: E402

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _fast_attention_forward(self, x):
    """Same math as models.vit.Attention.forward, but with fused SDPA (no T x T matrix in memory)."""
    import torch.nn.functional as F
    from einops import rearrange

    T = x.shape[1]
    x = self.norm(x)
    q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), self.to_qkv(x).chunk(3, dim=-1))
    mask = self.bias[0, 0, :T, :T].bool()
    p = self.dropout.p if self.training else 0.0
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p, scale=self.scale)
    return self.to_out(rearrange(out, "b h n d -> b n (h d)"))


def enable_fast_attention(enable=True):
    import models.vit as vit

    if not hasattr(vit.Attention, "_orig_forward"):
        vit.Attention._orig_forward = vit.Attention.forward
    vit.Attention.forward = _fast_attention_forward if enable else vit.Attention._orig_forward


if os.environ.get("DWM_FAST_ATTN", "1") == "1":
    enable_fast_attention(True)


def _dedup_encode_obs(self, obs):
    """CEM tiles one observation over all samples; encode it once and broadcast (exact)."""
    v = obs["visual"]
    if v.shape[0] > 1 and bool((v == v[:1]).all()) and bool((obs["proprio"] == obs["proprio"][:1]).all()):
        z = self._orig_encode_obs({k: t[:1] for k, t in obs.items()})
        return {k: t.expand(v.shape[0], *t.shape[1:]).contiguous() for k, t in z.items()}
    return self._orig_encode_obs(obs)


def enable_dedup_encode(enable=True):
    from models.visual_world_model import VWorldModel

    if not hasattr(VWorldModel, "_orig_encode_obs"):
        VWorldModel._orig_encode_obs = VWorldModel.encode_obs
    VWorldModel.encode_obs = _dedup_encode_obs if enable else VWorldModel._orig_encode_obs


enable_dedup_encode(True)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_world_model(model_name="pusht"):
    model_path = os.path.join(CKPT_BASE, "outputs", model_name)
    model_cfg = OmegaConf.load(os.path.join(model_path, "hydra.yaml"))
    from pathlib import Path

    ckpt = Path(model_path) / "checkpoints" / "model_latest.pth"
    wm = dwm_plan.load_model(ckpt, model_cfg, model_cfg.num_action_repeat, device=DEVICE)
    wm.eval()
    return wm, model_cfg


def load_datasets(model_cfg):
    datasets, traj_dsets = hydra.utils.call(
        model_cfg.env.dataset,
        num_hist=model_cfg.num_hist,
        num_pred=model_cfg.num_pred,
        frameskip=model_cfg.frameskip,
    )
    return datasets, traj_dsets  # traj_dsets["train"/"valid"]: full trajectories


def make_preprocessor(dset):
    return Preprocessor(
        action_mean=dset.action_mean,
        action_std=dset.action_std,
        state_mean=dset.state_mean,
        state_std=dset.state_std,
        proprio_mean=dset.proprio_mean,
        proprio_std=dset.proprio_std,
        transform=dset.transform,
    )


def make_envs(model_cfg, n):
    return SubprocVectorEnv(
        [lambda: gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs) for _ in range(n)]
    )
