"""Generator registry: checkpoint loading and a uniform sampling interface for DTG, its ablations and the baseline generators."""
import torch
from .. import config
from ..dtg.segments import HP, GUID4, n_champ as _n_champ
from ..dtg.model import JointDenoiserV2
from ..dtg.diffusion import ddim_sample_v2, clip_gen_v2
from ..dtg.terrain import SDF
from .vbd import VBDDenoiser
from .cvae import CVAEFlatV2, barrier_project
from .gvrnn import GVRNNV2
from .ar_token import ARTokenV2

NAMES = ("diff", "vbd_joint", "ar_token", "cvae_flat", "cvae_flat_barrier", "gvrnn", "diff_nochamp", "diff_noagent", "diff_noguid")
DIFFUSION = {"diff", "vbd_joint", "diff_nochamp", "diff_noagent", "diff_noguid"}


def checkpoint_name(name, seed):
    if name == "diff_nochamp":
        return f"v2abl_full_nochamp_s{seed}.pt"
    if name == "diff_noagent":
        return f"v2abl_full_noagent_s{seed}.pt"
    if name == "diff_noguid":
        return f"v2_diff_s{seed}.pt"
    if name == "cvae_flat_barrier":
        return f"v2_cvae_flat_s{seed}.pt"
    return f"v2_{name}_s{seed}.pt"


def build_model(name, n_champ=None, centers=None):
    n_champ = n_champ or _n_champ()
    if name in ("diff", "diff_noguid"):
        return JointDenoiserV2(n_champ)
    if name == "diff_nochamp":
        return JointDenoiserV2(n_champ, use_champ=False)
    if name == "diff_noagent":
        return JointDenoiserV2(n_champ, agent_attention=False)
    if name == "vbd_joint":
        return VBDDenoiser(n_champ)
    if name in ("cvae_flat", "cvae_flat_barrier"):
        return CVAEFlatV2(n_champ)
    if name == "gvrnn":
        return GVRNNV2(n_champ)
    if name == "ar_token":
        return ARTokenV2(n_champ, centers=centers)
    raise ValueError(name)


def load_state(model, name, path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["ema" if name in DIFFUSION else "sd"], strict=True)
    return model


class Sampler:
    def __init__(self, name, model, sdf, disp_scale, device):
        self.name, self.model, self.sdf, self.disp_scale, self.device = name, model, sdf, disp_scale, device
        self.guided = name in DIFFUSION and name != "diff_noguid"
        self.guid_w = GUID4 if self.guided else None

    def sample4(self, batch, K, seed=0, steps=None):
        if self.name in DIFFUSION:
            return clip_gen_v2(ddim_sample_v2(self.model, batch, K, steps=steps, guid_w=self.guid_w, sdf=self.sdf, seed=seed), batch["smax"])
        torch.manual_seed(seed)
        with torch.no_grad():
            g = clip_gen_v2(self.model.sample(batch, K), batch["smax"])
        if self.name == "cvae_flat_barrier":
            g = barrier_project(g, batch, self.sdf, self.disp_scale)
        return g

    def sample(self, batch, K, seed=0, steps=None):
        g4 = self.sample4(batch, K, seed, steps)
        absp = batch["origin"][:, None, None] + torch.cumsum(g4[..., :2], dim=2) * self.disp_scale
        vit = (g4[..., 2:] + 1.0) / 2.0
        return absp, vit


def load_generator(name, seed=42, ckpt_dir=None, device=None, sdf=None, disp_scale=None, n_champ=None):
    assert name in NAMES, name
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ckpt_dir or config.checkpoint_dir()
    model = build_model(name, n_champ)
    load_state(model, name, ckpt_dir / checkpoint_name(name, seed))
    model = model.to(device).eval()
    if disp_scale is None:
        from ..dtg.segments import load_train_stats
        disp_scale = load_train_stats()["disp_scale"]
    return Sampler(name, model, sdf or SDF(), disp_scale, device)


_DS = {}


def batch_from_segment(seg, rec, device, seg_dir=None):
    from ..dtg import windows
    if "test" not in _DS:
        _DS["test"] = windows.VitalsWindowDataset("test")
    if seg_dir is None and rec.get("kind", "aligned") != "aligned":
        from ..recommend.align import segment_path
        seg_dir = segment_path(rec).parent
    batch, _ = windows.batch_for(_DS["test"], rec, 1, device, seg_dir=seg_dir)
    return batch
