"""Window dataset for the generators (past 10-channel state, future displacement and vitals) and batch helpers."""
import json
import numpy as np
from .. import config
from . import segments as S
from .terrain import SDF, COORD_MAX


def load_windows_index(split):
    return json.load(open(config.DATA / f"windows_index_{split}.json"))


class VitalsWindowDataset:
    def __init__(self, split, seg_dir=None, sdf=None, stats=None, index=None):
        self.seg_dir = str(seg_dir or config.segment_dir())
        self.index = index if index is not None else json.load(open(config.DATA / f"windows_index_{split}.json"))
        st = stats or S.load_train_stats()
        self.disp_scale = st["disp_scale"]
        sm = st["smax"]
        self.smax_tab, self.smax_def = sm["per_champ"], sm["default"]
        self.q99_tab, self.q99_def = sm.get("q99", {}), sm.get("q99_default", sm["default"])
        mb = st["mobility"]
        self.mob_tab, self.mob_def = mb["per_champ"], mb["default"]
        self.wallpass = set(st["wallpass"]["passer"])
        self.ranges, self.r_def = S.attack_ranges()
        self.vocab = S.load_champ_vocab()
        self.nores = S.load_nores()
        self.sdf = sdf or SDF()

    def __len__(self):
        return len(self.index)

    def window(self, mid, si, a, flag=1):
        d = S.seg_npz(self.seg_dir, mid)
        s, e = d["seg_bounds"][si]
        return self.from_arrays(d["pos_i"][s:e], d["feat"][s:e], d["champ"].tolist(), d["team"], a, flag)

    def from_arrays(self, pos, feat, champ_names, team, a, flag=1):
        W, T_F = S.HP["W"], S.HP["T_F"]
        pp = pos[a - W:a]
        fp = np.concatenate([pp[-1:], pos[a:a + T_F]])
        disp = np.diff(fp, axis=0) / self.disp_scale
        pdisp = np.diff(np.concatenate([pp[:1], pp]), axis=0) / self.disp_scale
        past = np.concatenate([pp / COORD_MAX, pdisp, feat[a - W:a]], -1).astype(np.float32)
        fut = feat[a:a + T_F]
        alive = 1.0 - fut[:, :, 4]
        hp = fut[:, :, 0].copy(); res = fut[:, :, 1].copy()
        hp[fut[:, :, 4] > 0.5] = 0.0
        nr = np.array([c in self.nores for c in champ_names], bool)
        res[:, nr] = 1.0
        vit = np.clip(np.stack([hp, res], -1), 0.0, 1.0) * 2.0 - 1.0
        mob = np.array([self.mob_tab.get(c, self.mob_def) for c in champ_names], np.float32)
        mob[:, :4] /= self.disp_scale
        return dict(
            past=past, fut_disp=disp.astype(np.float32), fut=np.concatenate([disp, vit], -1).astype(np.float32),
            alive=alive.astype(np.float32),
            champ=np.array([self.vocab.get(c, 0) for c in champ_names], np.int64),
            smax=np.array([self.smax_tab.get(c, self.smax_def) for c in champ_names], np.float32) / self.disp_scale,
            origin=pp[-1].astype(np.float32), mob=mob, patch=self.sdf.patch(pp[-1]), enc_flag=np.int64(flag),
            q99=np.array([self.q99_tab.get(c, self.q99_def) for c in champ_names], np.float32),
            wp=np.array([c in self.wallpass for c in champ_names], np.float32),
            rng=np.array([self.ranges.get(c, self.r_def) for c in champ_names], np.float32),
            team=np.asarray(team).astype(np.int64))

    def __getitem__(self, k):
        mid, si, a, flag = self.index[k]
        return self.window(mid, si, a, flag)


def make_loader(ds, batch, shuffle, workers=4, seed=0):
    import torch
    g = torch.Generator(); g.manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=True,
                                       drop_last=shuffle, generator=g)


def to_dev(batch, device):
    import torch
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def prep_batch(batch, device, disp_scale):
    b = to_dev(batch, device)
    b["_disp_scale"] = disp_scale
    b["_q99"] = b["q99"]; b["_wallpass"] = b["wp"]; b["_team"] = b["team"]
    return b


def disp_to_abs(origin, disp, disp_scale):
    import torch
    if isinstance(disp, torch.Tensor):
        return origin.unsqueeze(-3) + torch.cumsum(disp, -3) * disp_scale
    return origin[..., None, :, :] + np.cumsum(disp, -3) * disp_scale


def batch_for(ds, rec, B, device, seg_dir=None):
    import copy
    d0 = ds
    if seg_dir is not None and str(seg_dir) != ds.seg_dir:
        d0 = copy.copy(ds); d0.seg_dir = str(seg_dir)
    d = S.seg_npz(d0.seg_dir, rec["mid"])
    s0, _ = d["seg_bounds"][rec["si"]]
    it = d0.window(rec["mid"], rec["si"], int(rec["g_loc"] - s0), 1)
    return expand_item(it, B, device, ds.disp_scale), d


def expand_item(it, B, device, disp_scale):
    import torch
    b = {}
    for k, v in it.items():
        t = torch.as_tensor(v)
        b[k] = t[None].repeat(B, *([1] * t.dim())).to(device)
    b["_disp_scale"] = disp_scale
    b["_q99"] = b["q99"]; b["_wallpass"] = b["wp"]; b["_team"] = b["team"]
    return b


def make_batch(ds, past_pos, feat, champ_names, team, B, device):
    W = S.HP["W"]
    pos = np.concatenate([past_pos, np.repeat(past_pos[-1:], S.HP["T_F"], 0)], 0).astype(np.float32)
    ft = np.concatenate([feat, np.repeat(feat[-1:], S.HP["T_F"], 0)], 0).astype(np.float32)
    it = ds.from_arrays(pos, ft, list(champ_names), team, W, 1)
    return expand_item(it, B, device, ds.disp_scale)
