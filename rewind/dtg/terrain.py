"""Signed-distance field of the walkable map: construction from the terrain mask, lookup, local patches, barrier projection."""
import numpy as np
from .. import config

GRID, COORD_MAX, CELL = 1500, 15000.0, 10.0
PATCH, PATCH_SPACING, SDF_NORM = 33, 20.0, 300.0


def build_sdf(mask_path=None, out_path=None):
    from scipy import ndimage
    d = np.load(mask_path or (config.ASSETS / "terrain_mask.npz"))
    walk = d["walkable"].T
    din = ndimage.distance_transform_edt(walk)
    dout, (ii, jj) = ndimage.distance_transform_edt(~walk, return_indices=True)
    sdf = (din - dout).astype(np.float32) * CELL
    near = np.stack([ii, jj]).astype(np.uint16)
    out_path = out_path or (config.DATA / "terrain_sdf.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, sdf=sdf, near=near, cell=CELL, coord_max=COORD_MAX, axes="xz")
    return sdf, near


class SDF:
    def __init__(self, path=None):
        path = path or (config.DATA / "terrain_sdf.npz")
        if not path.exists():
            build_sdf(out_path=path)
        d = np.load(path)
        self.sdf = d["sdf"]; self.near = d["near"]
        self.cell = float(d["cell"]); self.coord_max = float(d["coord_max"])
        self.g = self.sdf.shape[0]
        self._t = {}

    @classmethod
    def from_arrays(cls, sdf, near, cell, coord_max):
        s = cls.__new__(cls)
        s.sdf, s.near, s.cell, s.coord_max, s.g, s._t = sdf, near, float(cell), float(coord_max), sdf.shape[0], {}
        return s

    def _ij(self, pos):
        ij = np.clip((np.asarray(pos) / self.cell).astype(np.int64), 0, self.g - 1)
        return ij[..., 0], ij[..., 1]

    def at_np(self, pos):
        i, j = self._ij(pos)
        return self.sdf[i, j]

    def torch_grid(self, device):
        import torch
        if device not in self._t:
            self._t[device] = torch.from_numpy(self.sdf).to(device)[None, None]
        return self._t[device]

    def at_torch(self, pos):
        import torch
        import torch.nn.functional as F
        g = self.torch_grid(pos.device)
        u = pos[..., 1] / self.coord_max * 2 - 1
        v = pos[..., 0] / self.coord_max * 2 - 1
        grid = torch.stack([u, v], -1).reshape(1, -1, 1, 2)
        out = F.grid_sample(g, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return out.reshape(pos.shape[:-1])

    def patch(self, centers):
        off = (np.arange(PATCH) - PATCH // 2) * PATCH_SPACING
        gx = centers[:, None, None, 0] + off[None, :, None]
        gz = centers[:, None, None, 1] + off[None, None, :]
        gx, gz = np.broadcast_arrays(gx, gz)
        v = self.at_np(np.stack([gx, gz], -1))
        return np.clip(v / SDF_NORM, -1, 1)[:, None].astype(np.float32)

    def project(self, pos):
        pos = np.asarray(pos, np.float64).copy()
        i, j = self._ij(pos)
        inwall = self.sdf[i, j] < 0
        if inwall.any():
            ii = self.near[0][i[inwall], j[inwall]].astype(np.float64)
            jj = self.near[1][i[inwall], j[inwall]].astype(np.float64)
            pos[inwall] = np.stack([(ii + .5) * self.cell, (jj + .5) * self.cell], -1)
        return pos
