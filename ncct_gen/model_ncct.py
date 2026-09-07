"""NCCT diffusion network: same architecture, 53 label channels."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from monai.networks.nets import SPADEDiffusionModelUNet

sys.path.insert(0, str(Path(__file__).parent))
import common_ncct as N
from common_ncct import C, T

sys.path.insert(0, str(N.CTA_GEN))
import model as MC
from model import scheduler, sampler, warm_start


def build(channels=(32, 64, 128, 192), spade_ch=64, label_nc=None):
    return SPADEDiffusionModelUNet(
        spatial_dims=3, in_channels=1, out_channels=1,
        label_nc=label_nc or N.N_CLASSES_IN,
        channels=channels, attention_levels=(False,) * len(channels),
        num_res_blocks=2, norm_num_groups=32,
        spade_intermediate_channels=spade_ch)


def sin_vasos(sem):
    out = np.asarray(sem).copy()
    v = (out >= C.VESSEL0) & (out <= C.VESSEL0 + C.N_VESSEL - 1)
    out[v] = C.SOFT
    out[out == C.ANEURYSM] = C.SOFT
    out[out == C.THROMBUS] = C.SOFT
    return out


def labelmap(sem, tis, par, les, device):
    x = MC.onehot(sem, device)
    return torch.cat([x,
                      MC._canales(tis, T.N_TIS, device, x.shape),
                      MC._canales(par, T.N_PAR, device, x.shape),
                      MC._canales(les, N.N_LES, device, x.shape)], dim=1)


@torch.no_grad()
def sample(net, sched, sem, device, tis=None, par=None, les=None, steps=50,
           patch=128, overlap=0.5, bs=4, seed=None, progress=None, guidance=1.0,
           pad=16, n_ch=1, denorm=True, extra=None, extra_cval=0.0):
    net.eval()
    if pad:
        sem = np.pad(sem, ((0, 0), (0, 0), (pad, pad)), constant_values=C.SOFT)
        tis = None if tis is None else np.pad(tis, ((0, 0), (0, 0), (pad, pad)),
                                              constant_values=T.AIRE)
        par = None if par is None else np.pad(par, ((0, 0), (0, 0), (pad, pad)))
        les = None if les is None else np.pad(les, ((0, 0), (0, 0), (pad, pad)))
        extra = None if extra is None else np.pad(extra, ((0, 0), (0, 0), (pad, pad)),
                                                  constant_values=extra_cval)
    shape = sem.shape
    patch = min(patch, *shape)
    g = torch.Generator(device=device)
    if seed is not None:
        g.manual_seed(int(seed))
    x = torch.randn((1, n_ch, *shape), device=device, generator=g)

    seg = labelmap(sem[None], None if tis is None else tis[None],
                   None if par is None else par[None],
                   None if les is None else les[None], device)
    if extra is not None:
        seg = torch.cat([seg, torch.as_tensor(extra, dtype=torch.float32,
                                              device=device)[None, None]], dim=1)
    seg_u = None
    if guidance != 1.0:
        les0 = None if les is None else np.zeros_like(les)
        seg_u = labelmap(sem[None], None if tis is None else tis[None],
                         None if par is None else par[None],
                         None if les0 is None else les0[None], device)
        if extra is not None:
            seg_u = torch.cat([seg_u, torch.as_tensor(
                extra, dtype=torch.float32, device=device)[None, None]], dim=1)
    sched.set_timesteps(steps)

    ax = [torch.exp(-0.5 * ((torch.arange(patch, device=device) - (patch - 1) / 2)
                            / (0.25 * patch)) ** 2) for _ in range(3)]
    w = (ax[0][:, None, None] * ax[1][None, :, None] * ax[2][None, None, :])[None, None]
    ov = (overlap,) * 3 if np.isscalar(overlap) else tuple(overlap)
    starts = [sorted({*range(0, dim - patch + 1, max(1, int(patch * (1 - o)))),
                      dim - patch}) for dim, o in zip(shape, ov)]
    coords = [(z, y, xx) for z in starts[0] for y in starts[1] for xx in starts[2]]

    for i, t in enumerate(sched.timesteps):
        eps = torch.zeros_like(x)
        acc = torch.zeros_like(x)
        for k in range(0, len(coords), bs):
            chunk = coords[k:k + bs]
            xb = torch.cat([x[:, :, z:z + patch, y:y + patch, u:u + patch]
                            for z, y, u in chunk])
            sb = torch.cat([seg[:, :, z:z + patch, y:y + patch, u:u + patch]
                            for z, y, u in chunk])
            tt = torch.full((len(chunk),), int(t), device=device, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = net(x=xb, timesteps=tt, seg=sb).float()
                if seg_u is not None:
                    sbu = torch.cat([seg_u[:, :, z:z + patch, y:y + patch, u:u + patch]
                                     for z, y, u in chunk])
                    eu = net(x=xb, timesteps=tt, seg=sbu).float()
                    e = eu + guidance * (e - eu)
            for j, (z, y, u) in enumerate(chunk):
                eps[:, :, z:z + patch, y:y + patch, u:u + patch] += e[j:j + 1] * w
                acc[:, :, z:z + patch, y:y + patch, u:u + patch] += w
        eps = eps / acc.clamp_min(1e-8)
        x, _ = sched.step(eps, t, x, generator=g)
        if progress and (i % 10 == 0 or i == len(sched.timesteps) - 1):
            progress(i + 1, len(sched.timesteps))

    out = (N.denormalize(x[0, 0].float()).clamp(-1, 1).cpu().numpy() if denorm
           else x[0].float().cpu().numpy())
    return out[..., pad:-pad] if pad else out
