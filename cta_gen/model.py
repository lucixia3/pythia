"""CTA diffusion network and sampler."""
import numpy as np
import torch
import torch.nn.functional as F
from monai.networks.nets import SPADEDiffusionModelUNet
from monai.networks.schedulers import DDIMScheduler, DDPMScheduler

import common as C
import tejidos as T


def build(channels=(32, 64, 128, 192), spade_ch=64, label_nc=None):
    return SPADEDiffusionModelUNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        label_nc=label_nc or T.N_CLASSES_IN,
        channels=channels,
        attention_levels=(False,) * len(channels),
        num_res_blocks=2,
        norm_num_groups=32,
        spade_intermediate_channels=spade_ch,
    )


BETAS = dict(schedule="scaled_linear_beta", beta_start=0.0015, beta_end=0.0195,
             prediction_type="v_prediction")

CLIP = dict(clip_sample=False)


def scheduler(num_train_timesteps=1000):
    return DDPMScheduler(num_train_timesteps=num_train_timesteps, **BETAS, **CLIP)


def sampler(num_train_timesteps=1000):
    return DDIMScheduler(num_train_timesteps=num_train_timesteps, **BETAS, **CLIP)


def onehot(sem, device):
    x = torch.as_tensor(sem, device=device, dtype=torch.long)
    return F.one_hot(x, C.N_CLASSES).permute(0, 4, 1, 2, 3).float()


def _canales(mapa, n, device, shape):
    if mapa is None:
        return torch.zeros((shape[0], n - 1, *shape[2:]), device=device)
    m = torch.as_tensor(mapa, device=device, dtype=torch.long)
    return F.one_hot(m, n).permute(0, 4, 1, 2, 3).float()[:, 1:]


def labelmap(sem, tis, par, device):
    x = onehot(sem, device)
    return torch.cat([x,
                      _canales(tis, T.N_TIS, device, x.shape),
                      _canales(par, T.N_PAR, device, x.shape)], dim=1)


def warm_start(net, state, verbose=True):
    propio = net.state_dict()
    nuevos, iguales, saltados = [], 0, []
    for k, v in propio.items():
        if k not in state:
            saltados.append((k, "ausente")); continue
        w = state[k]
        if w.shape == v.shape:
            v.copy_(w); iguales += 1
        elif (len(w.shape) == len(v.shape) and w.shape[0] == v.shape[0]
              and w.shape[2:] == v.shape[2:] and v.shape[1] > w.shape[1]):
            v.zero_()
            v[:, :w.shape[1]].copy_(w)
            nuevos.append((k, tuple(w.shape), tuple(v.shape)))
        else:
            saltados.append((k, f"{tuple(w.shape)} vs {tuple(v.shape)}"))
    net.load_state_dict(propio)
    if verbose:
        print(f"warm start: {iguales} tensores copiados tal cual, "
              f"{len(nuevos)} ampliados con ceros, {len(saltados)} sin emparejar")
        for k, a, b in nuevos[:4]:
            print(f"    ampliado {k}  {a} -> {b}")
        if len(nuevos) > 4:
            print(f"    ... y {len(nuevos)-4} mas")
        for k, why in saltados[:6]:
            print(f"    SIN EMPAREJAR {k}  ({why})")
    return {"iguales": iguales, "ampliados": len(nuevos), "saltados": len(saltados)}


@torch.no_grad()
def sample(net, sched, sem, device, tis=None, par=None, steps=50, patch=128,
           overlap=0.5, bs=4, seed=None, progress=None, guidance=1.3, pad=16):
    net.eval()
    if pad:
        sem = np.pad(sem, ((0, 0), (0, 0), (pad, pad)), constant_values=C.SOFT)
        if tis is not None:
            tis = np.pad(tis, ((0, 0), (0, 0), (pad, pad)), constant_values=T.AIRE)
        if par is not None:
            par = np.pad(par, ((0, 0), (0, 0), (pad, pad)), constant_values=0)
    shape = sem.shape
    patch = min(patch, *shape)
    g = torch.Generator(device=device)
    if seed is not None:
        g.manual_seed(int(seed))
    x = torch.randn((1, 1, *shape), device=device, generator=g)

    tis_b = None if tis is None else tis[None]
    par_b = None if par is None else par[None]
    seg = labelmap(sem[None], tis_b, par_b, device)
    seg_u = None
    if guidance != 1.0:
        sem0 = sem.copy()
        sem0[(sem0 >= C.VESSEL0) & (sem0 <= C.VESSEL0 + C.N_VESSEL - 1)] = C.SOFT
        seg_u = labelmap(sem0[None], tis_b, par_b, device)
    sched.set_timesteps(steps)

    ax = [torch.exp(-0.5 * ((torch.arange(patch, device=device) - (patch - 1) / 2)
                            / (0.25 * patch)) ** 2) for _ in range(3)]
    w = (ax[0][:, None, None] * ax[1][None, :, None] * ax[2][None, None, :])[None, None]

    step = max(1, int(patch * (1 - overlap)))
    starts = [sorted({*range(0, dim - patch + 1, step), dim - patch}) for dim in shape]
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

    out = C.denormalize(x[0, 0].float()).clamp(-1, 1).cpu().numpy()
    return out[:, :, pad:-pad] if pad else out
