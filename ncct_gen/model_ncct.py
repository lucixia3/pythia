"""El pintor de NCCT: la misma red que el de CTA, con dos diferencias.

1. **53 canales de etiqueta** en vez de 49: los 49 de `cta_gen` (41 `sem` + 4 `tis`
   + 4 `par`) mas 4 de lesion (oculto / sutil / evidente / marcado). El mapa es el
   MISMO, que es lo que hace que el NCCT sea el mismo paciente que la CTA.
2. **Los vasos se apagan al pintar.** En el mapa del paciente vienen etiquetados
   (viene de la CTA), pero en un NCCT no se ven: no hay contraste. Si se dejaran
   encendidos, el modelo veria 36 canales que en su entrenamiento SIEMPRE estuvieron
   a cero (CTseg no segmenta vasos) y su respuesta seria cualquier cosa. Se pasan a
   SOFT antes de muestrear -- que es ademas lo correcto fisicamente.

Todo lo demas se hereda de `cta_gen.model` tal cual, incluidas las dos cosas que
alli costaron caro y aqui aplican igual: v-prediction (con eps el muestreo desde
ruido puro devuelve un volumen plano) y DDIM al muestrear.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from monai.networks.nets import SPADEDiffusionModelUNet

sys.path.insert(0, str(Path(__file__).parent))
import common_ncct as N
from common_ncct import C, T

# lo que no cambia: schedulers, warm_start y el muestreo por ventana deslizante
sys.path.insert(0, str(N.CTA_GEN))
import model as MC                                          # noqa: E402
from model import scheduler, sampler, warm_start            # noqa: E402,F401


def build(channels=(32, 64, 128, 192), spade_ch=64, label_nc=None):
    return SPADEDiffusionModelUNet(
        spatial_dims=3, in_channels=1, out_channels=1,
        label_nc=label_nc or N.N_CLASSES_IN,     # 53
        channels=channels, attention_levels=(False,) * len(channels),
        num_res_blocks=2, norm_num_groups=32,
        spade_intermediate_channels=spade_ch)


def sin_vasos(sem):
    """El mapa como lo ve un NCCT: sin contraste, el vaso es parenquima."""
    out = np.asarray(sem).copy()
    v = (out >= C.VESSEL0) & (out <= C.VESSEL0 + C.N_VESSEL - 1)
    out[v] = C.SOFT
    out[out == C.ANEURYSM] = C.SOFT
    out[out == C.THROMBUS] = C.SOFT
    return out


def labelmap(sem, tis, par, les, device):
    """(sem, tis, par, les) -> (B,53,D,H,W) multi-hot, igual que en cta_gen."""
    x = MC.onehot(sem, device)
    return torch.cat([x,
                      MC._canales(tis, T.N_TIS, device, x.shape),
                      MC._canales(par, T.N_PAR, device, x.shape),
                      MC._canales(les, N.N_LES, device, x.shape)], dim=1)


@torch.no_grad()
def sample(net, sched, sem, device, tis=None, par=None, les=None, steps=50,
           patch=128, overlap=0.5, bs=4, seed=None, progress=None, guidance=1.0,
           pad=16, n_ch=1, denorm=True, extra=None, extra_cval=0.0):
    """Ventana deslizante sobre el volumen entero (ver `cta_gen.model.sample`).

    `guidance` por defecto 1.0 y NO 1.3: alli servia para levantar la intensidad de
    unos vasos de 1-2 voxeles que la difusion aplanaba. Aqui la estructura que
    importa es un infarto de centimetros, que no sufre ese problema; amplificar la
    condicion solo ensuciaria el parenquima. Si se quiere subir la conspicuidad del
    infarto, se sube la CLASE de lesion, que para eso esta.
    """
    net.eval()
    # Relleno en z: mismo apano que en `cta_gen.model.sample`. Sin el, los dos
    # ultimos cortes salian 8-12 HU por encima del resto -- el padding de ceros de
    # la convolucion en la cara de fuera del ultimo parche, que ahi no tiene ninguna
    # ventana vecina con la que promediarse.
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
        # canal extra de condicionamiento (el territorio del pintor de perfusion).
        # Va DETRAS de los 53 de siempre, asi que no altera nada de lo anterior.
        seg = torch.cat([seg, torch.as_tensor(extra, dtype=torch.float32,
                                              device=device)[None, None]], dim=1)
    seg_u = None
    if guidance != 1.0:
        les0 = None if les is None else np.zeros_like(les)   # "sin infarto"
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
    # `overlap` puede ser un escalar o uno por eje. En z hace falta MAS: con 0.5 y
    # parche 128 solo caben dos ventanas (0 y 64), la de abajo pinta media cabeza y
    # la de arriba la otra media, y cada una se asienta en un nivel distinto -- se
    # veia un cambio de parenquima en los ultimos cortes. Con 0.75 en z son tres y
    # comparten mucho mas, y solo cuesta un 50% mas (subirlo en x/y costaria 4x).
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

    # `denorm` es del NCCT: su x0 lleva la z-normalizacion de `common_ncct`. El
    # pintor de perfusion trae la suya propia, una por mapa, y la deshace el.
    out = (N.denormalize(x[0, 0].float()).clamp(-1, 1).cpu().numpy() if denorm
           else x[0].float().cpu().numpy())
    return out[..., pad:-pad] if pad else out
