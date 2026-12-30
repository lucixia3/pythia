r"""Generador aprendido de cabeza y tejidos: VAE + difusion latente 3D, condicionado por la fuente.

    python anatomia_aprendida/modelo.py vae   [--epocas 200]        # entrena el autoencoder
    python anatomia_aprendida/modelo.py techo                      # reconstruccion de val (cota del LDM)
    python anatomia_aprendida/modelo.py ldm   [--epocas 800]        # entrena el prior latente
    python anatomia_aprendida/modelo.py muestra --n 8 --semilla 0   # muestras + perfil

Datos: `datos/aprendida_128.npz` (prep.py): 6 clases (aire, extracraneal, hueso, LCR, gris, blanca)
en la rejilla canonica a 1.2 mm, 128x128x96. Solo el split `train` entra en el entrenamiento.

VAE: AutoencoderKL de MONAI, entrada one-hot en +-1, salida 6 logits con entropia cruzada (el
objetivo es categorico), compresion 4x por eje -> latente 4x32x32x24. Mismo diseno que
`pythia_modelos/10_anatomia/train_vae.py`, que ya funciono a 64^3.

LDM: DiffusionModelUNet sobre el latente escalado por su desviacion tipica, v-prediction, mas 3
canales de coordenadas (la posicion importa: el craneo esta arriba, la fosa posterior abajo) y una
EMBEDDING DE CLASE con la fuente (0 = ISLES, 1 = CQ500). Por que: CQ500 aporta variabilidad de
craneo y cabeza, pero su segmentador recupera menos LCR (0.05-0.07 del volumen frente a 0.10 en
ISLES). Condicionando por la fuente y muestreando SIEMPRE con ISLES, el modelo aprende la forma de
la cabeza de los dos y el parenquima con el estilo de ISLES.

Muestreo DDIM con semilla: (semilla, n) -> los mismos mapas siempre.
VRAM: tope de 38 GB (en Windows pasarse desborda a RAM y tumba el driver).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F
from monai.networks.nets import AutoencoderKL, DiffusionModelUNet
from monai.networks.schedulers import DDIMScheduler, DDPMScheduler

AQUI = Path(__file__).resolve().parent
DATOS = AQUI / "datos"
CKPT = AQUI / "ckpt"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NC = 6
AIRE, EXTRA, HUESO, LCR, GRIS, BLANCA = range(6)
LAT = 4
BETAS = dict(schedule="scaled_linear_beta", beta_start=0.0015, beta_end=0.0195,
             prediction_type="v_prediction")
CLIP = dict(clip_sample=False)
VRAM_TOPE = 38_000
FUENTE = {"isles": 0, "cq500": 1}
MM = 1.2


# ----------------------------------------------------------------- utilidades
def vigila(etq=""):
    if DEV == "cuda" and torch.cuda.memory_reserved() / 2 ** 20 > VRAM_TOPE:
        raise RuntimeError(f"VRAM > {VRAM_TOPE} MiB {etq}: baja --bs")


def a_continuo(y):
    return F.one_hot(y.long(), NC).permute(0, 4, 1, 2, 3).float() * 2.0 - 1.0


def carga(split="train"):
    d = np.load(DATOS / "aprendida_128.npz")
    m = d["split"] == split
    y = torch.from_numpy(d["y"][m]).long()
    f = torch.tensor([FUENTE[s] for s in d["fuente"][m]]).long()
    return y, f, d["ids"][m]


def perfil(y):
    """Magnitudes de anatomia de un mapa a 1.2 mm (las mismas para real y generado)."""
    intra = y >= LCR
    lcr = y == LCR
    prof = lcr & (ndi.distance_transform_edt(intra) > 12 * 0.6 / MM)   # 12 vox a 0.6 mm
    _, nb = ndi.label(y == BLANCA)
    n = max(intra.sum(), 1)
    return {"f_lcr": float(lcr.sum() / n), "f_vent": float(prof.sum() / n),
            "f_gris": float((y == GRIS).sum() / n), "comp_blanca": int(nb),
            "intra_ml": float(intra.sum() * MM ** 3 / 1000)}


def resumen(ys):
    ps = [perfil(y) for y in ys]
    return {k: float(np.median([p[k] for p in ps])) for k in ps[0]}


def red_vae():
    return AutoencoderKL(spatial_dims=3, in_channels=NC, out_channels=NC, channels=(32, 64, 128),
                         latent_channels=LAT, num_res_blocks=2, attention_levels=(False, False, False),
                         norm_num_groups=16, with_encoder_nonlocal_attn=False,
                         with_decoder_nonlocal_attn=False)


def red_ldm():
    return DiffusionModelUNet(spatial_dims=3, in_channels=LAT + 3, out_channels=LAT,
                              channels=(128, 256, 384), attention_levels=(False, True, True),
                              num_head_channels=32, num_res_blocks=2, num_class_embeds=len(FUENTE))


_CO = {}


def con_coords(z):
    k = tuple(z.shape[2:])
    if k not in _CO:
        ejes = [torch.linspace(-1, 1, s, device=z.device) for s in k]
        _CO[k] = torch.stack(torch.meshgrid(*ejes, indexing="ij"))[None]
    return torch.cat([z, _CO[k].expand(z.shape[0], -1, -1, -1, -1)], 1)


def carga_vae():
    est = torch.load(CKPT / "vae.pt", map_location=DEV, weights_only=False)
    v = red_vae().to(DEV); v.load_state_dict(est["model"]); v.eval()
    return v


@torch.no_grad()
def codifica(vae, Y, bs=2):
    out = []
    for k in range(0, len(Y), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            mu, _ = vae.encode(a_continuo(Y[k:k + bs].to(DEV)))
        out.append(mu.float().cpu())
    return torch.cat(out)


@torch.no_grad()
def decodifica(vae, z, bs=2):
    out = []
    for k in range(0, len(z), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            lg = vae.decode(z[k:k + bs].to(DEV)).float()
        out.append(lg.cpu())
    return torch.cat(out)            # logits (B, 6, 128, 128, 96)


# ----------------------------------------------------------------- VAE
def entrena_vae(a):
    Y, _, _ = carga("train"); Yv, _, _ = carga("val")
    print(f"VAE: {len(Y)} train, {len(Yv)} val", flush=True)
    net = red_vae().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    CKPT.mkdir(exist_ok=True)
    ep0, hist = 0, []
    if a.resume and (CKPT / "vae.pt").exists():
        est = torch.load(CKPT / "vae.pt", map_location=DEV, weights_only=False)
        net.load_state_dict(est["model"]); opt.load_state_dict(est["opt"]); ep0 = est["epoch"] + 1
        hist = est.get("hist", [])
    rng = np.random.default_rng(0)
    for ep in range(ep0, a.epocas):
        t0 = time.time(); net.train(); pc, pk = [], []
        orden = rng.permutation(len(Y))
        for k in range(0, len(orden), a.bs):
            yb = Y[orden[k:k + a.bs]].to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                rec, mu, sg = net(a_continuo(yb))
            ce = F.cross_entropy(rec.float(), yb)
            kl = (0.5 * (mu.float() ** 2 + sg.float() ** 2 - 2 * sg.float().log() - 1)).sum() / yb.numel()
            loss = ce + a.kl * kl
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            pc.append(ce.item()); pk.append(kl.item())
            if k == 0:
                vigila(f"(vae ep {ep + 1})")
        h = {"ep": ep + 1, "ce": float(np.mean(pc)), "kl": float(np.mean(pk)), "s": time.time() - t0}
        if (ep + 1) % a.mon == 0 or ep + 1 == a.epocas:
            net.eval()
            rec = decodifica(net, codifica(net, Yv[:8])).argmax(1).numpy().astype(np.uint8)
            h["val_rec"] = resumen(rec); h["val_real"] = resumen(Yv[:8].numpy())
            h["val_acierto"] = float((rec == Yv[:8].numpy()).mean())
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "epoch": ep, "hist": hist + [h]},
                       CKPT / "vae.pt")
        hist.append(h)
        print(json.dumps(h), flush=True)


# ----------------------------------------------------------------- LDM
def entrena_ldm(a):
    vae = carga_vae()
    Y, Fu, _ = carga("train")
    Z = codifica(vae, Y)
    escala = float(1.0 / Z.std())
    Z = Z * escala
    print(f"LDM: {len(Z)} latentes {tuple(Z.shape[1:])}, escala {escala:.4f}", flush=True)
    net = red_ldm().to(DEV)
    sch = DDPMScheduler(num_train_timesteps=1000, **BETAS, **CLIP)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    ep0, hist = 0, []
    if a.resume and (CKPT / "ldm.pt").exists():
        est = torch.load(CKPT / "ldm.pt", map_location=DEV, weights_only=False)
        net.load_state_dict(est["model"]); opt.load_state_dict(est["opt"]); ep0 = est["epoch"] + 1
        hist = est.get("hist", [])
    real = resumen(carga("val")[0][:16].numpy())
    rng = np.random.default_rng(0)
    for ep in range(ep0, a.epocas):
        t0 = time.time(); net.train(); perd = []
        orden = rng.permutation(len(Z))
        for k in range(0, len(orden), a.bs):
            idx = orden[k:k + a.bs]
            zb = Z[idx].to(DEV); fb = Fu[idx].to(DEV)
            ruido = torch.randn_like(zb)
            t = torch.randint(0, 1000, (len(zb),), device=DEV).long()
            zt = sch.add_noise(zb, ruido, t); v = sch.get_velocity(zb, ruido, t)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                pred = net(x=con_coords(zt), timesteps=t, class_labels=fb)
            loss = F.mse_loss(pred.float(), v)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            perd.append(loss.item())
            if k == 0:
                vigila(f"(ldm ep {ep + 1})")
        h = {"ep": ep + 1, "perdida": float(np.mean(perd)), "s": time.time() - t0}
        if (ep + 1) % a.mon == 0 or ep + 1 == a.epocas:
            ys = muestrea(net, vae, escala, n=8, semilla=0)
            h["muestras"] = resumen(ys); h["real_val"] = real
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "epoch": ep, "escala": escala,
                        "hist": hist + [h]}, CKPT / "ldm.pt")
            torch.save({"model": net.state_dict(), "epoch": ep, "escala": escala}, CKPT / f"ldm_ep{ep + 1:04d}.pt")
        hist.append(h)
        print(json.dumps(h), flush=True)


@torch.no_grad()
def muestrea(net, vae, escala, n=1, semilla=0, pasos=100, fuente="isles", bs=4, logits=False):
    """(semilla, n) -> n mapas 128x128x96 de 6 clases. Reproducible."""
    sch = DDIMScheduler(num_train_timesteps=1000, **BETAS, **CLIP)
    sch.set_timesteps(pasos)
    net.eval()
    out = []
    for k in range(0, n, bs):
        m = min(bs, n - k)
        g = torch.Generator(device=DEV).manual_seed(int(semilla) * 1000 + k)
        z = torch.randn((m, LAT, 32, 32, 24), device=DEV, generator=g)
        c = torch.full((m,), FUENTE[fuente], device=DEV, dtype=torch.long)
        for t in sch.timesteps:
            tt = torch.full((m,), int(t), device=DEV, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                e = net(x=con_coords(z), timesteps=tt, class_labels=c).float()
            z, _ = sch.step(e, t, z)
        lg = decodifica(vae, z / escala)
        out.append(lg.numpy() if logits else lg.argmax(1).numpy().astype(np.uint8))
    return np.concatenate(out)


_RED = {}
# el checkpoint del prior que usa la fuente `aprendida`; se elige con muestras (ver ELEGIDO.md)
CKPT_ELEGIDO = "ldm_elegido.pt"


def genera_mapa(semilla, fuente="isles", ckpt=None):
    """Interfaz para ensambla: semilla -> logits (6, 128, 128, 96) float32 de UNA cabeza."""
    if not _RED:
        est = torch.load(CKPT / (ckpt or CKPT_ELEGIDO), map_location=DEV, weights_only=False)
        net = red_ldm().to(DEV); net.load_state_dict(est["model"])
        _RED.update(net=net, vae=carga_vae(), escala=est["escala"])
    return muestrea(_RED["net"], _RED["vae"], _RED["escala"], n=1, semilla=semilla,
                    fuente=fuente, logits=True)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["vae", "ldm", "techo", "muestra"])
    ap.add_argument("--epocas", type=int, default=None)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl", type=float, default=1e-6)
    ap.add_argument("--mon", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    if a.modo == "vae":
        a.epocas = a.epocas or 200; a.bs = a.bs or 2
        entrena_vae(a)
    elif a.modo == "ldm":
        a.epocas = a.epocas or 800; a.bs = a.bs or 8; a.mon = max(a.mon, 50)
        entrena_ldm(a)
    elif a.modo == "techo":
        vae = carga_vae(); Yv, _, _ = carga("val")
        rec = decodifica(vae, codifica(vae, Yv)).argmax(1).numpy().astype(np.uint8)
        print(json.dumps({"real": resumen(Yv.numpy()), "reconstruido": resumen(rec),
                          "acierto": float((rec == Yv.numpy()).mean())}, indent=1))
    else:
        est = torch.load(CKPT / "ldm.pt", map_location=DEV, weights_only=False)
        net = red_ldm().to(DEV); net.load_state_dict(est["model"])
        ys = muestrea(net, carga_vae(), est["escala"], n=a.n, semilla=a.semilla)
        np.savez_compressed(AQUI / f"muestras_s{a.semilla}.npz", y=ys)
        print(json.dumps(resumen(ys), indent=1))


if __name__ == "__main__":
    main()
