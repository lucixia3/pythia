"""Tissue filling, HU styling helpers and CTA painter loader."""
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import cow_edit as E
import model as M
import tejidos as T

ROOT = Path(__file__).parent
DEV = "cuda"


def rebuild_sem(sem, ves):
    out = sem.copy()
    out[out >= C.VESSEL0] = C.SOFT
    m = ves > 0
    out[m] = C.VESSEL0 + ves[m].astype(np.uint8) - 1
    return out


def suaviza_parenquima(hu, sem, sigma=0.5):
    if not sigma:
        return hu
    ves = (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)
    protege = ndi.binary_dilation(ves | (sem == C.BONE) | (hu > 230), iterations=1)
    sm = ndi.gaussian_filter(hu, sigma)
    out = hu.copy()
    out[~protege] = sm[~protege]
    return out


def paciente_aleatorio(rng):
    return {"atrofia": int(rng.choice(4, p=[.25, .30, .25, .20])),
            "leuco": int(rng.choice(4, p=[.40, .30, .20, .10])),
            "calcio": int(rng.choice(4, p=[.35, .30, .20, .15])),
            "gb": float(rng.normal(14.0, 2.0)),
            "nivel": float(rng.normal(0.0, 6.0)),
            "ruido": float(rng.uniform(0.3, 0.8)),
            "corte": float(rng.uniform(0.0, 0.7))}


def rellena_tejido(sem, tis, par):
    hueco = (sem == C.SOFT) & (tis == T.NONE)
    if not hueco.any():
        return tis, par
    _, ind = ndi.distance_transform_edt(tis == T.NONE, return_indices=True)
    ix = tuple(i[hueco] for i in ind)
    tis, par = tis.copy(), par.copy()
    tis[hueco] = tis[ix]
    par[hueco] = par[ix]
    return tis, par


def atrofia_cortical(tis, par, k):
    if k <= 0:
        return tis, par
    enc, lcr = tis == T.ENCEFALO, tis == T.LCR
    d_ext = ndi.distance_transform_edt(enc | lcr)
    cortical = lcr & (d_ext < 12)
    if not cortical.any():
        return tis, par
    crece = ndi.binary_dilation(cortical, iterations=int(k)) & enc
    tis, par = tis.copy(), par.copy()
    tis[crece] = T.LCR
    par[crece] = T.NADA
    return tis, par


def sembrar_leuco(tis, par, rng, grado):
    r = (0, 2, 4, 7)[int(grado)]
    if r == 0:
        return par
    enc, lcr = tis == T.ENCEFALO, tis == T.LCR
    vent = lcr & (ndi.distance_transform_edt(enc | lcr) > 12)
    if not vent.any():
        return par
    d = ndi.distance_transform_edt(~vent)
    ruido = ndi.gaussian_filter(rng.normal(0, 1, par.shape).astype(np.float32), 6)
    ruido /= np.abs(ruido).max() + 1e-6
    par = par.copy()
    par[(d < r * (1 + 0.6 * ruido)) & (par == T.BLANCA)] = T.WMH
    return par


def sembrar_calcio(tis, par, rng, n):
    if n <= 0:
        return par
    enc, lcr = tis == T.ENCEFALO, tis == T.LCR
    vent = lcr & (ndi.distance_transform_edt(enc | lcr) > 12)
    if not vent.any():
        return par
    cerca = ndi.binary_dilation(vent, iterations=10)
    cand = np.array(np.nonzero((enc | vent) & cerca))
    if cand.shape[1] == 0:
        return par
    par = par.copy()
    for _ in range(int(n)):
        c = cand[:, rng.integers(cand.shape[1])]
        r = int(rng.integers(1, 4))
        sl = tuple(slice(max(0, c[i] - r), c[i] + r + 1) for i in range(3))
        bloque = par[sl]
        zz = np.ogrid[tuple(slice(0, s) for s in bloque.shape)]
        d2 = sum((z - (c[i] - sl[i].start)) ** 2 for i, z in enumerate(zz))
        bloque[d2 <= r * r] = T.CALCIO
    return par


def modula_parenquima(hu, tis, par, gb, plano=0.7):
    enc = (tis == T.ENCEFALO) & (par > 0)
    if not enc.any():
        return hu
    out = hu.copy()
    if plano:
        w = ndi.gaussian_filter(enc.astype(np.float32), 6)
        v = ndi.gaussian_filter(np.where(enc, hu, 0).astype(np.float32), 6)
        deriva = np.where(w > 0.2, v / np.maximum(w, 1e-6), 0) - np.median(hu[enc])
        out[enc] -= (plano * deriva)[enc]

    off = np.zeros(hu.shape, np.float32)
    off[par == T.GRIS] = gb / 2
    off[par == T.BLANCA] = -gb / 2
    off[par == T.WMH] = -gb / 2 - 8.0
    off[par == T.CALCIO] = 120.0
    return out + ndi.gaussian_filter(off, 0.8)


def ajusta_gris_blanca(hu, par, objetivo):
    if objetivo is None:
        return hu
    g, b = par == T.GRIS, par == T.BLANCA
    if g.sum() < 500 or b.sum() < 500:
        return hu
    actual = float(np.median(hu[g]) - np.median(hu[b]))
    d = objetivo - actual
    if abs(d) < 0.2:
        return hu
    off = np.zeros(hu.shape, np.float32)
    off[g] = d / 2
    off[b] = -d / 2
    return hu + ndi.gaussian_filter(off, 0.8)


def estilo_escaner(hu, sem, tis, nivel, ruido, corte):
    out = hu + nivel * ((tis == T.ENCEFALO) | (tis == T.EXTRA))
    out = suaviza_parenquima(out, sem, sigma=ruido)
    if corte > 0.05:
        protege = ndi.binary_dilation(
            (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1), iterations=1)
        sm = ndi.gaussian_filter1d(out, corte, axis=2)
        out = np.where(protege, out, sm)
    return out


def load_gen(ckpt="gen_best.pt"):
    ck = torch.load(ROOT / "ckpt" / ckpt, map_location=DEV, weights_only=False)
    net = M.build().to(DEV)
    try:
        net.load_state_dict(ck["model"])
    except RuntimeError:
        r = M.warm_start(net, ck["model"], verbose=False)
        print(f"checkpoint de menos canales: {r['iguales']} tensores tal cual, "
              f"{r['ampliados']} ampliados con ceros", flush=True)
    net.eval()
    val = ck.get("val") or ck.get("best")
    print(f"generador: {ckpt}, epoca {ck['epoch']+1}, val {val:.4f}")
    return net
