from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
for _p in (str(RAIZ / "anatomia_aprendida"), str(RAIZ / "cta_gen")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as C
import tejidos as T

AIRE, EXTRA, HUESO, LCR, GRIS, BLANCA = range(6)


def mapa_06(logits):
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(np.asarray(logits, np.float32))[None]
    x = F.interpolate(x, size=tuple(C.SHAPE), mode="trilinear", align_corners=False)
    return x[0].argmax(0).numpy().astype(np.uint8)


def a_S(y):
    sem = np.full(y.shape, C.SOFT, np.uint8)
    sem[y == HUESO] = C.BONE
    tis = np.zeros(y.shape, np.uint8)
    tis[y == AIRE] = T.AIRE
    tis[y == EXTRA] = T.EXTRA
    tis[y == LCR] = T.LCR
    tis[(y == GRIS) | (y == BLANCA)] = T.ENCEFALO
    par = np.zeros(y.shape, np.uint8)
    par[y == GRIS] = T.GRIS
    par[y == BLANCA] = T.BLANCA
    return sem, tis, par


def cabeza(seed=0, sim=None, shape=None, ckpt=None):
    import torch
    import modelo as M
    try:
        logits = M.genera_mapa(int(seed), ckpt=ckpt)
    finally:
        M._RED.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    y = mapa_06(logits)
    sem, tis, par = a_S(y)
    intra = (tis == T.ENCEFALO) | (tis == T.LCR)
    n = max(int(intra.sum()), 1)
    info = {"fuente": "aprendida", "ckpt": M.CKPT_ELEGIDO if ckpt is None else ckpt,
            "intra_ml": round(n * C.SPACING ** 3 / 1000, 1),
            "f_lcr": round(float((tis == T.LCR).sum() / n), 4),
            "f_gris": round(float((par == T.GRIS).sum() / n), 4)}
    return sem, tis, par, info
