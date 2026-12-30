r"""Cabeza y tejidos APRENDIDOS: semilla -> (sem, tis, par, info). Sustituye a `cabeza.cabeza`.

El mapa sale de `anatomia_aprendida/modelo.py` (VAE + difusion latente, condicionado a la fuente
ISLES): 6 clases a 1.2 mm en la rejilla canonica (128x128x96). Los logits se llevan a 0.6 mm
(256x256x192) con interpolacion trilineal y argmax, y se traducen al contrato de S:

    clase      sem    tis        par
    aire       SOFT   AIRE       NADA
    extracr.   SOFT   EXTRA      NADA
    hueso      BONE   NONE       NADA
    LCR        SOFT   LCR        NADA
    gris       SOFT   ENCEFALO   GRIS
    blanca     SOFT   ENCEFALO   BLANCA

Es el mismo convenio que el corpus NCCT de entrenamiento (`ncct_gen/datos`: sem solo SOFT/BONE,
el aire va en `tis`). WMH y calcio NO salen de aqui: los siembra `ensambla` como en la fuente
parametrica. El arbol tampoco: lo pone `arbol.py` (ver `ensambla(..., cabeza_fn=...)`).

`sim` se acepta por compatibilidad con `cabeza.cabeza` y no se usa: la cabeza aprendida ya esta en
la rejilla canonica con su propio tamano, y `ensambla` reescala el arbol a ese tamano (`escala_extra`).

La red se carga, se muestrea y se LIBERA: el proceso que llama va a cargar despues los pintores
(~39 GB) y no puede tener el LDM y el VAE ocupando la tarjeta a la vez.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
for _p in (str(RAIZ / "anatomia_aprendida"), str(RAIZ / "cta_gen")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as C          # noqa: E402
import tejidos as T         # noqa: E402

AIRE, EXTRA, HUESO, LCR, GRIS, BLANCA = range(6)


def mapa_06(logits):
    """(6, 128, 128, 96) logits -> (256, 256, 192) clases, trilineal sobre logits y argmax."""
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(np.asarray(logits, np.float32))[None]
    x = F.interpolate(x, size=tuple(C.SHAPE), mode="trilinear", align_corners=False)
    return x[0].argmax(0).numpy().astype(np.uint8)


def a_S(y):
    sem = np.full(y.shape, C.SOFT, np.uint8)
    sem[y == HUESO] = C.BONE
    tis = np.zeros(y.shape, np.uint8)                       # NONE bajo el hueso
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
