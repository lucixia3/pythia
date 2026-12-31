from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

RAIZ = Path(__file__).resolve().parent.parent
MIN_COMP = 60


def carga_lcr(nombre):
    p = RAIZ / "donantes" / "lcr_seg" / f"{nombre}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return np.unpackbits(d["lcr"])[:int(np.prod(d["shape"]))].astype(bool) \
        .reshape(tuple(d["shape"]))


def limpia(m, enc):
    m1 = ndi.binary_closing(m, np.ones((3, 3, 3)), iterations=2) & enc
    m2 = ndi.binary_opening(m1, np.ones((3, 3, 3)), iterations=1) & enc
    lab, k = ndi.label(m2)
    if k == 0:
        return m2, (0, 0)
    t = np.bincount(lab.ravel())
    t[0] = 0
    return np.isin(lab, np.where(t >= MIN_COMP)[0]), (int(k), int((t >= MIN_COMP).sum()))


def fusiona(tis, par, nombre, T):
    lcr = carga_lcr(nombre)
    if lcr is None:
        return tis, par, {"fusion": "sin mascara para " + nombre}
    enc = np.isin(tis, (T.ENCEFALO, T.LCR))
    n = float(enc.sum())
    if n < 1000:
        return tis, par, {"fusion": "sin compartimento"}
    d = ndi.distance_transform_edt(enc)
    antes = ((tis == T.LCR).sum() / n, ((tis == T.LCR) & (d >= 12)).sum() / n)
    m, comp = limpia(lcr & enc, enc)
    tis2 = tis.copy()
    tis2[enc] = T.ENCEFALO
    tis2[m] = T.LCR
    par2 = par.copy()
    par2[m] = 0
    return tis2, par2, {
        "lcr_total": (round(antes[0], 4), round(m.sum() / n, 4)),
        "ventriculos": (round(antes[1], 4), round((m & (d >= 12)).sum() / n, 4)),
        "componentes": comp}


def carga_tejido(nombre):
    p = RAIZ / "donantes" / "tejido_seg" / f"{nombre}.npz"
    return np.load(p)["seg"] if p.exists() else None


def fusiona_tejido(tis, par, nombre, T):
    seg = carga_tejido(nombre)
    if seg is None:
        return None
    enc = np.isin(tis, (T.ENCEFALO, T.LCR))
    n = float(enc.sum())
    if n < 1000:
        return tis, par, {"fusion": "sin compartimento"}
    d = ndi.distance_transform_edt(enc)
    antes = ((tis == T.LCR).sum() / n, ((tis == T.LCR) & (d >= 12)).sum() / n)
    m, comp = limpia((seg == 1) & enc, enc)
    tis2 = tis.copy()
    tis2[enc] = T.ENCEFALO
    tis2[m] = T.LCR
    gb = np.where(seg == 2, T.GRIS, np.where(seg == 3, T.BLANCA, 0)).astype(par.dtype)
    hueco = gb == 0
    if hueco.any() and not hueco.all():
        ind = ndi.distance_transform_edt(hueco, return_distances=False, return_indices=True)
        gb = gb[tuple(ind)]
    par2 = par.copy()
    conserva = (par == T.CALCIO) | ((par == T.WMH) & (seg == 3))
    sel = enc & ~m & ~conserva
    par2[sel] = gb[sel]
    par2[m] = 0
    comp_b = lambda p: int(ndi.label((p == T.BLANCA) & enc)[1])
    return tis2, par2, {
        "mapa": "segmentador de CTA (gris, blanca y LCR)",
        "lcr_total": (round(antes[0], 4), round(m.sum() / n, 4)),
        "ventriculos": (round(antes[1], 4), round((m & (d >= 12)).sum() / n, 4)),
        "componentes": comp,
        "componentes_blanca": (comp_b(par), comp_b(par2)),
        "gris_sobre_blanca": (round(float((par[enc] == T.GRIS).sum() / max((par[enc] == T.BLANCA).sum(), 1)), 2),
                              round(float((par2[enc] == T.GRIS).sum() / max((par2[enc] == T.BLANCA).sum(), 1)), 2))}
