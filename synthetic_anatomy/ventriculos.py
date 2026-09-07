"""Ventricle shape model used by cabeza.py."""
import os
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

MODELOS = Path(os.environ.get(
    "PYTHIA_MODELOS", Path(__file__).resolve().parent.parent / "modelos"))
MODELO = MODELOS / "02_parenquima"
MODELO_LDM = MODELOS / "10_anatomia"
LCR4 = 1
PROF_VOX_64 = 12.0 * 64 / 256

_red = None


def _carga():
    global _red
    if _red is not None:
        return _red
    import torch
    try:
        sys.path.insert(0, str(MODELO_LDM))
        import ventriculos_ldm as VL
        _red = (None, VL, VL.epoca(), "ldm2")
        return _red
    except Exception as ex:
        print(f"  ventriculos: LDM2 no disponible ({ex!r:.80}), "
              f"se usa 02_parenquima", flush=True)
    sys.path.insert(0, str(MODELO))
    import train_par as TP
    ck = torch.load(MODELO / "ckpt" / "par_last.pt", map_location=TP.DEV,
                    weights_only=False)
    net = TP.red().to(TP.DEV)
    net.load_state_dict(ck["model"])
    net.eval()
    _red = (net, TP, int(ck["epoch"]) + 1, "02")
    return _red


def _profundo(y):
    dentro = y > 0
    if dentro.sum() < 1000:
        return np.zeros_like(dentro)
    dist = ndi.distance_transform_edt(dentro)
    return (y == LCR4) & (dist >= PROF_VOX_64)


def _a_compartimento(m64, intra):
    ix = np.argwhere(intra)
    lo, hi = ix.min(0), ix.max(0) + 1
    caja = tuple(slice(a, b) for a, b in zip(lo, hi))
    forma = tuple(b - a for a, b in zip(lo, hi))
    z = [f / s for f, s in zip(forma, m64.shape)]
    g = ndi.zoom(m64.astype(np.uint8), z, order=0, mode="nearest") > 0
    rec = tuple(slice(0, min(a, b)) for a, b in zip(g.shape, forma))
    out = np.zeros(intra.shape, bool)
    sub = np.zeros(forma, bool)
    sub[rec] = g[rec]
    out[caja] = sub
    return out & intra


def _ajusta_volumen(m, intra, objetivo, tol=0.02):
    if not m.any() or objetivo <= 0:
        return m
    fuera = ndi.distance_transform_edt(~m)
    dentro_d = ndi.distance_transform_edt(m)
    sd = fuera - dentro_d
    lo, hi = -12.0, 24.0
    mejor = m
    for _ in range(24):
        t = 0.5 * (lo + hi)
        cand = (sd <= t) & intra
        v = float(cand.sum())
        mejor = cand
        if abs(v - objetivo) <= tol * objetivo:
            break
        if v < objetivo:
            lo = t
        else:
            hi = t
    return mejor


def genera(seed, shape, intra, objetivo=None, pasos=100):
    import torch
    net, TP, epoca, backend = _carga()
    with torch.no_grad():
        if backend == "ldm2":
            y = TP.muestrea(1, pasos=pasos, semilla=int(seed))[0]
        else:
            y = TP.muestrea(net, 1, pasos=pasos, semilla=int(seed))[0]
    m = _profundo(y)
    if not m.any():
        return np.zeros(shape, bool), {"epoca": epoca, "backend": backend,
                                       "vacio": True}
    v = _a_compartimento(m, intra)
    info = {"epoca_modelo": epoca, "backend": backend, "vox_modelo": int(v.sum())}

    lab, n = ndi.label(v)
    if n > 2:
        tam = np.bincount(lab.ravel())
        tam[0] = 0
        guardar = np.argsort(tam)[-2:]
        v = np.isin(lab, guardar[tam[guardar] > 0])
        info["componentes_descartadas"] = int(n - 2)

    if objetivo:
        v = _ajusta_volumen(v, intra, objetivo)
        info["vox_ajustado"] = int(v.sum())
        info["objetivo"] = int(objetivo)
        info["alcanzado"] = round(v.sum() / max(objetivo, 1), 3)
    return v, info
