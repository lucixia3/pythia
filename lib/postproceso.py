"""Optional NCCT post-corrections; writes ncct_post.nii.gz."""
import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

RAIZ = Path(__file__).resolve().parent.parent
for _p in (RAIZ / "ncct_gen", RAIZ / "cta_gen"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import common_ncct as N
import tejidos as T

LCR_OBJETIVO = 8.0
PROF_MAX = 3.0
AIRE_HU = -1000.0

BANDA = 10
CORTES_FUERA = 1
MESETA = (26, 12)


def corrige_lcr(hu, tis, objetivo=LCR_OBJETIVO, prof=PROF_MAX):
    m = tis == T.LCR
    if m.sum() < 500:
        return hu, {"lcr_vox": 0}
    d = ndi.distance_transform_edt(m)
    interior = d >= prof
    if interior.sum() < 200:
        return hu, {"lcr_vox": int(m.sum()), "sin_interior": True}
    actual = float(np.median(hu[interior]))
    delta = objetivo - actual
    w = np.clip(d / prof, 0, 1)
    out = hu + delta * w * m
    return out, {"lcr_vox": int(m.sum()), "lcr_antes": round(actual, 1),
                 "delta": round(delta, 1),
                 "lcr_despues": round(float(np.median(out[interior])), 1)}


def nivela_cima(hu, tis, banda=BANDA, meseta=MESETA):
    enc = tis == T.ENCEFALO
    z = np.where(enc.any(axis=(0, 1)))[0]
    if not len(z):
        return hu, {"nivelado": 0}
    zt = int(z.max())
    lo, hi = zt - meseta[0], zt - meseta[1]
    ref = [np.median(hu[:, :, k][enc[:, :, k]]) for k in range(max(lo, 0), hi + 1)
           if enc[:, :, k].sum() > 300]
    if len(ref) < 4:
        return hu, {"nivelado": 0, "motivo": "meseta insuficiente"}
    base = float(np.median(ref))
    out = hu.copy()
    ajustes = []
    for k in range(zt - banda + 1, zt + 1):
        m = enc[:, :, k]
        if m.sum() < 300:
            continue
        d = base - float(np.median(hu[:, :, k][m]))
        out[:, :, k][m] += d
        ajustes.append(round(d, 2))
    return out, {"nivelado": len(ajustes), "meseta_hu": round(base, 1),
                 "ajustes": ajustes}


def recorta_cima(hu, tis, n=CORTES_FUERA, aire=AIRE_HU):
    enc = (tis == T.ENCEFALO) | (tis == T.LCR)
    z = np.where(enc.any(axis=(0, 1)))[0]
    if not len(z) or z.max() < hu.shape[2] - 1:
        return hu, {"recortado": 0, "motivo": "el cerebro no toca el techo"}
    out = hu.copy()
    out[:, :, -n:] = aire
    return out, {"recortado": int(n),
                 "encefalo_perdido_vox": int(enc[:, :, -n:].sum())}


def mide(hu, tis, par):
    def med(m, er=2):
        if m.sum() < 500:
            return float("nan")
        e = ndi.binary_erosion(m, np.ones((3, 3, 3)), iterations=er)
        return float(np.median(hu[e])) if e.sum() > 200 else float(np.median(hu[m]))
    return {"lcr": med(tis == T.LCR),
            "gris": med((tis == T.ENCEFALO) & (par == 1)),
            "blanca": med((tis == T.ENCEFALO) & (par == 2))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caso", required=True)
    ap.add_argument("--escribe", action="store_true")
    ap.add_argument("--sufijo", default="_post")
    a = ap.parse_args()

    import nibabel as nib
    d = Path(a.caso)
    S = np.load(d / "S.npz")
    img = nib.load(str(d / "ncct.nii.gz"))
    hu = np.asarray(img.dataobj, dtype=np.float32)
    tis, par = S["tis"], S["par"]

    print("antes: ", {k: round(v, 1) for k, v in mide(hu, tis, par).items()})
    hu2, i1 = corrige_lcr(hu, tis)
    hu2, i3 = nivela_cima(hu2, tis)
    hu2, i2 = recorta_cima(hu2, tis)
    print("  LCR:  ", i1)
    print("  cima: ", i3)
    print("  corte:", i2)
    print("despues:", {k: round(v, 1) for k, v in mide(hu2, tis, par).items()})
    print("referencia real (Sant Pau): lcr 8.0  gris 32.0  blanca 26.4")

    if a.escribe:
        out = d / f"ncct{a.sufijo}.nii.gz"
        nib.save(nib.Nifti1Image(hu2.astype(np.float32), img.affine), str(out))
        print(f"-> {out}")


if __name__ == "__main__":
    main()
