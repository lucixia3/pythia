import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "lib"))

AISD = Path(str(_R.DATOS / "AISD"))
FONDO, LCR, GRIS, BLANCA = 0, 1, 2, 3

CORPUS_P50_HU = 25.0
VENTANA = 80.0
HUESO_8BIT = 250


def _volumen(z, zm, caso):
    ns = sorted(n for n in z.namelist()
                if n.endswith(".png") and f"/{caso}/" in n)
    if not ns:
        return None, None
    img = np.stack([np.array(Image.open(io.BytesIO(z.read(n)))) for n in ns], -1)
    les = np.zeros_like(img)
    for k, n in enumerate(ns):
        m = n.replace("image/", "mask/")
        try:
            les[..., k] = np.array(Image.open(io.BytesIO(zm.read(m))))
        except KeyError:
            pass
    return img, (les > 0)


def intracraneal(img):
    hueso = img >= HUESO_8BIT
    dentro = np.zeros(img.shape, bool)
    for k in range(img.shape[2]):
        h = ndi.binary_closing(hueso[..., k], np.ones((7, 7)))
        relleno = ndi.binary_fill_holes(h)
        interior = relleno & ~h
        interior = ndi.binary_opening(interior, np.ones((5, 5)))
        lab, n = ndi.label(interior)
        if n:
            tam = np.bincount(lab.ravel())
            tam[0] = 0
            interior = lab == tam.argmax()
        dentro[..., k] = interior & (img[..., k] > 5)
    lab, n = ndi.label(dentro)
    if n:
        tam = np.bincount(lab.ravel())
        tam[0] = 0
        dentro = lab == tam.argmax()
    return dentro


def a_escala_corpus(img, dentro):
    v = img[dentro].astype(np.float32)
    if v.size < 1000:
        return None
    pico = float(np.median(v))
    if pico <= 1:
        return None
    return img.astype(np.float32) * (CORPUS_P50_HU / pico)


def clasifica(hu, dentro, lesion):
    y = np.zeros(hu.shape, np.uint8)
    sano = dentro & ~lesion
    v = hu[sano]
    if v.size < 1000:
        return None
    thr_lcr = 0.62 * CORPUS_P50_HU
    lcr = dentro & (hu < thr_lcr)
    lcr = ndi.binary_opening(lcr, np.ones((2, 2, 2)))
    resto = dentro & ~lcr
    if resto.sum() < 1000:
        return None
    corte = float(np.median(hu[resto & ~lesion])) if (resto & ~lesion).sum() > 500 \
        else float(np.median(hu[resto]))
    y[resto] = np.where(hu[resto] >= corte, GRIS, BLANCA)
    y[lcr] = LCR
    if lesion.any():
        falta = lesion & dentro
        if falta.any():
            _, ind = ndi.distance_transform_edt(falta, return_indices=True)
            y[falta] = y[tuple(i[falta] for i in ind)]
    return y


def _a_isotropa(vol, dentro, res, orden):
    ix = np.argwhere(dentro)
    lo = np.maximum(ix.min(0) - 2, 0)
    hi = np.minimum(ix.max(0) + 3, dentro.shape)
    caja = tuple(slice(a, b) for a, b in zip(lo, hi))
    v = vol[caja]
    zoom = [res / s for s in v.shape]
    return ndi.zoom(v, zoom, order=orden, mode="nearest")


def deriva(z, zm, caso, res=64):
    img, les = _volumen(z, zm, caso)
    if img is None or img.shape[2] < 12:
        return None
    dentro = intracraneal(img)
    if dentro.sum() < 20_000:
        return None
    img_i = _a_isotropa(img.astype(np.float32), dentro, res, 1)
    den_i = _a_isotropa(dentro.astype(np.uint8), dentro, res, 0) > 0
    les_i = _a_isotropa((les & dentro).astype(np.uint8), dentro, res, 0) > 0
    if den_i.sum() < 2000:
        return None
    hu = a_escala_corpus(img_i, den_i)
    if hu is None:
        return None
    return clasifica(hu, den_i, les_i)


def magnitudes(y):
    from prep import magnitudes as m
    return m(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--barrido", action="store_true")
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()

    from prep import a_rejilla
    z = zipfile.ZipFile(AISD / "image.zip")
    zm = zipfile.ZipFile(AISD / "mask.zip")
    casos = sorted({n.split("/")[1] for n in z.namelist() if n.endswith(".png")})
    if a.barrido:
        casos = casos[::max(len(casos) // 6, 1)][:6]
    elif a.n:
        casos = casos[:a.n]
    print(f"{len(casos)} casos de AISD", flush=True)

    ys, meta, malos = [], [], []
    for i, c in enumerate(casos, 1):
        y = deriva(z, zm, c, a.res)
        if y is None:
            malos.append(c)
            continue
        m = magnitudes(y)
        if a.barrido:
            print(f"  {c}  LCR {m['f_lcr']:5.1%}  vent {m['f_vent']:5.1%}  "
                  f"gris {m['f_gris']:5.1%}  comp.blanca {m['comp_blanca']:4d}")
            continue
        ys.append(y)
        meta.append({"i": len(ys) - 1, "src": c, "subset": "aisd"})
        if i % 25 == 0:
            print(f"  {i}/{len(casos)}  ({len(malos)} descartados)", flush=True)

    if a.barrido:
        print("\ncorpus NCCT de referencia: LCR 19.7%  vent 10.9%  gris 47.5%")
        return

    Y = np.stack(ys)
    out = RAIZ / "datos" / f"aisd_{a.res}.npz"
    np.savez_compressed(out, y=Y)
    out.with_name(out.stem + "_meta.json").write_text(
        json.dumps({"parte": "parenquima", "fuente": "AISD", "res": a.res,
                    "n": len(ys), "descartados": malos, "muestras": meta},
                   indent=1), encoding="utf-8")
    print(f"\n{Y.shape} -> {out}   ({len(malos)} descartados)")
    rep = [magnitudes(y) for y in Y]
    for k in rep[0]:
        v = [r[k] for r in rep]
        print(f"  {k:12s} mediana {np.median(v):8.3f}  rango [{np.min(v):.3f}, {np.max(v):.3f}]")


if __name__ == "__main__":
    main()
