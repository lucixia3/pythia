import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(_R.REPO / "cta_gen"))
sys.path.insert(0, str(_R.REPO / "ncct_gen"))

import tejidos as T

CORPUS_NCCT = Path(str(_R.REPO / "ncct_gen/datos"))
DONANTES = Path(str(_R.REPO / "cta_gen/sem"))

FONDO, LCR, GRIS, BLANCA = 0, 1, 2, 3
NOMBRES = {FONDO: "fondo", LCR: "LCR", GRIS: "gris", BLANCA: "blanca"}


def a_4clases(tis, par):
    y = np.zeros(tis.shape, np.uint8)
    dentro = (tis == T.ENCEFALO) | (tis == T.LCR)
    y[dentro & (tis == T.LCR)] = LCR
    y[dentro & (tis == T.ENCEFALO) & (par == T.GRIS)] = GRIS
    y[dentro & (tis == T.ENCEFALO) & (par == T.BLANCA)] = BLANCA
    y[dentro & (tis == T.ENCEFALO) & (par == T.WMH)] = BLANCA
    y[dentro & (tis == T.ENCEFALO) & (par == T.CALCIO)] = GRIS
    y[dentro & (tis == T.ENCEFALO) & (y == FONDO)] = GRIS
    return y


def recuadro(y, margen=2):
    ix = np.argwhere(y > 0)
    if not len(ix):
        return None
    lo = np.maximum(ix.min(0) - margen, 0)
    hi = np.minimum(ix.max(0) + 1 + margen, y.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def a_rejilla(y, res):
    caja = recuadro(y)
    if caja is None:
        return None
    v = y[caja]
    z = [r / s for r, s in zip((res, res, res), v.shape)]
    return ndi.zoom(v, z, order=0, mode="nearest").astype(np.uint8)


def magnitudes(y):
    dentro = y > 0
    n = float(dentro.sum())
    if n < 100:
        return None
    lcr = y == LCR
    dist = ndi.distance_transform_edt(dentro)
    umbral = 12.0 * (dentro.shape[0] / 256.0) if dentro.ndim == 3 else 12.0
    return {"f_lcr": lcr.sum() / n,
            "f_vent": (lcr & (dist >= max(umbral, 2))).sum() / n,
            "f_gris": (y == GRIS).sum() / n,
            "f_blanca": (y == BLANCA).sum() / n,
            "comp_blanca": int(ndi.label(y == BLANCA)[1])}


def fuentes(parte):
    if parte == "parenquima":
        return sorted(glob.glob(str(CORPUS_NCCT / "*" / "*.npz")))
    return [f for f in sorted(glob.glob(str(DONANTES / "*" / "*.npz")))
            if "grafo" not in f]


def carga(f):
    d = np.load(f)
    if "tis" not in d.files:
        return None
    return a_4clases(d["tis"], d["par"])


def barrido(parte, resoluciones=(96, 80, 64, 48), n=12):
    fs = fuentes(parte)[:n]
    print(f"barrido sobre {len(fs)} muestras de '{parte}'\n")
    base = []
    for f in fs:
        y = carga(f)
        if y is not None:
            base.append((y, magnitudes(y)))
    print(f"{'rejilla':>8s} {'f_LCR':>8s} {'f_vent':>8s} {'f_gris':>8s} {'comp.blanca':>12s}")
    m0 = {k: np.median([b[1][k] for b in base]) for k in base[0][1]}
    print(f"{'nativa':>8s} {m0['f_lcr']:8.3f} {m0['f_vent']:8.3f} {m0['f_gris']:8.3f}"
          f" {m0['comp_blanca']:12.0f}")
    for r in resoluciones:
        ms = [magnitudes(a_rejilla(y, r)) for y, _ in base]
        ms = [m for m in ms if m]
        med = {k: np.median([m[k] for m in ms]) for k in ms[0]}
        d_lcr = (med["f_lcr"] - m0["f_lcr"]) / m0["f_lcr"] * 100
        d_v = (med["f_vent"] - m0["f_vent"]) / max(m0["f_vent"], 1e-9) * 100
        print(f"{r:8d} {med['f_lcr']:8.3f} {med['f_vent']:8.3f} {med['f_gris']:8.3f}"
              f" {med['comp_blanca']:12.0f}   ({d_lcr:+.0f} % LCR, {d_v:+.0f} % vent)")


def prepara(parte, res, salida):
    fs = fuentes(parte)
    print(f"{len(fs)} ficheros de '{parte}' -> rejilla {res}^3", flush=True)
    ys, meta = [], []
    for i, f in enumerate(fs, 1):
        y = carga(f)
        if y is None:
            continue
        g = a_rejilla(y, res)
        if g is None:
            continue
        ys.append(g)
        meta.append({"i": len(ys) - 1, "src": Path(f).stem,
                     "subset": Path(f).parent.name})
        if i % 25 == 0:
            print(f"  {i}/{len(fs)}", flush=True)
    Y = np.stack(ys)
    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(salida, y=Y)
    salida.with_name(salida.stem + "_meta.json").write_text(
        json.dumps({"parte": parte, "res": res, "n": len(ys), "clases": NOMBRES,
                    "muestras": meta}, indent=1), encoding="utf-8")
    print(f"\n{Y.shape} -> {salida}")
    rep = [magnitudes(y) for y in Y]
    for k in rep[0]:
        v = [r[k] for r in rep]
        print(f"  {k:12s} mediana {np.median(v):8.3f}  rango [{np.min(v):.3f}, {np.max(v):.3f}]")
    return Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parte", default="parenquima",
                    choices=("parenquima", "hueso", "vasos"))
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--barrido", action="store_true")
    a = ap.parse_args()
    if a.barrido:
        return barrido(a.parte)
    prepara(a.parte, a.res, RAIZ / "datos" / f"{a.parte}_{a.res}.npz")


if __name__ == "__main__":
    main()
