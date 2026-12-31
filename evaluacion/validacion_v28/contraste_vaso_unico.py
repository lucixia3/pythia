from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))
import rutas as _R

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import scipy.ndimage as ndi

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "cta_gen"))
import common as CC
import tejidos as T

PREP = Path(str(_R.REPO / "cta_gen/prep"))
SEM = Path(str(_R.REPO / "cta_gen/sem"))
MAX_ENC = 300_000
MIN_VOX = 50
rng = np.random.default_rng(0)


def mide(hu, ves, tis):
    v0 = ves > 0
    v1 = ndi.binary_erosion(v0)
    e = hu[ndi.binary_erosion(tis == T.ENCEFALO)]
    if e.size > MAX_ENC:
        e = rng.choice(e, MAX_ENC, replace=False)
    return hu[v0], hu[v1], e


def resume(filas):
    def pv(k):
        d = np.array([np.median(f[k]) - np.median(f[2]) for f in filas if f[k].size >= MIN_VOX and f[2].size])
        return {"n_vol": int(d.size), "mediana": float(np.median(d)), "p25": float(np.percentile(d, 25)),
                "p75": float(np.percentile(d, 75))}
    V0, V1, E = (np.concatenate([f[k] for f in filas]) for k in (0, 1, 2))
    enc = float(np.median(E))
    return {"n_vol": len(filas),
            "encefalo_er1": enc,
            "vaso_sin_erosion": {"mediana": float(np.median(V0)), "n_vox": int(V0.size),
                                 "contraste": float(np.median(V0)) - enc, "por_volumen": pv(0)},
            "vaso_er1": {"mediana": float(np.median(V1)), "n_vox": int(V1.size),
                         "contraste": float(np.median(V1)) - enc, "por_volumen": pv(1),
                         "fraccion_que_queda": float(V1.size / max(V0.size, 1))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lotes", nargs="*", default=["aprendida=casos_aprendida/sint_*",
                                                    "parametrica=casos_util/sint_*,casos_param/sint_*"])
    ap.add_argument("--out", default="validacion_v28/contraste_vaso_unico.json")
    a = ap.parse_args()
    res = {"mascaras": "vaso: ves>0 sin erosion / erosion 1 (6-conexo); encefalo: tis==ENCEFALO erosion 1 (6-conexo)",
           "real": {}, "gen": {}}
    todos, pol = [], []
    for ds in ("isles", "topaneu", "topcow"):
        filas = []
        for f in sorted((SEM / ds).glob("*.npz")):
            pf = PREP / ds / f.name
            if not pf.exists():
                continue
            s, p = np.load(f), np.load(pf)
            hu = CC.to_hu(p["img"].astype(np.float32))
            filas.append(mide(hu, s["ves"], s["tis"]))
            if ds == "isles":
                pol.append(mide(hu, p["ves"], s["tis"]))
        res["real"][ds] = resume(filas); todos += filas
        print(ds, json.dumps(res["real"][ds]), flush=True)
    res["real"]["los_209"] = resume(todos)
    res["real"]["isles_poligono_prep"] = resume(pol)
    for k in ("los_209", "isles_poligono_prep"):
        print(k, json.dumps(res["real"][k]), flush=True)
    for lote in a.lotes:
        nombre, globs = lote.split("=")
        gens = sorted({d.parent for g in globs.split(",") for d in RAIZ.glob(g + "/cta.nii.gz")})
        filas = []
        for g in gens:
            S = np.load(g / "S.npz")
            filas.append(mide(np.asarray(nib.load(g / "cta.nii.gz").dataobj, np.float32), S["ves"], S["tis"]))
        res["gen"][nombre] = resume(filas)
        print(nombre, json.dumps(res["gen"][nombre]), flush=True)
    out = RAIZ / a.out
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
