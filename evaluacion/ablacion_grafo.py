from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.stats import wilcoxon, binomtest

RAIZ = Path(__file__).resolve().parents[1]
for p in (RAIZ / "cta_gen", RAIZ / "ncct_gen"):
    sys.path.insert(0, str(p))
sys.path.insert(0, str(_R.REPO / "lesion2ncct_bundle"))
import cow_edit as E
import territorios as TE
from run_case import OCC_TERR

PHD = Path(str(_R.DATOS / "registro"))
TABLA_NOMBRE = {"M1": "M1", "M2": "M2", "ICA-C6-C7": "ICA", "ICA-C1-C5": "ICA",
                "A1A2": "A1", "P1P2": "P1"}


def tabla(arteria):
    if arteria == "BA":
        return set(OCC_TERR["BA"][0])
    if arteria.endswith("-VA"):
        return set(OCC_TERR["V4"][0])
    lado, seg = arteria.split("-", 1)
    k = f"{TABLA_NOMBRE[seg]}-{lado}"
    return set(OCC_TERR[k][0]) if k in OCC_TERR else set()


def arbol_referencia():
    need = set(E.C.OCCLUDABLE) | {"Acom", "R-Pcom", "L-Pcom", "R-M3", "L-M3", "R-A3", "L-A3"}
    need = [n for n in need if n in E.V]
    mejor = None
    for f in sorted(glob.glob(str(RAIZ / "donantes" / "cta" / "*.npz"))):
        ves = np.load(f)["ves"]
        k = sum(E.present(ves, n) for n in need)
        if mejor is None or k > mejor[0]:
            mejor = (k, ves, Path(f).stem, [n for n in need if not E.present(ves, n)])
    print(f"arbol de referencia {mejor[2]}: {mejor[0]}/{len(need)} segmentos; faltan {mejor[3]}")
    return mejor[1], mejor[2]


def grafo(ves, variante, arteria, frac=0.5, seed=0):
    v2, _ = E.apply_variant(ves, variante)
    try:
        _, _, info = E.occlude(v2, arteria, frac=frac, rng=np.random.default_rng(seed), variante=variante)
    except ValueError:
        return None
    vol = TE.territorios(info.get("apagados", []), arteria, frac,
                         distal_muerto=not info.get("distal_retrogrado", False))
    return set(vol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="validacion_v28/ablacion_grafo")
    ap.add_argument("--min_ml", type=float, default=1.0)
    a = ap.parse_args()
    out = RAIZ / a.out; out.mkdir(parents=True, exist_ok=True)
    atlas = np.asarray(nib.load(Path(TE.ATLAS_DIR) / "atlas_territories.nii.gz").dataobj).astype(np.int16)
    ves, ref = arbol_referencia()
    print("arbol de referencia:", ref)
    idx = json.loads((RAIZ / "donantes" / "santpau_cta" / "indice.json").read_text(encoding="utf-8"))
    filas = []
    for nhc, v in sorted(idx.items()):
        art, var = v.get("oclusion"), v.get("variante")
        if not art or not var or not v.get("usable", True):
            continue
        les_f = [p for c in ("CE", "LAA") for p in [PHD / "lesion_mni" / c / f"{nhc}.nii.gz"] if p.exists()]
        if not les_f:
            continue
        les = np.asarray(nib.load(les_f[0]).dataobj) > 0.5
        if les.shape != atlas.shape:
            continue
        ml = {int(t): float((les & (atlas == t)).sum()) / 1000 for t in range(1, 11)}
        verdad = {t for t, m in ml.items() if m >= a.min_ml}
        g = grafo(ves, var, art)
        if g is None:
            continue
        t = tabla(art)
        jac = lambda p: (len(p & verdad) / len(p | verdad)) if (p | verdad) else 1.0
        filas.append({"nhc": nhc, "arteria": art, "variante": var, "les_ml": float(les.sum()) / 1000,
                      "verdad": sorted(verdad), "grafo": sorted(g), "tabla": sorted(t),
                      "jac_grafo": jac(g), "jac_tabla": jac(t),
                      "exacto_grafo": g == verdad, "exacto_tabla": t == verdad,
                      "ml_territorio": ml})
    n = len(filas)
    jg = np.array([f["jac_grafo"] for f in filas]); jt = np.array([f["jac_tabla"] for f in filas])
    eg = np.array([f["exacto_grafo"] for f in filas]); et = np.array([f["exacto_tabla"] for f in filas])
    b, c = int((eg & ~et).sum()), int((~eg & et).sum())
    res = {"n": n, "min_ml": a.min_ml, "arbol_referencia": ref,
           "jaccard": {"grafo": float(jg.mean()), "tabla": float(jt.mean()),
                       "wilcoxon_p": float(wilcoxon(jg, jt).pvalue) if (jg != jt).any() else 1.0},
           "exacto": {"grafo": int(eg.sum()), "tabla": int(et.sum()), "solo_grafo": b, "solo_tabla": c,
                      "mcnemar_p": float(binomtest(b, b + c).pvalue) if b + c else 1.0}}
    por = {}
    for tname, tid in [(TE.NOMBRE[k], k) for k in range(1, 11)]:
        y = np.array([tid in f["verdad"] for f in filas])
        d = {}
        for m in ("grafo", "tabla"):
            p = np.array([tid in f[m] for f in filas])
            d[m] = {"sens": float((p & y).sum() / max(y.sum(), 1)), "esp": float((~p & ~y).sum() / max((~y).sum(), 1))}
        por[tname] = {"n_verdad": int(y.sum()), **d}
    res["por_territorio"] = por
    dif = [f for f in filas if set(f["grafo"]) != set(f["tabla"])]
    res["difieren"] = {"n": len(dif),
                       "jac_grafo": float(np.mean([f["jac_grafo"] for f in dif])) if dif else None,
                       "jac_tabla": float(np.mean([f["jac_tabla"] for f in dif])) if dif else None}
    res["por_caso"] = filas
    (out / "ablacion_grafo.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "por_caso"}, indent=1))


if __name__ == "__main__":
    main()
