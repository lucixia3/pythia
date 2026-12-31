from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.ndimage as ndi
from scipy.stats import mannwhitneyu, wilcoxon

import valida_fidelidad as VF
import valida_v28b as V

RAIZ = Path(__file__).resolve().parents[1]
T = VF.T
ETAPAS = ("crudo", "aplanado", "final")


def medidas(hu, tis, par, les=None):
    enc = ndi.binary_erosion(tis == T.ENCEFALO, iterations=1)
    lcr = ndi.binary_erosion(tis == T.LCR, iterations=1)
    sano = enc if les is None else enc & ~les
    g, b = sano & (par == T.GRIS), sano & (par == T.BLANCA)
    r = {"gris": float(np.median(hu[g])), "blanca": float(np.median(hu[b])), "lcr": float(np.median(hu[lcr])),
         "de_blanca": float(np.std(hu[b]))}
    r["gris_menos_blanca"] = r["gris"] - r["blanca"]
    if les is not None and les.sum() >= 300:
        c = V.contraste_espejo(hu, tis, les)
        r["infarto_espejo"] = c[0] if c else None
    return r


def q(v):
    v = np.asarray([x for x in v if x is not None], float)
    return {"n": int(v.size), "mediana": float(np.median(v)), "p25": float(np.percentile(v, 25)),
            "p75": float(np.percentile(v, 75))} if v.size else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="validacion_v28/densidad_cruda")
    a = ap.parse_args()
    D = RAIZ / a.dir
    gen = {}
    for o in sorted(p.parent for p in D.glob("sint_*/final.nii.gz")):
        S = np.load(RAIZ / "casos_aprendida" / o.name / "S.npz")
        tp = np.load(o / "tejido_pintado.npz")
        les = S["les"] > 0
        gen[o.name] = {e: medidas(np.asarray(nib.load(str(o / f"{e}.nii.gz")).dataobj, np.float32), tp["tis"], tp["par"],
                                  les if les.any() else None) for e in ETAPAS}
        print(o.name, {e: round(gen[o.name][e]["gris_menos_blanca"], 2) for e in ETAPAS}, flush=True)
    real = []
    for f in sorted(VF.REAL_NCCT.glob("*.npz")):
        d = np.load(f)
        les = d["les"] > 0
        real.append(medidas(VF.CN.to_hu(d["img"].astype(np.float32)), d["tis"], d["par"], les if les.sum() >= 300 else None))
    claves = ["gris", "blanca", "lcr", "gris_menos_blanca", "de_blanca", "infarto_espejo"]
    res = {"n_generados": len(gen), "n_reales": len(real), "resumen": {}, "por_caso": gen}
    for k in claves:
        r = {e: q([g[e].get(k) for g in gen.values()]) for e in ETAPAS}
        r["real"] = q([x.get(k) for x in real])
        pares = [(g["crudo"].get(k), g["final"].get(k)) for g in gen.values()
                 if g["crudo"].get(k) is not None and g["final"].get(k) is not None]
        if pares:
            x, y = map(np.array, zip(*pares))
            r["wilcoxon_crudo_vs_final"] = float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0
        xr = [x.get(k) for x in real if x.get(k) is not None]; xc = [g["crudo"].get(k) for g in gen.values() if g["crudo"].get(k) is not None]
        if xr and xc:
            r["mannwhitney_crudo_vs_real"] = float(mannwhitneyu(xc, xr).pvalue)
        res["resumen"][k] = r
        print(k, json.dumps(r), flush=True)
    (D / "densidades.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("->", D / "densidades.json")


if __name__ == "__main__":
    main()
