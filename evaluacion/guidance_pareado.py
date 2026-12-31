from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.stats import wilcoxon

RAIZ = Path(__file__).resolve().parents[1]
for p in (RAIZ, RAIZ / "cta_gen", RAIZ / "ncct_gen", RAIZ / "lib", RAIZ / "synthetic_anatomy"):
    sys.path.insert(0, str(p))
from valida_lote import er2
import tejidos as T


def contraste(cta, S):
    return float(np.median(cta[S["ves"] > 0]) - np.median(cta[er2(S["tis"] == T.ENCEFALO)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="*", default=["casos_*/sint_*"])
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--guidance", type=float, nargs="*", default=[1.3, 1.0])
    ap.add_argument("--real", type=float, default=None, help="contraste real; por defecto de lote.json")
    ap.add_argument("--out", default="validacion_v28/lote_param/guidance")
    a = ap.parse_args()
    out = RAIZ / a.out; out.mkdir(parents=True, exist_ok=True)
    gens = sorted({p for g in a.gen for p in RAIZ.glob(g) if (p / "cta.nii.gz").exists()})
    gens = [g for g in gens if json.loads((g / "info.json").read_text(encoding="utf-8")).get("oclusion")][:a.n]
    import genera
    import pinta
    redes = None
    res = json.loads((out / "guidance.json").read_text(encoding="utf-8")) if (out / "guidance.json").exists() else {}
    for g in gens:
        info = json.loads((g / "info.json").read_text(encoding="utf-8"))
        S = dict(np.load(g / "S.npz"))
        r = res.setdefault(g.name, {})
        r[str(float(info.get("guidance_cta", 1.1)))] = contraste(
            np.asarray(nib.load(g / "cta.nii.gz").dataobj, np.float32), S)
        for gg in a.guidance:
            if str(gg) in r:
                continue
            redes = redes or pinta.carga_redes()
            pinta.CTA["steps"] = int(info.get("pasos", 25))
            cta, _ = pinta.pinta_cta(S, info["seed"], redes["cta"], guidance=gg)
            nib.save(nib.Nifti1Image(cta.astype(np.float32), S["affine"]), str(out / f"{g.name}_g{gg}.nii.gz"))
            r[str(gg)] = contraste(cta, S)
            print(g.name, gg, round(r[str(gg)], 1), flush=True)
            (out / "guidance.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    real = a.real
    if real is None:
        lj = RAIZ / Path(a.out).parent / "lote.json"
        real = json.loads(lj.read_text(encoding="utf-8"))["medianas"]["real"]["contraste_vaso_encefalo"]
    gs = sorted({float(k) for v in res.values() for k in v})
    tabla = {}
    for gg in gs:
        v = [res[c][str(gg)] for c in res if str(gg) in res[c]]
        tabla[str(gg)] = {"mediana": float(np.median(v)), "p25": float(np.percentile(v, 25)),
                          "p75": float(np.percentile(v, 75)), "por_caso": v}
    med = [tabla[str(gg)]["mediana"] for gg in gs]
    cruce = float(np.interp(real, med, gs)) if min(med) <= real <= max(med) else None
    pares = {}
    for x, y in ((1.0, 1.1), (1.1, 1.3), (1.0, 1.3)):
        cs = [c for c in res if str(x) in res[c] and str(y) in res[c]]
        if len(cs) >= 5:
            pares[f"{x}_vs_{y}"] = float(wilcoxon([res[c][str(x)] for c in cs], [res[c][str(y)] for c in cs]).pvalue)
    vaso = {}
    for c in res:
        g = next(x for x in gens if x.name == c)
        S = np.load(g / "S.npz"); m = S["ves"] > 0
        for gg in gs:
            f = g / "cta.nii.gz" if abs(gg - 1.1) < 1e-6 else out / f"{c}_g{gg}.nii.gz"
            if f.exists():
                v = np.asarray(nib.load(f).dataobj, np.float32)[m]
                vaso.setdefault(str(gg), []).append((float(np.median(v)), float(np.percentile(v, 95))))
    for gg, l in vaso.items():
        tabla[gg]["vaso_p50"] = float(np.median([a for a, _ in l]))
        tabla[gg]["vaso_p95"] = float(np.median([b for _, b in l]))
    resumen = {"casos": list(res), "real": real, "por_guidance": tabla, "cruce_con_real": cruce,
               "wilcoxon_pareado": pares,
               "mascara": "vaso: ves>0; encefalo: tis==ENCEFALO erosion 2 (3x3x3)"}
    (out / "resumen.json").write_text(json.dumps(resumen, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in resumen.items() if k != "por_guidance"} |
                     {"por_escala": {k: {q: round(v[q], 1) for q in ("mediana", "vaso_p50", "vaso_p95") if q in v}
                                     for k, v in tabla.items()}}, indent=1))


if __name__ == "__main__":
    main()
