from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.stats import wilcoxon, binomtest

import ablacion_grafo as AG

RAIZ = Path(__file__).resolve().parents[1]


def jac(p, y):
    return (len(p & y) / len(p | y)) if (p | y) else 1.0


def pareado(filas, clave):
    jg = np.array([jac(f["grafo"], f[clave]) for f in filas]); jt = np.array([jac(f["tabla"], f[clave]) for f in filas])
    eg = np.array([f["grafo"] == f[clave] for f in filas]); et = np.array([f["tabla"] == f[clave] for f in filas])
    b, c = int((eg & ~et).sum()), int((~eg & et).sum())
    return {"jaccard_grafo": float(jg.mean()), "jaccard_tabla": float(jt.mean()),
            "wilcoxon_p": float(wilcoxon(jg, jt).pvalue) if (jg != jt).any() else 1.0,
            "exacto_grafo": int(eg.sum()), "exacto_tabla": int(et.sum()),
            "mcnemar_p": float(binomtest(b, b + c).pvalue) if b + c else 1.0}


def resume(filas, ml_key, min_ml):
    F = []
    for f in filas:
        ml = f[ml_key]
        dentro = sum(ml.values())
        F.append({"grafo": f["grafo"], "tabla": f["tabla"],
                  "min_ml": {t for t, m in ml.items() if m >= min_ml},
                  "dominante": {max(ml, key=ml.get)} if dentro > 0 else set(),
                  "vol": f["vol_" + ml_key]})
    v = np.array([f["vol"] for f in F])
    return {"n": len(F),
            "volumen_ml": {"mediana": float(np.median(v)), "p25": float(np.percentile(v, 25)),
                           "p75": float(np.percentile(v, 75))},
            "grafo_vacio": sum(1 for f in F if not f["grafo"]), "tabla_vacia": sum(1 for f in F if not f["tabla"]),
            "definicion_min_ml": {"verdad_vacia": sum(1 for f in F if not f["min_ml"]),
                                  "ambos_vacios": sum(1 for f in F if not f["min_ml"] and not f["grafo"]),
                                  **pareado(F, "min_ml")},
            "definicion_dominante": {"sin_dominante": sum(1 for f in F if not f["dominante"]),
                                     **pareado(F, "dominante")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="validacion_v28/ablacion_grafo_v2")
    ap.add_argument("--min_ml", type=float, default=1.0)
    ap.add_argument("--atlas", default=None)
    a = ap.parse_args()
    out = RAIZ / a.out; out.mkdir(parents=True, exist_ok=True)
    atlas = np.asarray(nib.load(a.atlas or (Path(AG.TE.ATLAS_DIR) / "atlas_territories.nii.gz")).dataobj).astype(np.int16)
    ves, ref = AG.arbol_referencia()
    idx = json.loads((RAIZ / "donantes" / "santpau_cta" / "indice.json").read_text(encoding="utf-8"))
    filas = []
    for nhc, v in sorted(idx.items()):
        art, var = v.get("oclusion"), v.get("variante")
        if not art or not var or not v.get("usable", True):
            continue
        les_f = [p for c in ("CE", "LAA") for p in [AG.PHD / "lesion_mni" / c / f"{nhc}.nii.gz"] if p.exists()]
        if not les_f:
            continue
        lab = np.asarray(nib.load(les_f[0]).dataobj)
        if lab.shape != atlas.shape:
            continue
        g = AG.grafo(ves, var, art)
        if g is None:
            continue
        inf, les = lab == 1, lab > 0.5
        filas.append({"arteria": art, "variante": var, "grafo": set(g), "tabla": set(AG.tabla(art)),
                      "infarto": {int(t): float((inf & (atlas == t)).sum()) / 1000 for t in range(1, 11)},
                      "lesion": {int(t): float((les & (atlas == t)).sum()) / 1000 for t in range(1, 11)},
                      "vol_infarto": float(inf.sum()) / 1000, "vol_lesion": float(les.sum()) / 1000})
    res = {"arbol_referencia": ref, "min_ml": a.min_ml, "n_analizables": len(filas),
           "con_infarto": sum(1 for f in filas if f["vol_infarto"] > 0),
           "con_alguna_lesion": sum(1 for f in filas if f["vol_lesion"] > 0),
           "infarto_39": resume([f for f in filas if f["vol_infarto"] > 0], "infarto", a.min_ml),
           "infarto_todos": resume(filas, "infarto", a.min_ml),
           "lesion_76": resume([f for f in filas if f["vol_lesion"] > 0], "lesion", a.min_ml),
           "lesion_todos": resume(filas, "lesion", a.min_ml)}
    (out / "ablacion_grafo_v2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    por_caso = [{"caso": i + 1, "arteria": f["arteria"], "variante": f["variante"], "grafo": sorted(f["grafo"]),
                 "tabla": sorted(f["tabla"]), "infarto_ml": f["infarto"], "lesion_ml": f["lesion"]}
                for i, f in enumerate(filas)]
    (out / "por_caso.json").write_text(json.dumps(por_caso, indent=1), encoding="utf-8")
    print(f"analizables {len(filas)}; con infarto {res['con_infarto']}; con alguna lesion {res['con_alguna_lesion']}")
    for k in ("infarto_39", "infarto_todos", "lesion_76", "lesion_todos"):
        r = res[k]; m, d = r["definicion_min_ml"], r["definicion_dominante"]
        print(f"{k:14s} n={r['n']:3d} vol {r['volumen_ml']['mediana']:.1f} [{r['volumen_ml']['p25']:.1f}, {r['volumen_ml']['p75']:.1f}] ml"
              f" | grafo vacio {r['grafo_vacio']}"
              f" | >= {a.min_ml:g} ml: Jaccard grafo {m['jaccard_grafo']:.3f} tabla {m['jaccard_tabla']:.3f} p {m['wilcoxon_p']:.3g};"
              f" exacto {m['exacto_grafo']}/{m['exacto_tabla']} p {m['mcnemar_p']:.3g}; verdad vacia {m['verdad_vacia']}"
              f" | dominante: grafo {d['jaccard_grafo']:.3f} tabla {d['jaccard_tabla']:.3f} p {d['wilcoxon_p']:.3g};"
              f" exacto {d['exacto_grafo']}/{d['exacto_tabla']}; sin dominante {d['sin_dominante']}")


if __name__ == "__main__":
    main()
