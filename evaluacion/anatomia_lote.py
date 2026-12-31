import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R
import argparse
import glob
import json
from pathlib import Path

import numpy as np

import compara_mapas as CM

RAIZ = Path(__file__).resolve().parents[1]
MEMO = Path(str(_R.REPO / "figuras/aprendida/memorization_learned_46.json"))


def q(v):
    v = np.asarray(v, float)
    return {"mediana": float(np.median(v)), "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75)),
            "sd": float(v.std()), "n": int(v.size)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="*", default=["casos_aprendida/sint_*"])
    ap.add_argument("--out", default="validacion_v28/lote_aprendida/anatomia_46.json")
    a = ap.parse_args()
    reales = sorted(glob.glob(str(_R.REPO / "ncct_gen/datos/*/*.npz")))
    gens = sorted({Path(p) for g in a.gen for p in glob.glob(str(RAIZ / g)) if Path(p, "S.npz").exists()})
    R = [CM.perfil(*(lambda d: (d["tis"], d["par"]))(np.load(f))) for f in reales]
    G, arb = [], []
    for d in gens:
        z = np.load(d / "S.npz")
        G.append(CM.perfil(z["tis"], z["par"])); arb.append(CM.arbol(z["ves_intacto"]))
    m = json.loads(MEMO.read_text(encoding="utf-8"))
    dr = m["real_real"]["dice_publica"][:len(reales)]
    dg = [c["dice_publica"] for c in m["por_caso"]]
    p95 = m["resumen"]["dice_publica"]["real_real_p95"]
    res = {"n_real": len(reales), "n_gen": len(gens), "p95_publica": p95,
           "real": {k: q([x[k] for x in R]) for k in ("f_lcr", "f_vent", "f_gris", "comp_blanca", "intra_ml")},
           "gen": {k: q([x[k] for x in G]) for k in ("f_lcr", "f_vent", "f_gris", "comp_blanca", "intra_ml")}}
    res["real"]["dice_max"] = q(dr); res["gen"]["dice_max"] = q(dg)
    res["real"]["sobre_p95_pct"] = float(100 * np.mean(np.array(dr) > p95))
    res["gen"]["sobre_p95_pct"] = float(100 * np.mean(np.array(dg) > p95))
    res["gen"]["arbol_un_componente_pct"] = float(100 * np.mean([x["componentes"] == 1 for x in arb]))
    out = RAIZ / a.out; out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k in ("f_lcr", "f_vent", "f_gris", "comp_blanca", "intra_ml", "dice_max"):
        r, g = res["real"][k], res["gen"][k]
        print(f"{k:12s} real {r['mediana']:.4f} [{r['p25']:.4f}, {r['p75']:.4f}] sd {r['sd']:.3f}   "
              f"gen {g['mediana']:.4f} [{g['p25']:.4f}, {g['p75']:.4f}] sd {g['sd']:.3f}")
    print("sobre p95", res["real"]["sobre_p95_pct"], res["gen"]["sobre_p95_pct"], "arbol 1 comp", res["gen"]["arbol_un_componente_pct"])
    print("->", out)


if __name__ == "__main__":
    main()
