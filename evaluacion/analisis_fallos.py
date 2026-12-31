from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

RAIZ = Path(__file__).resolve().parents[1]
SG = RAIZ / "validacion_v28" / "segmenta_generados"


def grupo_arteria(a):
    if not a:
        return "sin oclusion"
    a = a.split("-", 1)[-1] if a[:2] in ("R-", "L-") else a
    return {"ICA-C1-C5": "ICA", "ICA-C6-C7": "ICA", "M1": "M1", "M2": "M2", "M3": "M2/M3", "A1A2": "ACA", "A3": "ACA",
            "P1P2": "PCA", "P3P4": "PCA", "BA": "vertebrobasilar", "VA": "vertebrobasilar"}.get(a, a)


def tamano(ml):
    return "< 10 ml" if ml < 10 else "10-30 ml" if ml < 30 else ">= 30 ml"


def estratos(filas, claves, medidas, binarias=()):
    out = {}
    for c in claves:
        g = defaultdict(list)
        for f in filas:
            g[f[c]].append(f)
        out[c] = {}
        for k, fs in sorted(g.items(), key=lambda x: str(x[0])):
            resto = [f for f in filas if f[c] != k]
            r = {"n": len(fs)}
            for m in medidas:
                x = [f[m] for f in fs if f.get(m) is not None]; y = [f[m] for f in resto if f.get(m) is not None]
                r[m] = float(np.mean(x)) if x else None
                if len(x) >= 3 and len(y) >= 3 and (np.ptp(x + y) > 0):
                    r[f"{m}_p_vs_resto"] = float(mannwhitneyu(x, y).pvalue)
            for m in binarias:
                x = [f[m] for f in fs if f.get(m) is not None]; y = [f[m] for f in resto if f.get(m) is not None]
                if x and y:
                    t = [[sum(x), len(x) - sum(x)], [sum(y), len(y) - sum(y)]]
                    r[m] = float(np.mean(x)); r[f"{m}_fisher_p"] = float(fisher_exact(t)[1])
            out[c][str(k)] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="*", default=["R100", "R100_s1", "R100_s2"])
    ap.add_argument("--out", default="validacion_v28/segmenta_generados/fallos.json")
    a = ap.parse_args()
    inf = json.loads((SG / "infarto.json").read_text(encoding="utf-8"))["modelos"]
    mods = [m for m in a.modelos if m in inf]
    vas = json.loads((SG / "vasos.json").read_text(encoding="utf-8"))["generados"] if (SG / "vasos.json").exists() else {}
    filas = []
    for caso in sorted(inf[mods[0]]["por_caso"]):
        info = json.loads((RAIZ / "casos_aprendida" / caso / "info.json").read_text(encoding="utf-8"))
        les = info.get("lesion") or {}
        art = (info.get("oclusion") or {}).get("arteria")
        f = {"caso": caso, "variante": info.get("variante"), "arteria": grupo_arteria(art),
             "lado": art[0] if art and art[:2] in ("R-", "L-") else "medio/ninguno"}
        pcs = [inf[m]["por_caso"][caso] for m in mods]
        if pcs[0]["ml_real"] > 0:
            f.update({"fase": pcs[0]["grado"], "tamano": tamano(pcs[0]["ml_real"]), "ml": pcs[0]["ml_real"],
                      "dice": float(np.mean([p["dice"] for p in pcs])),
                      "deteccion": float(np.mean([p["detectado"] for p in pcs])),
                      "deteccion_10": float(np.mean([p["detectado_10"] for p in pcs]))})
        f["fp_ml"] = float(np.mean([p["ml_fp"] for p in pcs]))
        v = vas.get(caso)
        if v:
            f["dice_arbol"] = v["dice_arbol"]; f["dice_cow"] = v["dice_cow_media"]
            o = v.get("ocluida")
            if o and o.get("frac_segmentada_vs_intacto") is not None:
                f["oclusion_vista"] = bool(o["frac_segmentada_vs_intacto"] < 0.5)
        filas.append(f)
    con = [f for f in filas if "dice" in f]
    res = {"modelos": mods, "n_casos": len(filas), "n_con_infarto": len(con),
           "infarto": estratos(con, ["fase", "arteria", "variante", "tamano", "lado"], ["dice", "deteccion", "deteccion_10"]),
           "vasos": estratos([f for f in filas if "dice_arbol" in f], ["arteria", "variante"], ["dice_arbol", "dice_cow"],
                             ["oclusion_vista"]),
           "por_caso": filas}
    out = RAIZ / a.out; out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for bloque in ("infarto", "vasos"):
        for c, d in res[bloque].items():
            print(f"== {bloque} / {c}")
            for k, r in d.items():
                print("  ", k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in r.items()})
    print("->", out)


if __name__ == "__main__":
    main()
