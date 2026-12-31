from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
for p in ("synthetic_anatomy", "cta_gen", "lib", "ncct_gen"):
    sys.path.insert(0, str(RAIZ / p))
OUT = RAIZ / "validacion_v28" / "calibra_infarto"
REJILLA = {2: (1.0, 1.4), 3: (1.4, 1.8)}
OBJETIVO = {2: -1.75, 3: -3.25, 4: -5.0}
G_ACTUAL = {1: 1.4, 2: 1.8, 3: 2.4, 4: 2.8}


CASOS = RAIZ / "casos_aprendida"


def casos(n):
    out = []
    for d in sorted(CASOS.glob("sint_*")):
        S = np.load(d / "S.npz")
        if (d / "img.npz").exists() and S["les"].max() > 0:
            out.append(d)
    return out[:n]


def pinta(a):
    import pinta as P
    import valida_v28b as V
    OUT.mkdir(parents=True, exist_ok=True)
    fj = OUT / "puntos.json"
    puntos = json.loads(fj.read_text(encoding="utf-8")) if fj.exists() else []
    hechos = {(p["caso"], p["fase"], p["g"]) for p in puntos}
    redes = P.carga_redes()
    P.NCCT["steps"] = 25
    for d in casos(a.n):
        S, info = P.carga(d)
        cta = np.load(d / "img.npz")["cta"].astype(np.float32)
        tis = V.tis_ncct(d, S)[0]
        for f, gs in REJILLA.items():
            for g in gs:
                if (d.name, f, g) in hechos:
                    continue
                S2 = dict(S, les=np.where(S["les"] > 0, f, 0).astype(S["les"].dtype))
                t0 = time.time()
                hu, redes["ncct"], _ = P.pinta_ncct(S2, cta, int(info["seed"]), redes.get("ncct"), guidance=g)
                r = V.contraste_espejo(hu, tis, S["les"] > 0)
                p = {"caso": d.name, "fase": f, "g": g, "contraste": None if r is None else r[0],
                     "min": round((time.time() - t0) / 60, 1)}
                puntos.append(p)
                fj.write_text(json.dumps(puntos, indent=1), encoding="utf-8")
                print(p, flush=True)


def ajusta(a):
    puntos = [p for p in json.loads((OUT / "puntos.json").read_text(encoding="utf-8")) if p["contraste"] is not None]
    lote = {"infarto": {"por_caso": []}} if a.sin_lote else         json.loads((RAIZ / "validacion_v28" / "lote_aprendida" / "lote.json").read_text(encoding="utf-8"))
    for c in lote["infarto"]["por_caso"]:
        puntos.append({"caso": c["caso"], "fase": c["fase"], "g": G_ACTUAL[c["fase"]], "contraste": c["contraste"],
                       "origen": "lote"})
    res = {"objetivo": OBJETIVO, "g_actual": G_ACTUAL, "fases": {}}
    nuevo = dict(G_ACTUAL)
    for f in (2, 3, 4):
        P = [p for p in puntos if p["fase"] == f]
        cs = sorted({p["caso"] for p in P})
        if len({p["g"] for p in P}) < 2:
            res["fases"][f] = {"nota": "una sola g: sin pendiente", "n": len(P),
                               "mediana": float(np.median([p["contraste"] for p in P])) if P else None}
            continue
        X = np.zeros((len(P), len(cs) + 1)); y = np.array([p["contraste"] for p in P])
        for i, p in enumerate(P):
            X[i, cs.index(p["caso"])] = 1; X[i, -1] = p["g"]
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        b, a_med = beta[-1], float(np.median(beta[:-1]))
        g_obj = float(np.clip((OBJETIVO[f] - a_med) / b, 0.5, 3.5)) if b < 0 else G_ACTUAL[f]
        nuevo[f] = round(g_obj, 2)
        res["fases"][f] = {"pendiente_HU_por_g": float(b), "intercepto_mediano": a_med, "g": nuevo[f],
                           "n_puntos": len(P), "n_casos": len(cs),
                           "por_g": {str(g): float(np.median([p["contraste"] for p in P if p["g"] == g]))
                                     for g in sorted({p["g"] for p in P})}}
    nuevo[1] = round(max(0.5, nuevo[2] - (G_ACTUAL[2] - G_ACTUAL[1])), 2)
    res["guidance"] = {str(k): v for k, v in sorted(nuevo.items())}
    (OUT / "guidance.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    print(",".join(str(nuevo[k]) for k in (1, 2, 3, 4)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=("pinta", "ajusta"))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--casos", default="casos_aprendida")
    ap.add_argument("--out", default=None, help="carpeta de puntos.json y guidance.json (validacion_v28/calibra_infarto)")
    ap.add_argument("--rejilla", default=None, help='p. ej. "2:1.0,1.6;3:1.6,2.4" (fase:g,g;...)')
    ap.add_argument("--sin_lote", action="store_true")
    a = ap.parse_args()
    CASOS = RAIZ / a.casos
    if a.out:
        OUT = RAIZ / a.out
    if a.rejilla:
        REJILLA = {int(f): tuple(float(g) for g in gs.split(",")) for f, gs in
                   (t.split(":") for t in a.rejilla.split(";"))}
    pinta(a) if a.modo == "pinta" else ajusta(a)
