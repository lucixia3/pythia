from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.ndimage as ndi
from scipy.stats import binomtest, wilcoxon

RAIZ = Path(__file__).resolve().parents[1]
NN = Path(str(_R.DATOS / "nnunet_util"))
CACHE = RAIZ / "validacion_v28" / "utilidad_estadistica" / "por_caso"
EST = np.ones((3, 3, 3), bool)


def nombres(base, sufijos=("", "_s1", "_s2")):
    return [base + s for s in sufijos]


BRAZOS = {
    "25": {"sin": nombres("R25") + nombres("R25b") + nombres("R25c"),
           "con": nombres("R25Sa46") + nombres("R25bSa46") + nombres("R25cSa46")},
    "100": {"sin": nombres("R100"), "con": nombres("R100Sa46")},
}
SOLO = nombres("Sa46")


def metricas(g, q, ml):
    inter = (g & q).sum()
    r = {"ml_real": float(g.sum() * ml), "ml_fp": float((q & ~g).sum() * ml)}
    s = g.sum() + q.sum()
    r["dice"] = float(2 * inter / s) if s else 1.0
    lq, nq = ndi.label(q, EST)
    toca = set(np.unique(lq[g & q])) - {0}
    r["comp_pred"] = int(nq); r["comp_fp"] = int(nq - len(toca))
    if g.any():
        r["detectado"] = bool(inter > 0); r["detectado_10"] = bool(inter / g.sum() >= 0.10)
        lg, ng = ndi.label(g, EST)
        tam = ndi.sum(np.ones_like(lg), lg, range(1, ng + 1)) if ng else []
        ok = [i + 1 for i, t in enumerate(tam) if t >= 10]
        r["lesiones"] = len(ok)
        r["lesiones_detectadas"] = int(sum((q[lg == i]).any() for i in ok))
    return r


def por_caso(modelo, test):
    f = CACHE / f"{modelo}__{test}.json"
    pd = NN / "pred" / modelo / test
    labs = sorted((NN / "test" / test / "lab").glob("*.nii.gz"))
    if not pd.exists() or not all((pd / x.name).exists() for x in labs):
        return None
    if f.exists():
        return json.loads(f.read_text())
    out = {}
    for x in labs:
        im = nib.load(str(x))
        g = np.asarray(im.dataobj) > 0
        q = np.asarray(nib.load(str(pd / x.name)).dataobj) > 0
        out[x.name[:-7]] = metricas(g, q, float(np.prod(im.header.get_zooms()[:3])) / 1000)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    print("  medido", modelo, test, flush=True)
    return out


def tabla_brazo(runs, ks):
    m = {}
    for c in ("dice", "ml_fp", "detectado", "detectado_10", "comp_fp"):
        m[c] = np.array([[float(r[k].get(c, np.nan)) if r[k].get(c) is not None else np.nan for k in ks] for r in runs])
    m["sens_lesion"] = np.array([[r[k]["lesiones_detectadas"] / r[k]["lesiones"] if r[k].get("lesiones") else np.nan
                                  for k in ks] for r in runs])
    return m


def resumen(m, les):
    f = lambda v: float(np.nanmean(v))
    return {"dice_media": f([np.mean(x[les]) for x in m["dice"]]),
            "deteccion": f([np.mean(x[les]) for x in m["detectado"]]),
            "deteccion_10": f([np.mean(x[les]) for x in m["detectado_10"]]),
            "sens_lesion": f([np.nanmean(x[les]) for x in m["sens_lesion"]]),
            "fp_mediana_ml": f([np.median(x) for x in m["ml_fp"]]),
            "comp_fp_media": f([np.mean(x) for x in m["comp_fp"]]),
            "por_modelo_dice": [float(np.mean(x[les])) for x in m["dice"]],
            "por_modelo_fp": [float(np.median(x)) for x in m["ml_fp"]]}


def boot(x, y, fn, B, rng):
    n = len(x); d = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        d.append(fn(y[i]) - fn(x[i]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def wil(x, y):
    return float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0


def compara(sin, con, nsin, ncon, ks, B, rng):
    les = np.array([sin[0][k]["ml_real"] > 0 for k in ks])
    ms, mc = tabla_brazo(sin, ks), tabla_brazo(con, ks)
    r = {"n_pacientes": len(ks), "n_con_lesion": int(les.sum()), "modelos_sin": nsin, "modelos_con": ncon,
         "sin": resumen(ms, les), "con": resumen(mc, les)}
    pm = lambda m, c: np.nanmean(m[c], 0)
    xd, yd = pm(ms, "dice")[les], pm(mc, "dice")[les]
    xf, yf = pm(ms, "ml_fp"), pm(mc, "ml_fp")
    xt, yt = pm(ms, "detectado")[les], pm(mc, "detectado")[les]
    xt10, yt10 = pm(ms, "detectado_10")[les], pm(mc, "detectado_10")[les]
    xl, yl = pm(ms, "sens_lesion")[les], pm(mc, "sens_lesion")[les]
    r["wilcoxon"] = {"dice": wil(xd, yd), "fp": wil(xf, yf), "deteccion": wil(xt, yt), "deteccion_10": wil(xt10, yt10),
                     "sens_lesion": wil(xl, yl)}
    r["ic95_dif_con_menos_sin"] = {"dice_media": boot(xd, yd, np.mean, B, rng), "deteccion": boot(xt, yt, np.mean, B, rng),
                                   "deteccion_10": boot(xt10, yt10, np.mean, B, rng),
                                   "sens_lesion": boot(xl, yl, np.nanmean, B, rng),
                                   "fp_mediana_ml": boot(xf, yf, np.median, B, rng)}
    r["dif_puntual"] = {"dice_media": float(yd.mean() - xd.mean()), "deteccion": float(yt.mean() - xt.mean()),
                        "deteccion_10": float(yt10.mean() - xt10.mean()), "sens_lesion": float(np.nanmean(yl) - np.nanmean(xl)),
                        "fp_mediana_ml": float(np.median(yf) - np.median(xf))}
    mcn = []
    for a, b, na, nb in zip(sin, con, nsin, ncon):
        fila = {"sin": na, "con": nb}
        for c in ("detectado", "detectado_10"):
            u = np.array([a[k][c] for k in ks if a[k]["ml_real"] > 0]); v = np.array([b[k][c] for k in ks if b[k]["ml_real"] > 0])
            n01, n10 = int((~u & v).sum()), int((u & ~v).sum())
            fila[c] = {"solo_con": n01, "solo_sin": n10,
                       "p_exacta": float(binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0}
        mcn.append(fila)
    r["mcnemar_por_pareja"] = mcn
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="validacion_v28/utilidad_estadistica/utilidad.json")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cal = set("aisd_" + c for c in json.loads((RAIZ / "validacion_v28" / "aisd_calibracion_23.json").read_text())["casos"])
    res = {"aisd_quitados_calibracion": len(cal), "comparaciones": {}, "solo_generados": {}}
    for test in ("isles", "aisd"):
        datos = {}
        for nm in sorted({n for b in BRAZOS.values() for v in b.values() for n in v} | set(SOLO)):
            d = por_caso(nm, test)
            if d is not None:
                datos[nm] = d
        variantes = {"isles": [("isles", None)], "aisd": [("aisd", None), ("aisd_sin_calibracion", cal)]}[test]
        for etiqueta, quita in variantes:
            for nivel, br in BRAZOS.items():
                pares = [(s, c) for s, c in zip(br["sin"], br["con"]) if s in datos and c in datos]
                if not pares:
                    continue
                ks = sorted(k for k in datos[pares[0][0]] if not (quita and k in quita))
                r = compara([datos[s] for s, _ in pares], [datos[c] for _, c in pares],
                            [s for s, _ in pares], [c for _, c in pares], ks, a.boot, rng)
                res["comparaciones"][f"{etiqueta}/{nivel}"] = r
                print(etiqueta, nivel, json.dumps({k: r[k] for k in ("modelos_con", "wilcoxon", "dif_puntual", "ic95_dif_con_menos_sin")}), flush=True)
            sol = [nm for nm in SOLO if nm in datos]
            if sol:
                ks = sorted(k for k in datos[sol[0]] if not (quita and k in quita))
                les = np.array([datos[sol[0]][k]["ml_real"] > 0 for k in ks])
                res["solo_generados"][etiqueta] = {"modelos": sol, **resumen(tabla_brazo([datos[s] for s in sol], ks), les)}
    res["bonferroni"] = {"pruebas": 8, "umbral": 0.05 / 8,
                         "primarias": {f"{t}/{n}/{c}": res["comparaciones"].get(f"{t}/{n}", {}).get("wilcoxon", {}).get(c)
                                       for t in ("isles", "aisd_sin_calibracion") for n in ("25", "100") for c in ("dice", "fp")}}
    out = RAIZ / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
