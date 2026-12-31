from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R
import argparse, glob, json, sys, zipfile
from pathlib import Path
import numpy as np
RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ / "cta_gen"), str(_R.REPO / "lib"), str(_R.REPO / "ncct_gen")]
import tejidos as T
import common_ncct as N
import prep_aisd as A
import infarto_real as IR


def corpus():
    intra, par = [], []
    for f in sorted(glob.glob(str(_R.REPO / "ncct_gen/datos/train/*.npz"))):
        d = np.load(f); hu = N.to_hu(d["img"].astype(np.float32)); tis = d["tis"]
        enc = tis == T.ENCEFALO
        intra.append(float(np.median(hu[enc | (tis == T.LCR) | (d["les"] > 0)])))
        par.append(float(np.median(hu[enc])))
    q = lambda v: {"mediana": float(np.median(v)), "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75)), "n": len(v)}
    return q(intra), q(par)


def mide_aisd(p50, n):
    A.CORPUS_P50_HU = p50; IR.LCR_THR = 0.62 * p50; IR.HUESO_HU = 2.5 * p50
    z = zipfile.ZipFile(A.AISD / "image.zip"); zm = zipfile.ZipFile(A.AISD / "mask.zip")
    casos = sorted({x.split("/")[1] for x in z.namelist() if x.count("/") >= 2 and x.endswith(".png")})[:n]
    vals, malos = [], 0
    for c in casos:
        try:
            img, les = A._volumen(z, zm, c)
            if img is None or les is None or les.sum() < 200:
                malos += 1; continue
            dentro = A.intracraneal(img)
            hu = A.a_escala_corpus(img, dentro)
            r = IR.mide(hu, dentro, les > 0) if hu is not None else None
            if r is None:
                malos += 1; continue
            vals.append(r[0])
        except Exception:
            malos += 1
    v = np.array(vals)
    return {"diana_HU": p50, "casos_leidos": len(casos), "medidos": len(v), "descartados": malos,
            "mediana": float(np.median(v)), "p25": float(np.percentile(v, 25)), "p10": float(np.percentile(v, 10)),
            "p75": float(np.percentile(v, 75)), "media": float(v.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--out", default="validacion_v28/revision/aisd_referencia.json")
    a = ap.parse_args()
    intra, par = corpus()
    print("corpus intracraneal", intra, "\ncorpus parenquima", par, flush=True)
    res = {"corpus_intracraneal": intra, "corpus_parenquima": par,
           "aisd_diana_recalculada": mide_aisd(intra["mediana"], a.n),
           "aisd_diana_25": mide_aisd(25.0, a.n)}
    print(json.dumps(res, indent=1))
    out = RAIZ / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
