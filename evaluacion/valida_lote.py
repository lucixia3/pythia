from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import scipy.ndimage as ndi
from scipy.stats import spearmanr

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
import valida_v28b as V
import tejidos as T
import common as CC
import common_ncct as CN

EST = np.ones((3, 3, 3), bool)


def er2(m):
    return ndi.binary_erosion(m, EST, iterations=2)


def q(v):
    v = np.asarray([x for x in v if x == x], float)
    return {"n": int(v.size), "mediana": float(np.median(v)), "p25": float(np.percentile(v, 25)),
            "p75": float(np.percentile(v, 75))} if v.size else {"n": 0}


def composicion(gens):
    inf = [json.loads((g / "info.json").read_text(encoding="utf-8")) for g in gens]
    ocl = [i.get("oclusion") or {} for i in inf]
    les = [np.load(g / "S.npz")["les"].max() for g in gens]
    return {"n_casos": len(gens),
            "variante": dict(collections.Counter(i.get("variante") for i in inf)),
            "variante_aplicada": int(sum(1 for i in inf if i.get("variante") == "CoW completo"
                                         or i.get("variante_ops"))),
            "arteria": dict(collections.Counter(o.get("arteria") for o in ocl)),
            "fase_pedida": dict(collections.Counter(int((i.get("lesion") or {}).get("fase", 0) or 0)
                                                    if isinstance((i.get("lesion") or {}).get("fase"), int)
                                                    else str((i.get("lesion") or {}).get("fase")) for i in inf)),
            "fase_en_mapa": dict(collections.Counter(int(x) for x in les)),
            "sin_infarto": int(sum(1 for x in les if x == 0))}


def densidad(gens):
    from postproceso import mide
    f = {}
    for g in gens:
        S = np.load(g / "S.npz")
        t, p = V.tis_ncct(g, S)
        f[g.name] = mide(np.asarray(nib.load(g / "ncct.nii.gz").dataobj, np.float32), t, p)
    return {k: q([v[k] for v in f.values()]) for k in ("lcr", "gris", "blanca")} | {"por_caso": f}


def medianas(gens, n_real=None):
    rng = np.random.default_rng(0)
    def mues(v, n=200_000):
        return rng.choice(v, min(v.size, n), replace=False) if v.size else v
    G = collections.defaultdict(list); R = collections.defaultdict(list)
    for g in gens:
        S = np.load(g / "S.npz")
        tn, _ = V.tis_ncct(g, S)
        nc = np.asarray(nib.load(g / "ncct.nii.gz").dataobj, np.float32)
        ct = np.asarray(nib.load(g / "cta.nii.gz").dataobj, np.float32)
        G["ncct_encefalo"].append(mues(nc[er2(tn == T.ENCEFALO)])); G["ncct_lcr"].append(mues(nc[er2(tn == T.LCR)]))
        G["cta_encefalo"].append(mues(ct[er2(S["tis"] == T.ENCEFALO)])); G["cta_lcr"].append(mues(ct[er2(S["tis"] == T.LCR)]))
        G["cta_vaso"].append(mues(ct[S["ves"] > 0]))
    for f in sorted(V.NCCT_DIRS[0].glob("*.npz"))[:n_real]:
        d = np.load(f); hu = CN.to_hu(d["img"].astype(np.float32))
        R["ncct_encefalo"].append(mues(hu[er2(d["tis"] == T.ENCEFALO)])); R["ncct_lcr"].append(mues(hu[er2(d["tis"] == T.LCR)]))
    for ds in ("isles", "topaneu", "topcow"):
        for f in sorted((V.SEM / ds).glob("*.npz")):
            pf = V.REAL_CTA / ds / f.name
            if not pf.exists():
                continue
            s = np.load(f); hu = CC.to_hu(np.load(pf)["img"].astype(np.float32))
            R["cta_encefalo"].append(mues(hu[er2(s["tis"] == T.ENCEFALO)]))
            R["cta_lcr"].append(mues(hu[er2(s["tis"] == T.LCR)]))
            R["cta_vaso"].append(mues(hu[s["ves"] > 0]))
    def st(D):
        o = {k: float(np.median(np.concatenate(v))) for k, v in D.items() if v}
        if "cta_vaso" in D:
            V_ = np.concatenate(D["cta_vaso"])
            o["cta_vaso_p50"] = float(np.median(V_)); o["cta_vaso_p95"] = float(np.percentile(V_, 95))
            o["contraste_vaso_encefalo"] = o["cta_vaso_p50"] - o["cta_encefalo"]
            o.pop("cta_vaso", None)
        return o
    return {"mascara": "tis==ENCEFALO / tis==LCR, erosion 2 voxeles (3x3x3); NCCT con el tis que vio el NCCT",
            "gen": st(G), "real": st(R)}


def infarto(gens):
    r = V.bloque_infarto(gens)
    f = r["por_caso"]
    if len(f) > 2:
        rho, p = spearmanr([x["fase"] for x in f], [x["contraste"] for x in f])
        r["spearman"] = {"rho": float(rho), "p": float(p)}
    ok, n = map(int, r["clase_medida_igual_a_pedida"].split("/"))
    r["pct_en_clase_pedida"] = 100.0 * ok / max(n, 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="*", default=["casos_*/sint_*"])
    ap.add_argument("--out", default="validacion_v28/lote_param")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    out = RAIZ / a.out; out.mkdir(parents=True, exist_ok=True)
    gens = sorted({p for g in a.gen for p in RAIZ.glob(g) if (p / "ncct.nii.gz").exists()})
    gens = V.gens_unicos(gens)
    print(f"{len(gens)} casos", flush=True)
    f = out / "lote.json"
    res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    bloques = []
    if a.cpu:
        bloques += [("composicion", lambda: composicion(gens)), ("densidad", lambda: densidad(gens)),
                    ("medianas", lambda: medianas(gens)), ("consist", lambda: V.bloque_consist(gens)),
                    ("infarto", lambda: infarto(gens))]
    if a.gpu:
        bloques += [("divers", lambda: V.bloque_divers(gens, "cuda"))]
    for nombre, fn in bloques:
        print(f"== {nombre}", flush=True)
        res[nombre] = fn()
        f.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    if a.gpu:
        print("== fidelidad", flush=True)
        subprocess.run([sys.executable, str(RAIZ / "valida_fidelidad.py"), "--gen", *[str(g) for g in gens],
                        "--out", str(out / "fid"), "--bootstrap", "1000"], check=True, cwd=RAIZ)
    print(f"-> {f}")


if __name__ == "__main__":
    main()
