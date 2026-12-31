from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

import valida_fidelidad as VF
import tejidos as T
from figuras_v28 import seleccion

RAIZ = Path(__file__).resolve().parents[1]
VENT = {"ncct": VF.CN.HU_WINDOW, "cta": (0.0, 500.0)}


def cortes_gen(d, m, n_sl):
    vols, tis, _ = VF.carga_gen(d)
    return VF.cortes_axiales(vols[m], tis, n_sl, VENT[m])


def cortes_real(m, n_real, n_sl):
    fs = sorted(glob.glob(str(VF.REAL_NCCT / "*.npz"))) if m == "ncct" else \
        sorted(glob.glob(str(VF.REAL_CTA / "isles" / "*.npz"))) + sorted(glob.glob(str(VF.REAL_CTA / "top*" / "*.npz")))
    fn = VF.carga_real_ncct if m == "ncct" else VF.carga_real_cta
    out = []
    for f in fs[:n_real]:
        hu, tis, ves = fn(f)
        if tis is None:
            tis = np.where(ndi.binary_dilation(ves > 0, iterations=12), T.ENCEFALO, 0)
        out.append(VF.cortes_axiales(hu, tis, n_sl, VENT[m]))
    return out


def resume(v):
    v = np.asarray(v, float)
    return {"media": float(v.mean()), "p2.5": float(np.percentile(v, 2.5)), "p97.5": float(np.percentile(v, 97.5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="validacion_v28/param/fid_mismo_n.json")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--rep", type=int, default=200)
    ap.add_argument("--n_real", type=int, default=80)
    ap.add_argument("--slices", type=int, default=24)
    ap.add_argument("--a", nargs="*", default=None, help="conjunto fijo (por defecto casos_param)")
    ap.add_argument("--b", nargs="*", default=None, help="conjunto a submuestrear (por defecto una semilla por caso de casos/)")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    net = VF.Inception("cuda")
    if a.b:
        mapa = sorted({p.parent for g in a.b for p in RAIZ.glob(g + "/ncct.nii.gz")})
    else:
        mapa = [d for _, (d, _) in sorted(seleccion().items())]
    if a.a:
        param = sorted({p.parent for g in a.a for p in RAIZ.glob(g + "/ncct.nii.gz")})
    else:
        param = sorted(p.parent for p in (RAIZ / "casos_param").glob("sint_*/ncct.nii.gz"))
    res = {"n": a.n, "rep": a.rep, "n_mapa": len(mapa), "n_param": len(param)}
    for m in ("ncct", "cta"):
        fr_vol = [net.feats(c) for c in cortes_real(m, a.n_real, a.slices)]
        fm_vol = [net.feats(cortes_gen(d, m, a.slices)) for d in mapa]
        fp_vol = [net.feats(cortes_gen(d, m, a.slices)) for d in param]
        FR = np.concatenate(fr_vol)
        fp = np.concatenate(fp_vol)
        r = {"param": {"FID": VF.fid(FR, fp), "KID": VF.kid(FR, fp, size=min(len(fp), 300))[0]}}
        fm, km, frr, krr = [], [], [], []
        for _ in range(a.rep):
            idx = rng.choice(len(fm_vol), a.n, replace=False)
            g = np.concatenate([fm_vol[i] for i in idx])
            fm.append(VF.fid(FR, g)); km.append(VF.kid(FR, g, size=min(len(g), 300))[0])
            p = rng.permutation(len(fr_vol))
            A = np.concatenate([fr_vol[i] for i in p[:a.n]]); B = np.concatenate([fr_vol[i] for i in p[a.n:]])
            frr.append(VF.fid(B, A)); krr.append(VF.kid(B, A, size=min(len(A), 300))[0])
        r["mapa"] = {"FID": resume(fm), "KID": resume(km)}
        r["real_real"] = {"FID": resume(frr), "KID": resume(krr)}
        r["param"]["percentil_en_mapa_FID"] = float((np.array(fm) < r["param"]["FID"]).mean() * 100)
        res[m] = r
        print(m, json.dumps(r, indent=1), flush=True)
    out = RAIZ / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
