from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import nibabel as nib

import valida_fidelidad as VF
import valida_v28b as V
from valida_ncc_intracerebral import cortes_enc
from valida_memorizacion import VENTANA

RAIZ = Path(__file__).resolve().parents[1]


def gen(d, m, n_sl):
    S = np.load(d / "S.npz")
    hu = np.asarray(nib.load(d / f"{m}.nii.gz").dataobj, np.float32)
    tis = V.tis_ncct(d, S)[0] if m == "ncct" else S["tis"]
    return [(c * 255).astype(np.float32) for c in cortes_enc(hu, tis, n_sl, VENTANA[m])]


def real(m, n_sl):
    fs = sorted(glob.glob(str(VF.REAL_NCCT / "*.npz"))) if m == "ncct" else sorted(glob.glob(str(VF.REAL_CTA / "isles" / "*.npz")))
    fn = VF.carga_real_ncct if m == "ncct" else VF.carga_real_cta
    out = []
    for f in fs:
        hu, tis, _ = fn(f)
        if tis is not None:
            out.append([(c * 255).astype(np.float32) for c in cortes_enc(hu, tis, n_sl, VENTANA[m])])
    return out


def resume(v):
    v = np.asarray(v, float)
    return {"media": float(v.mean()), "p2.5": float(np.percentile(v, 2.5)), "p97.5": float(np.percentile(v, 97.5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="*", default=["casos_aprendida/sint_*"])
    ap.add_argument("--b", nargs="*", default=["casos_param/sint_*", "casos_util/sint_*"])
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--rep", type=int, default=100)
    ap.add_argument("--slices", type=int, default=24)
    ap.add_argument("--out", default="validacion_v28/lote_aprendida/fid_cerebro.json")
    ap.add_argument("--mods", nargs="*", default=["ncct", "cta"])
    ap.add_argument("--sub_a", action="store_true",
                    help="submuestrea tambien --a a --n casos en cada repeticion (grupos de distinto tamano)")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    net = VF.Inception("cuda")
    A = sorted({p.parent for g in a.a for p in RAIZ.glob(g + "/ncct.nii.gz")})
    B = sorted({p.parent for g in a.b for p in RAIZ.glob(g + "/ncct.nii.gz")})
    res = {"n": a.n, "rep": a.rep, "mascara": "tis==ENCEFALO erosion 2; fuera = media del encefalo del corte"}
    for m in a.mods:
        fr = [net.feats(c) for c in real(m, a.slices) if c]
        fa = np.concatenate([net.feats(gen(d, m, a.slices)) for d in A])
        fb = [net.feats(gen(d, m, a.slices)) for d in B]
        FR = np.concatenate(fr)
        r = {"aprendida": {"FID": VF.fid(FR, fa), "KID": VF.kid(FR, fa, size=min(len(fa), 300))[0]}}
        fp, kp, frr, krr, fsa, ksa = [], [], [], [], [], []
        fa_vol = [net.feats(gen(d, m, a.slices)) for d in A] if a.sub_a else None
        for _ in range(a.rep):
            if a.sub_a:
                ga = np.concatenate([fa_vol[i] for i in rng.choice(len(fa_vol), a.n, replace=False)])
                fsa.append(VF.fid(FR, ga)); ksa.append(VF.kid(FR, ga, size=min(len(ga), 300))[0])
            g = np.concatenate([fb[i] for i in rng.choice(len(fb), a.n, replace=False)])
            fp.append(VF.fid(FR, g)); kp.append(VF.kid(FR, g, size=min(len(g), 300))[0])
            p = rng.permutation(len(fr))
            X = np.concatenate([fr[i] for i in p[:a.n]]); Y = np.concatenate([fr[i] for i in p[a.n:]])
            frr.append(VF.fid(Y, X)); krr.append(VF.kid(Y, X, size=min(len(X), 300))[0])
        r["parametrica"] = {"FID": resume(fp), "KID": resume(kp)}
        if a.sub_a:
            r["aprendida_submuestreada"] = {"FID": resume(fsa), "KID": resume(ksa)}
        r["real_real"] = {"FID": resume(frr), "KID": resume(krr)}
        r["aprendida"]["percentil_en_parametrica_FID"] = float((np.array(fp) < r["aprendida"]["FID"]).mean() * 100)
        res[m] = r
        print(m, json.dumps(r), flush=True)
    out = RAIZ / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
