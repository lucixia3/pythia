"""Measurement tool: compares generated NCCT statistics against a corpus."""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

RAIZ = Path(__file__).resolve().parent.parent
for _p in (RAIZ / "ncct_gen", RAIZ / "cta_gen"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import common_ncct as N
import tejidos as T

CORPUS = Path(os.environ.get("PYTHIA_CORPUS", RAIZ / "datos"))
GRIS, BLANCA = 1, 2


def magnitudes(hu, tis, par, les):
    enc = (tis == T.ENCEFALO) & ~les
    g, b = enc & (par == GRIS), enc & (par == BLANCA)
    if g.sum() < 5000 or b.sum() < 5000:
        return None
    out = {"gris_blanca": float(np.median(hu[g]) - np.median(hu[b])),
           "hu_gris": float(np.median(hu[g])),
           "hu_blanca": float(np.median(hu[b])),
           "hu_lcr": float(np.median(hu[(tis == T.LCR)])) if (tis == T.LCR).sum() > 1000
           else float("nan")}

    out["ruido"] = float(np.std(hu[b]))

    ix = np.argwhere(b)
    c = ix.mean(0).astype(int)
    sl = tuple(slice(max(v - 24, 0), v + 24) for v in c)
    sub, msub = hu[sl], b[sl]
    if msub.sum() > 2000:
        res = sub - ndi.gaussian_filter(sub, 1.0)
        out["grano"] = float(np.std(res[msub]))
        a, bb = res[:-1][msub[:-1] & msub[1:]], res[1:][msub[:-1] & msub[1:]]
        out["autocorr"] = float(np.corrcoef(a, bb)[0, 1]) if len(a) > 500 else float("nan")
    else:
        out["grano"] = out["autocorr"] = float("nan")
    return out


def resume(ms, etq):
    ks = ("gris_blanca", "hu_gris", "hu_blanca", "hu_lcr", "ruido", "grano", "autocorr")
    v = {k: np.array([m[k] for m in ms if m and not np.isnan(m.get(k, np.nan))])
         for k in ks}
    print(f"{etq:26s}" + "".join(
        f"{np.median(v[k]):>10.2f}" if len(v[k]) else f"{'-':>10s}" for k in ks))
    return {k: (float(np.median(v[k])) if len(v[k]) else float("nan")) for k in ks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="*", default=[])
    ap.add_argument("--n_real", type=int, default=30)
    a = ap.parse_args()

    cab = ("gris-blan", "HU gris", "HU blan", "HU LCR", "ruido", "grano", "autocorr")
    print(f"{'':26s}" + "".join(f"{c:>10s}" for c in cab))

    reales = []
    for f in sorted(glob.glob(str(CORPUS / "*" / "*.npz")))[:a.n_real]:
        d = np.load(f)
        m = magnitudes(N.to_hu(d["img"].astype(np.float32)), d["tis"], d["par"],
                       d["les"] > 0)
        if m:
            reales.append(m)
    r = resume(reales, f"REAL Sant Pau (n={len(reales)})")

    gens = []
    for g in a.gen:
        import nibabel as nib
        S = np.load(f"{g}/S.npz")
        hu = np.asarray(nib.load(f"{g}/ncct.nii.gz").dataobj, dtype=np.float32)
        m = magnitudes(hu, S["tis"], S["par"], S["les"] > 0)
        if m:
            gens.append(m)
    if gens:
        s = resume(gens, f"SINTETICO (n={len(gens)})")
        print()
        for k in r:
            if not np.isnan(r[k]) and not np.isnan(s[k]) and abs(r[k]) > 1e-6:
                print(f"  {k:12s} sintetico / real = {s[k]/r[k]:5.2f}")


if __name__ == "__main__":
    main()
