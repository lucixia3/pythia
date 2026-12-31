from __future__ import annotations

import argparse
import glob
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.ndimage as ndi

import valida_fidelidad as VF

RAIZ = Path(__file__).resolve().parents[1]
T, C = VF.T, VF.CN
CLASES = ("aire", "blandas", "hueso", "lcr", "gris", "blanca", "wmh", "calcio", "infarto")


def clases(sem, tis, par, les):
    k = np.zeros(sem.shape, np.uint8)
    k[tis == T.EXTRA] = 1
    k[(tis == T.NONE) & (sem != 0)] = 1
    k[sem == 2] = 2
    k[tis == T.LCR] = 3
    enc = tis == T.ENCEFALO
    for v, c in ((1, 4), (2, 5), (3, 6), (4, 7)):
        k[enc & (par == v)] = c
    k[enc & (par == 0)] = 5
    k[enc & (les > 0)] = 8
    return k


def estadistica(n=40):
    acc = {c: [] for c in range(len(CLASES))}
    rng = np.random.default_rng(0)
    for f in sorted(glob.glob(str(VF.REAL_NCCT / "*.npz")))[:n]:
        d = np.load(f)
        hu = C.to_hu(d["img"].astype(np.float32))
        k = clases(d["sem"], d["tis"], d["par"], d["les"])
        for c in acc:
            m = ndi.binary_erosion(k == c) if c not in (7, 8) else (k == c)
            v = hu[m]
            if v.size:
                acc[c].append(rng.choice(v, min(v.size, 50_000), replace=False))
    est = {}
    for c, vs in acc.items():
        v = np.concatenate(vs) if vs else np.array([0.0])
        est[c] = (float(np.median(v)), float(np.std(v)))
    est[0] = (-1000.0, 5.0)
    if est[6][1] == 0:
        est[6] = est[5]
    if est[7][1] == 0:
        est[7] = (80.0, 1.0)
    return est


def pinta(S, est, rng):
    k = clases(S["sem"], S["tis"], S["par"], S["les"])
    mu = np.vectorize(lambda c: est[c][0], otypes=[np.float32])(k)
    sd = np.vectorize(lambda c: est[c][1], otypes=[np.float32])(k)
    mu = ndi.gaussian_filter(mu, 0.7)
    r = ndi.gaussian_filter(rng.standard_normal(k.shape).astype(np.float32), 1.0)
    r /= r.std()
    return (mu + r * sd).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="casos_aprendida/sint_*")
    ap.add_argument("--out", default="validacion_v28/baseline_intensidad")
    a = ap.parse_args()
    out = RAIZ / a.out; out.mkdir(parents=True, exist_ok=True)
    est = estadistica()
    (out / "estadistica.json").write_text(json.dumps({CLASES[c]: v for c, v in est.items()}, indent=1),
                                          encoding="utf-8")
    print({CLASES[c]: (round(v[0], 1), round(v[1], 1)) for c, v in est.items()}, flush=True)
    for d in sorted(RAIZ.glob(a.gen)):
        if not (d / "S.npz").exists():
            continue
        dst = out / d.name
        if (dst / "ncct.nii.gz").exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        S = np.load(d / "S.npz")
        seed = int(json.loads((d / "info.json").read_text(encoding="utf-8"))["seed"])
        img = pinta(S, est, np.random.default_rng(seed))
        nib.save(nib.Nifti1Image(img, S["affine"]), str(dst / "ncct.nii.gz"))
        shutil.copy(d / "S.npz", dst / "S.npz"); shutil.copy(d / "info.json", dst / "info.json")
        print(d.name, flush=True)


if __name__ == "__main__":
    main()
