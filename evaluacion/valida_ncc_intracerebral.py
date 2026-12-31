from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from valida_fidelidad import carga_gen, carga_real_ncct, carga_real_cta, REAL_NCCT, REAL_CTA
from valida_memorizacion import VENTANA, ncc_max, ncc_max_real_real
import tejidos as T


def cortes_enc(hu, tis, n, ventana):
    enc = tis == T.ENCEFALO
    area = enc.sum(axis=(0, 1))
    zs = np.nonzero(area > 0.25 * area.max())[0]
    if zs.size == 0:
        return []
    idx = np.unique(np.linspace(zs[0], zs[-1], n).round().astype(int))
    lo, hi = ventana
    out = []
    for z in idx:
        m = ndi.binary_erosion(enc[:, :, z], iterations=2)
        if m.sum() < 500:
            continue
        s = (np.clip(hu[:, :, z], lo, hi) - lo) / (hi - lo)
        s = np.where(m, s, s[m].mean()).astype(np.float32)
        out.append(s)
    return out


def normaliza(c):
    X = np.stack(c).reshape(len(c), -1)
    X -= X.mean(axis=1, keepdims=True)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="casos/s*")
    ap.add_argument("--slices", type=int, default=24)
    ap.add_argument("--out", default="validacion_v28")
    a = ap.parse_args()
    gens = sorted(p for p in glob.glob(str(RAIZ / a.gen)) if Path(p, "S.npz").exists())
    reales = {"ncct": [(f, carga_real_ncct) for f in sorted(glob.glob(str(REAL_NCCT / "*.npz")))],
              "cta": [(f, carga_real_cta) for f in sorted(glob.glob(str(REAL_CTA / "isles" / "*.npz")))]}
    res = {"n_gen": len(gens)}
    for m in ("ncct", "cta"):
        cg, vg = [], []
        for k, g in enumerate(gens):
            vols, tis, _ = carga_gen(g)
            c = cortes_enc(vols[m], tis, a.slices, VENTANA[m]); cg += c; vg += [k] * len(c)
        cr, vr = [], []
        for k, (f, fn) in enumerate(reales[m]):
            hu, tis, _ = fn(f)
            if tis is None:
                continue
            c = cortes_enc(hu, tis, a.slices, VENTANA[m]); cr += c; vr += [k] * len(c)
        Xg, Xr = normaliza(cg), normaliza(cr)
        g, _ = ncc_max(Xg, Xr)
        r = ncc_max_real_real(Xr, np.array(vr))
        p95 = float(np.percentile(r, 95))
        res[m] = {"gen_max": float(g.max()), "gen_mediana": float(np.median(g)),
                  "real_real_p95": p95, "real_real_mediana": float(np.median(r)),
                  "cortes_marcados": int((g > p95).sum()),
                  "casos_marcados": int(len({vg[i] for i in np.nonzero(g > p95)[0]})),
                  "n_cortes_gen": len(cg), "n_cortes_real": len(cr), "n_vol_real": len(set(vr))}
        print(m, res[m])
    out = RAIZ / a.out; out.mkdir(parents=True, exist_ok=True)
    (out / "ncc_intracerebral.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
