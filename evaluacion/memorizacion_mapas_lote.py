from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path

import numpy as np
import torch

import compara_mapas as CM

RAIZ = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="*", default=["casos_aprendida/sint_*"])
    ap.add_argument("--out", default="validacion_v28/lote_aprendida_50/memorizacion_mapas.json")
    a = ap.parse_args()
    fs = sorted({Path(p) for g in a.gen for p in glob.glob(str(RAIZ / g)) if Path(p, "S.npz").exists()})
    ids, pac, R = CM.base_real()
    rr, _, _ = CM.dice_max(R, R, excl=(pac[:, None] == pac[None, :]))
    p95 = float(np.percentile(rr, 95))
    G = []
    for d in fs:
        t = np.load(d / "S.npz")["tis"]
        G.append((((t == CM.T.ENCEFALO) | (t == CM.T.LCR))[::2, ::2, ::2]).ravel())
    v, j, _ = CM.dice_max(torch.from_numpy(np.stack(G)).float(), R)
    res = {"n_base_real": len(ids), "base_por_coleccion": dict(collections.Counter(i.split("/")[0] for i in ids)),
           "real_real": {"mediana": float(np.median(rr)), "p95": p95},
           "n_generados": len(fs),
           "generados": {"mediana": float(np.median(v)), "p25": float(np.percentile(v, 25)),
                         "p75": float(np.percentile(v, 75)), "max": float(v.max()),
                         "sobre_p95": int((v > p95).sum())},
           "vecino_por_coleccion": dict(collections.Counter(ids[k].split("/")[0] for k in j)),
           "por_caso": [{"caso": d.name, "dice_max": float(x), "vecino": ids[k]} for d, x, k in zip(fs, v, j)]}
    out = RAIZ / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print({k: res[k] for k in ("n_base_real", "base_por_coleccion", "real_real", "n_generados", "generados",
                               "vecino_por_coleccion")})
    print("->", out)


if __name__ == "__main__":
    main()
