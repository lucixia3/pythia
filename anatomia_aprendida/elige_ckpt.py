from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
import torch

import modelo as M


def intra(y):
    return torch.from_numpy((y >= M.LCR).reshape(len(y), -1)).float()


def dice_max(A, B, excluye_diag=False):
    A, B = A.to(M.DEV), B.to(M.DEV)
    inter = A @ B.T
    d = 2 * inter / (A.sum(1)[:, None] + B.sum(1)[None, :])
    if excluye_diag:
        d.fill_diagonal_(-1)
    return d.max(1).values.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde", type=int, default=300)
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    d = np.load(M.DATOS / "aprendida_128.npz")
    Yr = d["y"]
    R = intra(Yr[:, ::2, ::2, ::2])
    rr = dice_max(R, R, excluye_diag=True)
    p95 = float(np.percentile(rr, 95))
    val = Yr[(d["split"] == "val") & (d["fuente"] == "isles")]
    ref = M.resumen(val)
    vae = M.carga_vae()
    res = {"real_val_isles": ref, "real_real_dice_p95": p95, "real_real_dice_mediana": float(np.median(rr)),
           "ckpts": {}}
    for f in sorted(M.CKPT.glob("ldm_ep*.pt")):
        ep = int(f.stem[6:])
        if ep < a.desde:
            continue
        est = torch.load(f, map_location=M.DEV, weights_only=False)
        net = M.red_ldm().to(M.DEV); net.load_state_dict(est["model"])
        ys = M.muestrea(net, vae, est["escala"], n=a.n, semilla=0)
        p = M.resumen(ys)
        dist = float(sum(abs(p[k] - ref[k]) / ref[k] for k in ("f_lcr", "f_vent", "f_gris", "comp_blanca", "intra_ml")))
        g = dice_max(intra(ys[:, ::2, ::2, ::2]), R)
        res["ckpts"][f.name] = {"epoca": ep, "perfil": p, "distancia": dist,
                                "dice_max_mediana": float(np.median(g)), "dice_max": float(g.max()),
                                "pct_sobre_p95": float((g > p95).mean() * 100)}
        print(f.name, {k: round(v, 3) for k, v in p.items()}, f"dist {dist:.3f}",
              f"Dice max {np.median(g):.3f} (max {g.max():.3f}, {100 * (g > p95).mean():.1f} % > p95 {p95:.3f})",
              flush=True)
        del net; torch.cuda.empty_cache()
    ok = {k: v for k, v in res["ckpts"].items() if v["pct_sobre_p95"] == 0}
    elegido = min(ok or res["ckpts"], key=lambda k: (ok or res["ckpts"])[k]["distancia"])
    res["elegido"] = elegido
    shutil.copy(M.CKPT / elegido, M.CKPT / "ldm_elegido.pt")
    (M.AQUI / "elige_ckpt.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("elegido:", elegido, res["ckpts"][elegido])


if __name__ == "__main__":
    main()
