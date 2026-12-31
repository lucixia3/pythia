from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import juntos_v28 as J
import compara_mapas as CM

RAIZ = Path(__file__).resolve().parents[1]
VF, V, T = J.VF, J.V, CM.T
VERDE = J.COL["sint"]


def mascara(tis):
    return (((tis == T.ENCEFALO) | (tis == T.LCR))[::2, ::2, ::2]).ravel()


def normaliza(cortes):
    X = np.stack(cortes).reshape(len(cortes), -1).astype(np.float32)
    X -= X.mean(axis=1, keepdims=True)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
    return X


def ncc_max(Xa, va, Xb, vb, excl=None, bloque=512):
    va, vb = np.asarray(va), np.asarray(vb)
    best = np.empty(len(Xa), np.float32)
    for i in range(0, len(Xa), bloque):
        C = Xa[i:i + bloque] @ Xb.T
        if excl is not None:
            C[excl[va[i:i + bloque]][:, vb]] = -1.0
        best[i:i + bloque] = C.max(axis=1)
    return best


class Cortes:
    def __init__(self):
        self.c, self.vol, self.nombres = [], [], []

    def mete(self, nombre, hu, tis, ventana):
        c, _ = J.cortes(hu, tis, ventana)
        self.vol += [len(self.nombres)] * len(c); self.c += c; self.nombres.append(nombre)


def resume(g, r):
    p = float(np.percentile(r, 95))
    return {"sint_mediana": float(np.median(g)), "sint_max": float(g.max()), "real_real_mediana": float(np.median(r)),
            "real_real_p95": p, "sint_sobre_p95": int((g > p).sum()), "n_sint": int(g.size), "n_real": int(r.size)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="*", default=["casos_aprendida/sint_*"])
    ap.add_argument("--out", default=str(Path.home() / "Desktop" / "FIGURAS" / "aprendida" / "memorization_learned_46"))
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--solo_figura", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if a.solo_figura:
        res = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
        figura(res, out)
        return
    torch.set_num_threads(a.hilos)
    ds = sorted({Path(p) for g in a.gen for p in glob.glob(str(RAIZ / g)) if Path(p, "ncct.nii.gz").exists()})
    print("generados:", len(ds), flush=True)

    ids, pac, R = CM.base_real()
    print("base publica:", len(ids), flush=True)
    G = torch.from_numpy(np.stack([mascara(np.load(d / "S.npz")["tis"]) for d in ds])).float()
    rr790, _, _ = CM.dice_max(R, R, excl=(pac[:, None] == pac[None, :]))
    g790, j790, _ = CM.dice_max(G, R)
    train = {Path(f).stem for f in glob.glob(str(VF.REAL_NCCT / "*.npz"))}
    isl = [k for k, i in enumerate(ids) if (i.startswith("ncct/") and i.split("/")[1] in train) or i.startswith("cta/isles/")]
    Ri, pi = R[isl], pac[isl]
    rri, _, _ = CM.dice_max(Ri, Ri, excl=(pi[:, None] == pi[None, :]))
    gi, ji, _ = CM.dice_max(G, Ri)
    del R
    print("Dice hecho; base solo ISLES:", len(isl), flush=True)

    real = {"ncct": Cortes(), "cta": Cortes()}
    for f in sorted(glob.glob(str(VF.REAL_NCCT / "*.npz"))):
        hu, tis, _ = VF.carga_real_ncct(f)
        real["ncct"].mete(Path(f).stem, hu, tis, J.VENTANA["ncct"])
    for f in sorted(glob.glob(str(VF.REAL_CTA / "isles" / "*.npz"))):
        hu, tis, _ = VF.carga_real_cta(f)
        if tis is not None:
            real["cta"].mete(Path(f).stem, hu, tis, J.VENTANA["cta"])
    gen = {"ncct": Cortes(), "cta": Cortes()}
    for d in ds:
        S = np.load(d / "S.npz")
        gen["ncct"].mete(d.name, np.asarray(nib.load(d / "ncct.nii.gz").dataobj, np.float32), V.tis_ncct(d, S)[0],
                         J.VENTANA["ncct"])
        gen["cta"].mete(d.name, np.asarray(nib.load(d / "cta.nii.gz").dataobj, np.float32), S["tis"], J.VENTANA["cta"])
    print(f"reales: {len(real['ncct'].nombres)} NCCT, {len(real['cta'].nombres)} CTA", flush=True)
    ncc = {}
    for m in ("ncct", "cta"):
        Xr, Xg = normaliza(real[m].c), normaliza(gen[m].c)
        pr = np.array([J.pid(n) for n in real[m].nombres])
        excl = pr[:, None] == pr[None, :]
        g = J.max_por_vol(ncc_max(Xg, gen[m].vol, Xr, real[m].vol), gen[m].vol)
        r = J.max_por_vol(ncc_max(Xr, real[m].vol, Xr, real[m].vol, excl=excl), real[m].vol)
        ncc[m] = (g, r)

    paneles = [("dice_publica", g790, rr790, "Intracranial mask, max Dice\npublic corpora (790 masks)"),
               ("dice_isles", gi, rri, f"Intracranial mask, max Dice\nISLES'24 only ({len(isl)} masks)"),
               ("ncc_ncct", *ncc["ncct"], f"NCCT, max intracerebral NCC\nISLES'24 training NCCT ({len(real['ncct'].nombres)})"),
               ("ncc_cta", *ncc["cta"], f"CTA, max intracerebral NCC\nISLES'24 angiograms ({len(real['cta'].nombres)})")]
    res = {"n_generados": len(ds), "base": {"dice_publica": len(ids), "dice_isles": len(isl),
                                            "ncc_ncct": len(real["ncct"].nombres), "ncc_cta": len(real["cta"].nombres),
                                            "hospital": 0},
           "resumen": {k: resume(g, r) for k, g, r, _ in paneles},
           "titulos": {k: tit for k, _, _, tit in paneles},
           "real_real": {k: [float(x) for x in r] for k, _, r, _ in paneles},
           "por_caso": [{"caso": d.name, "dice_publica": float(g790[i]), "vecino_publica": ids[j790[i]],
                         "dice_isles": float(gi[i]), "vecino_isles": ids[isl[ji[i]]],
                         "ncc_ncct": float(ncc["ncct"][0][i]), "ncc_cta": float(ncc["cta"][0][i])}
                        for i, d in enumerate(ds)]}
    for k, v in res["resumen"].items():
        print(k, json.dumps(v), flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    figura(res, out)


def figura(res, out):
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.6))
    for x, k in zip(axs, ("dice_publica", "dice_isles", "ncc_ncct", "ncc_cta")):
        g = np.array([c[k] for c in res["por_caso"]]); r = np.array(res["real_real"][k]); tit = res["titulos"][k]
        s = res["resumen"][k]; p = s["real_real_p95"]
        x.violinplot([r], [0], showmedians=True)
        x.scatter(rng.uniform(-0.1, 0.1, r.size), r, s=4, color="gray", alpha=0.45)
        x.scatter(1 + rng.uniform(-0.1, 0.1, g.size), g, s=22, color=VERDE,
                  label=f"Synth ({g.size}; above p95: {s['sint_sobre_p95']})")
        x.hlines(np.median(g), 0.75, 1.25, color="k", lw=2)
        x.axhline(p, color="k", ls="--", lw=1, label=f"Real data p95 ({p:.3f})")
        x.set_xticks([0, 1], ["Real data\n(nearest other real)", "Synth\n(nearest real)"])
        x.set_title(tit, fontsize=10)
        lo, hi = min(r.min(), g.min()), max(r.max(), g.max(), p)
        x.set_ylim(lo - 0.30 * (hi - lo), hi + 0.04 * (hi - lo))
        x.legend(fontsize=7.5, loc="lower left")
    for x, l in zip(axs, "abcd"):
        x.text(-0.12, 1.02, l, transform=x.transAxes, fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=300); fig.savefig(out.with_suffix(".pdf")); plt.close(fig)
    print("->", out.with_suffix(".png"))


if __name__ == "__main__":
    main()
