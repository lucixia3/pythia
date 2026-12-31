from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
import valida_v28b as V
import valida_fidelidad as VF
import tejidos as T

COL = {"real": "k", "isles": "tab:blue", "santpau": "tab:red"}
rng = np.random.default_rng(0)


def seleccion():
    por = {}
    for d in sorted((RAIZ / "casos").glob("s*")):
        i = json.loads((d / "info.json").read_text(encoding="utf-8"))
        por.setdefault(i["seed"], {})[i.get("guidance_cta")] = d
    sel = {s: (g.get(1.1) or g.get(1.3) or next(iter(g.values()))) for s, g in por.items()}
    return {s: (d, "santpau" if "santpau" in d.name else "isles") for s, d in sel.items()}


def nii(p):
    return np.asarray(nib.load(p).dataobj, dtype=np.float32)


def fig_hist(sel, out):
    tejs = ["encefalo", "lcr"]
    v = {g: {k: [] for k in tejs} for g in ("real", "isles", "santpau")}
    for s, (d, g) in sel.items():
        S = np.load(d / "S.npz")
        hu = nii(d / "ncct.nii.gz")
        tis, _ = V.tis_ncct(d, S)
        for k, m in VF.mascaras(tis).items():
            v[g][k].append(VF.muestrea(hu, m, rng))
    for f in sorted(glob.glob(str(VF.REAL_NCCT / "*.npz"))):
        hu, tis, _ = VF.carga_real_ncct(f)
        for k, m in VF.mascaras(tis).items():
            v["real"][k].append(VF.muestrea(hu, m, rng))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.arange(-10, 91, 1.0)
    res = {}
    for a, k in zip(ax, tejs):
        for g in ("real", "isles", "santpau"):
            x = np.concatenate(v[g][k])
            a.hist(x, bins, density=True, histtype="step", lw=1.8, color=COL[g],
                   label=f"{g} {np.median(x):.1f}")
            res[f"{k}/{g}"] = float(np.median(x))
        a.set_title(f"NCCT {k}"); a.set_xlabel("HU"); a.legend()
    fig.tight_layout(); fig.savefig(out / "hist_ncct.png", dpi=150); plt.close(fig)
    return res


def fig_mem(sel, out):
    forma = json.loads((RAIZ / "validacion_v28" / "forma.json").read_text(encoding="utf-8"))
    mem = json.loads((RAIZ / "validacion_v27" / "memorizacion.json").read_text(encoding="utf-8"))
    mc, mn = mem["modalidad"]["cta"], mem["modalidad"]["ncct"]
    paneles = [
        ("Dice intracraneal max", lambda n: forma["intracraneal"]["por_caso"][n]["max_dice"],
         forma["intracraneal"]["real_real_p95"], "p95 real-real", False),
        ("Arbol dist. min (mm)", lambda n: forma["arbol"]["por_caso"][n]["min_mm"],
         forma["arbol"]["real_real_p5"], "p5 real-real", True),
        ("NCC max CTA", lambda n: mc["ncc"]["max_por_caso"][n], mc["ncc"]["real_real_p95"], "p95 real-real", False),
        ("NCC max NCCT", lambda n: mn["ncc"]["max_por_caso"][n], mn["ncc"]["real_real_p95"], "p95 real-real", False),
        ("NN rasgos CTA", lambda n: mc["rasgos"]["por_caso"][n]["dist_vecino"], mc["rasgos"]["real_real_p5"],
         "p5 real-real", False),
        ("NN rasgos NCCT", lambda n: mn["rasgos"]["por_caso"][n]["dist_vecino"], mn["rasgos"]["real_real_p5"],
         "p5 real-real", False),
    ]
    fig, ax = plt.subplots(1, len(paneles), figsize=(3 * len(paneles), 4))
    for a, (tit, f, um, lab, log) in zip(ax, paneles):
        for j, g in enumerate(("isles", "santpau")):
            y = [max(f(d.name), 0.011) if log else f(d.name) for d, gg in sel.values() if gg == g]
            a.scatter(j + rng.uniform(-0.12, 0.12, len(y)), y, s=22, color=COL[g], alpha=0.8)
            a.hlines(np.median(y), j - 0.25, j + 0.25, color=COL[g], lw=2)
        a.axhline(um, color="k", ls="--", lw=1, label=lab)
        a.set_xticks([0, 1], ["ISLES", "Sant Pau"]); a.set_title(tit, fontsize=10)
        if log:
            a.set_yscale("log"); a.set_ylim(0.01, 40)
        a.legend(fontsize=7, loc="best")
    fig.tight_layout(); fig.savefig(out / "memorizacion.png", dpi=150); plt.close(fig)


def corte_vaso(ves):
    import common as CC
    ids = [CC.VID[a] for a in ("R-M1", "L-M1", "R-P1P2", "L-P1P2", "Acom") if a in CC.VID]
    z = np.nonzero(np.isin(ves, ids))[2]
    return int(np.median(z)) if z.size else int(np.argmax((ves > 0).sum(axis=(0, 1))))


def fig_donante(sel, out, n=4):
    filas = []
    for s, (d, g) in sel.items():
        if g != "isles":
            continue
        don = json.loads((d / "info.json").read_text(encoding="utf-8"))["donante"]
        f = VF.REAL_CTA / "isles" / f"{don}.npz"
        if f.exists():
            filas.append((d, f, don))
    filas = filas[:n]
    fig, ax = plt.subplots(len(filas), 3, figsize=(9, 3 * len(filas)))
    for i, (d, f, don) in enumerate(filas):
        gen = nii(d / "cta.nii.gz")
        real, _, _ = VF.carga_real_cta(f)
        S = np.load(d / "S.npz")
        z = corte_vaso(S["ves"])
        ncc = float(np.corrcoef(gen[..., z].ravel(), real[..., z].ravel())[0, 1])
        for j, (im, t, kw) in enumerate([(gen[..., z], f"sintetica {d.name.split('_')[0]}", dict(vmin=0, vmax=300)),
                                         (real[..., z], f"donante {don}", dict(vmin=0, vmax=300)),
                                         (gen[..., z] - real[..., z], f"dif  NCC {ncc:.3f}",
                                          dict(vmin=-100, vmax=100, cmap="RdBu_r"))]):
            ax[i, j].imshow(np.rot90(im), cmap=kw.pop("cmap", "gray"), **kw)
            ax[i, j].set_title(t, fontsize=8); ax[i, j].axis("off")
    fig.tight_layout(); fig.savefig(out / "donante.png", dpi=150); plt.close(fig)


def fig_sinteticos(sel, out, grupo):
    items = sorted([x for x in sel.items() if x[1][1] == grupo], key=lambda x: x[0])
    fig, ax = plt.subplots(len(items), 4, figsize=(10, 2.5 * len(items)))
    for i, (s, (d, g)) in enumerate(items):
        ncct, cta = nii(d / "ncct.nii.gz"), nii(d / "cta.nii.gz")
        S = np.load(d / "S.npz")
        les = S["les"] > 0
        z = int(np.argmax(les.sum(axis=(0, 1)))) if les.any() else corte_vaso(S["ves"])
        zv = corte_vaso(S["ves"])
        mip = cta[..., max(0, zv - 15):zv + 15].max(axis=2)
        info = json.loads((d / "info.json").read_text(encoding="utf-8"))
        ocl = info.get("oclusion", {}).get("arteria", "")
        ax[i, 0].imshow(np.rot90(ncct[..., z]), cmap="gray", vmin=0, vmax=80)
        ax[i, 1].imshow(np.rot90(ncct[..., z]), cmap="gray", vmin=0, vmax=80)
        if les[..., z].any():
            ax[i, 1].contour(np.rot90(les[..., z]), [0.5], colors="r", linewidths=0.8)
        ax[i, 2].imshow(np.rot90(cta[..., zv]), cmap="gray", vmin=0, vmax=300)
        ax[i, 3].imshow(np.rot90(mip), cmap="gray", vmin=0, vmax=500)
        ax[i, 0].set_ylabel(f"s{s} {g}\n{ocl}", fontsize=7)
        for j, t in enumerate(["NCCT", "NCCT + lesion", "CTA", "MIP CTA"]):
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(t, fontsize=9)
    fig.tight_layout(); fig.savefig(out / f"sinteticos_{grupo}.png", dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path.home() / "Desktop" / "FIGURAS"))
    ap.add_argument("--sin_hist", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sel = seleccion()
    fig_mem(sel, out); print("memorizacion")
    fig_donante(sel, out); print("donante")
    for g in ("isles", "santpau"):
        fig_sinteticos(sel, out, g); print("sinteticos", g)
    if not a.sin_hist:
        print(fig_hist(sel, out))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
