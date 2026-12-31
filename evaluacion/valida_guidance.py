from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "cta_gen"))
import common as CC
import tejidos as T

CASOS = RAIZ / "casos"
REAL_CTA = Path(str(_R.REPO / "cta_gen/prep"))
SEM_CTA = Path(str(_R.REPO / "cta_gen/sem/isles"))
INK, IOD, INF, HAIR, INK2 = "#13171C", "#9C4F0A", "#2C5F83", "#C3CAD2", "#525C69"


def mide(cta, ves, tis):
    v = cta[ves > 0]
    e = cta[tis == T.ENCEFALO]
    return {"vaso_p50": float(np.median(v)), "vaso_p25": float(np.percentile(v, 25)),
            "vaso_p75": float(np.percentile(v, 75)), "vaso_p95": float(np.percentile(v, 95)),
            "encefalo_p50": float(np.median(e)),
            "contraste": float(np.median(v) - np.median(e)), "n_vaso": int(v.size)}


def real(n_max):
    vs, es = [], []
    fs = sorted(REAL_CTA.glob("isles/*.npz")) + sorted(REAL_CTA.glob("top*/*.npz"))
    for f in fs[:n_max]:
        d = np.load(f)
        hu = CC.to_hu(d["img"].astype(np.float32))
        vs.append(hu[d["ves"] > 0])
        sem = SEM_CTA / f.name
        if sem.exists():
            es.append(hu[np.load(sem)["tis"] == T.ENCEFALO])
    v = np.concatenate(vs); e = np.concatenate(es)
    return {"vaso_p50": float(np.median(v)), "vaso_p25": float(np.percentile(v, 25)),
            "vaso_p75": float(np.percentile(v, 75)), "vaso_p95": float(np.percentile(v, 95)),
            "encefalo_p50": float(np.median(e)),
            "contraste": float(np.median(v) - np.median(e)), "n_vol": len(fs[:n_max])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="validacion")
    ap.add_argument("--n_real", type=int, default=300)
    ap.add_argument("--niveles", default=None,
                    help="escalas a incluir, p.ej. 1.3,1.1 (por defecto todas las que haya)")
    a = ap.parse_args()
    niv = {float(x) for x in a.niveles.split(",")} if a.niveles else None
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    por_seed = {}
    for d in sorted(CASOS.glob("s*")):
        if not (d / "info.json").exists():
            continue
        info = json.loads((d / "info.json").read_text(encoding="utf-8"))
        g = float(info.get("guidance_cta", 1.3))
        if niv is not None and g not in niv:
            continue
        por_seed.setdefault(int(info["seed"]), {})[g] = d
    por_seed = {s: gs for s, gs in por_seed.items() if len(gs) > 1}
    if not por_seed:
        sys.exit("ningun seed con mas de un guidance en casos/")

    filas = []
    for seed, gs in sorted(por_seed.items()):
        for g, d in sorted(gs.items()):
            S = np.load(d / "S.npz")
            cta = np.asarray(nib.load(d / "cta.nii.gz").dataobj, dtype=np.float32)
            m = mide(cta, S["ves"], S["tis"])
            m.update(seed=seed, guidance=g, caso=d.name)
            filas.append(m)
            print(f"seed {seed}  g={g:<4}  vaso p50 {m['vaso_p50']:5.0f}  p95 {m['vaso_p95']:5.0f}  "
                  f"encefalo {m['encefalo_p50']:5.1f}  contraste {m['contraste']:5.0f}")
    print("real ...")
    R = real(a.n_real)
    print(f"real (n={R['n_vol']})  vaso p50 {R['vaso_p50']:5.0f}  p95 {R['vaso_p95']:5.0f}  "
          f"encefalo {R['encefalo_p50']:5.1f}  contraste {R['contraste']:5.0f}")

    gs = np.array([f["guidance"] for f in filas]); cs = np.array([f["contraste"] for f in filas])
    ss = np.array([f["seed"] for f in filas])
    gd, cd = gs.copy(), cs.copy()
    for s in np.unique(ss):
        k = ss == s
        gd[k] -= gs[k].mean(); cd[k] -= cs[k].mean()
    pend = float((gd * cd).sum() / (gd * gd).sum())
    inter = float(cs.mean() - pend * gs.mean())
    g_real = (R["contraste"] - inter) / pend
    niveles = sorted(set(gs))
    resumen = {g: {"contraste_medio": float(cs[gs == g].mean()),
                   "vaso_p50_medio": float(np.mean([f["vaso_p50"] for f in filas if f["guidance"] == g])),
                   "vaso_p95_medio": float(np.mean([f["vaso_p95"] for f in filas if f["guidance"] == g])),
                   "n": int((gs == g).sum())} for g in niveles}
    print(f"pendiente {pend:.0f} HU de contraste por unidad de guidance; "
          f"el contraste real ({R['contraste']:.0f} HU) se cruza en g = {g_real:.2f}")

    res = {"casos": filas, "real": R, "pendiente_HU_por_unidad": pend, "ordenada": inter,
           "guidance_que_iguala_real": g_real, "por_guidance": resumen}
    (out / "guidance.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(out / "guidance.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys())); w.writeheader(); w.writerows(filas)
    figura(filas, R, pend, inter, out / "guidance.png")
    tabla(resumen, R, g_real, pend, out / "guidance_tabla.tex")
    print(f"-> {out}")


def figura(filas, R, pend, inter, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    seeds = sorted(set(f["seed"] for f in filas))
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={"wspace": 0.3})
    for s in seeds:
        pts = sorted((f["guidance"], f["contraste"]) for f in filas if f["seed"] == s)
        axL.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=INF, alpha=0.55,
                 linewidth=0.9, markersize=3.5, markeredgecolor="white", markeredgewidth=0.5)
    gg = np.linspace(min(f["guidance"] for f in filas) - 0.05, max(f["guidance"] for f in filas) + 0.05, 2)
    axL.plot(gg, inter + pend * gg, "--", color=INK, linewidth=0.9, label="paired fit")
    axL.axhline(R["contraste"], color=IOD, linewidth=1.0)
    axL.text(gg[0] + 0.01, R["contraste"] + 6, f"real: {R['contraste']:.0f} HU", color=IOD, fontsize=6)
    axL.set_xlabel("guidance scale $s$ (CTA)"); axL.set_ylabel("vessel $-$ parenchyma, median (HU)")
    axL.set_title(f"a  \u00b7  vessel contrast over the whole arterial label, {len(seeds)} seeds",
                  fontsize=7.3, loc="left", pad=5)
    axL.set_xticks(sorted(set(f["guidance"] for f in filas)))
    axL.legend(fontsize=6, frameon=False, loc="upper left")
    niveles = sorted(set(f["guidance"] for f in filas))
    for i, g in enumerate(niveles):
        sel = [f for f in filas if f["guidance"] == g]
        p25 = np.mean([f["vaso_p25"] for f in sel]); p75 = np.mean([f["vaso_p75"] for f in sel])
        p50 = np.mean([f["vaso_p50"] for f in sel]); p95 = np.mean([f["vaso_p95"] for f in sel])
        axR.plot([i, i], [p25, p75], color=INF, linewidth=5, solid_capstyle="butt", alpha=0.6)
        axR.plot(i, p50, "o", color="white", markeredgecolor=INF, markersize=4)
        axR.plot(i, p95, "_", color=INF, markersize=9, markeredgewidth=1.2)
    i = len(niveles)
    axR.plot([i, i], [R["vaso_p25"], R["vaso_p75"]], color=IOD, linewidth=5, solid_capstyle="butt", alpha=0.6)
    axR.plot(i, R["vaso_p50"], "o", color="white", markeredgecolor=IOD, markersize=4)
    axR.plot(i, R["vaso_p95"], "_", color=IOD, markersize=9, markeredgewidth=1.2)
    axR.set_xticks(range(len(niveles) + 1))
    axR.set_xticklabels([f"$s$ = {g:g}" for g in niveles] + [f"real\n(n = {R['n_vol']})"])
    axR.set_ylabel("vessel attenuation (HU)")
    axR.set_title("b  \u00b7  vessel voxels: p25\u2013p75, median, p95", fontsize=7.3, loc="left", pad=5)
    for ax in (axL, axR):
        ax.tick_params(labelsize=6, length=2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_linewidth(0.6); ax.spines[sp].set_color(HAIR)
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def tabla(resumen, R, g_real, pend, path):
    filas = []
    for g, r in sorted(resumen.items()):
        filas.append(f"{g:g} & {r['n']} & {r['vaso_p50_medio']:.0f} & {r['vaso_p95_medio']:.0f} & "
                     f"{r['contraste_medio']:.0f}\\\\")
    filas.append(f"real & {R['n_vol']} & {R['vaso_p50']:.0f} & {R['vaso_p95']:.0f} & {R['contraste']:.0f}\\\\")
    filas.append(f"% pendiente {pend:.0f} HU/unidad; el contraste real se iguala en s = {g_real:.2f}")
    Path(path).write_text("\n".join(filas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
