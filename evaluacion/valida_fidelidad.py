from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import scipy.ndimage as ndi
from scipy import linalg
from scipy.stats import wasserstein_distance

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "cta_gen"))
sys.path.insert(0, str(RAIZ / "ncct_gen"))
import common as CC
import common_ncct as CN
import tejidos as T

REAL_NCCT = Path(str(_R.REPO / "ncct_gen/datos/train"))
REAL_CTA = Path(str(_R.REPO / "cta_gen/prep"))
SEM_CTA = Path(str(_R.REPO / "cta_gen/sem/isles"))

RANGOS = {
    "ncct": {"encefalo": (-10, 90, 1.0), "lcr": (-10, 90, 1.0)},
    "cta": {"encefalo": (-20, 120, 1.0), "lcr": (-20, 120, 1.0), "vaso": (0, 700, 5.0)},
}
MAX_VOX = 300_000
SEED = 0


def erosiona(m, it=1):
    return ndi.binary_erosion(m, iterations=it) if it > 0 else m


def mascaras(tis, ves=None):
    out = {"encefalo": erosiona(tis == T.ENCEFALO), "lcr": erosiona(tis == T.LCR)}
    if ves is not None:
        out["vaso"] = ves > 0
    return out


def carga_gen(d):
    d = Path(d)
    S = np.load(d / "S.npz")
    vols = {}
    if (d / "ncct.nii.gz").exists():
        vols["ncct"] = np.asarray(nib.load(d / "ncct.nii.gz").dataobj, dtype=np.float32)
    if (d / "cta.nii.gz").exists():
        vols["cta"] = np.asarray(nib.load(d / "cta.nii.gz").dataobj, dtype=np.float32)
    return vols, S["tis"], S["ves"]


def carga_real_ncct(f):
    d = np.load(f)
    return CN.to_hu(d["img"].astype(np.float32)), d["tis"], None


def carga_real_cta(f):
    d = np.load(f)
    hu = CC.to_hu(d["img"].astype(np.float32))
    sem = SEM_CTA / Path(f).name
    tis = np.load(sem)["tis"] if sem.exists() else None
    return hu, tis, d["ves"]


def muestrea(hu, m, rng):
    v = hu[m]
    if v.size > MAX_VOX:
        v = rng.choice(v, MAX_VOX, replace=False)
    return v


def histo(v, lo, hi, w):
    edges = np.arange(lo, hi + w, w)
    h, _ = np.histogram(v[(v >= lo) & (v < hi)], bins=edges)
    return h / max(h.sum(), 1), edges


def compara(vr, vg, lo, hi, w):
    hr, edges = histo(vr, lo, hi, w)
    hg, _ = histo(vg, lo, hi, w)
    rng = np.random.default_rng(SEED)
    sub = lambda v: v if v.size <= 200_000 else rng.choice(v, 200_000, replace=False)
    return {
        "solape": float(np.minimum(hr, hg).sum()),
        "wasserstein_HU": float(wasserstein_distance(sub(vr), sub(vg))),
        "real_mediana_IQR": [float(np.median(vr))] + [float(x) for x in np.percentile(vr, [25, 75])],
        "gen_mediana_IQR": [float(np.median(vg))] + [float(x) for x in np.percentile(vg, [25, 75])],
        "n_real": int(vr.size), "n_gen": int(vg.size),
        "fuera_rango_real": float(((vr < lo) | (vr >= hi)).mean()),
        "fuera_rango_gen": float(((vg < lo) | (vg >= hi)).mean()),
    }, (hr, hg, edges)


def _pct(v):
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def bootstrap_hist(lr, lg, lo, hi, w, B, rng, max_w1=100_000):
    sol, w1 = [], []
    for _ in range(B):
        vr = np.concatenate([lr[i] for i in rng.integers(0, len(lr), len(lr))])
        vg = np.concatenate([lg[i] for i in rng.integers(0, len(lg), len(lg))])
        hr, _ = histo(vr, lo, hi, w); hg, _ = histo(vg, lo, hi, w)
        sol.append(np.minimum(hr, hg).sum())
        sub = lambda v: v if v.size <= max_w1 else rng.choice(v, max_w1, replace=False)
        w1.append(wasserstein_distance(sub(vr), sub(vg)))
    return {"B": B, "solape": _pct(sol), "wasserstein_HU": _pct(w1)}


def bootstrap_fid(fr, fg, B, rng):
    fids, kids = [], []
    for _ in range(B):
        g = fg[rng.integers(0, len(fg), len(fg))]
        fids.append(fid(fr, g))
        kids.append(kid(fr, g, subsets=10, size=min(len(g), 300), rng=rng)[0])
    return {"B": B, "FID_gen_vs_real": _pct(fids), "KID_gen_vs_real": _pct(kids)}


def cortes_axiales(hu, tis, n, ventana):
    enc = tis == T.ENCEFALO
    area = enc.sum(axis=(0, 1))
    zs = np.nonzero(area > 0.25 * area.max())[0]
    if zs.size == 0:
        return []
    idx = np.unique(np.linspace(zs[0], zs[-1], n).round().astype(int))
    lo, hi = ventana
    out = []
    for z in idx:
        s = (np.clip(hu[:, :, z], lo, hi) - lo) / (hi - lo)
        out.append((s * 255).astype(np.uint8))
    return out


class Inception:
    def __init__(self, device):
        import torch
        from torchvision.models import inception_v3, Inception_V3_Weights
        self.torch = torch
        self.dev = device
        m = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
        m.fc = torch.nn.Identity()
        self.m = m.eval().to(device)
        self.mu = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.sd = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def feats(self, slices, bs=32):
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(slices), bs):
                x = torch.tensor(np.stack(slices[i:i + bs]), device=self.dev).float() / 255.0
                x = x[:, None].repeat(1, 3, 1, 1)
                x = torch.nn.functional.interpolate(x, size=(299, 299), mode="bilinear",
                                                    align_corners=False)
                x = (x - self.mu) / self.sd
                out.append(self.m(x).cpu().numpy())
        return np.concatenate(out)


def fid(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if not np.isfinite(covmean).all():
        eps = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + eps) @ (s2 + eps))
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def kid(a, b, subsets=50, size=None, rng=None):
    rng = rng or np.random.default_rng(SEED)
    size = min(size or 500, len(a), len(b))
    d = a.shape[1]
    k = lambda x, y: (x @ y.T / d + 1) ** 3
    vals = []
    for _ in range(subsets):
        x = a[rng.choice(len(a), size, replace=False)]
        y = b[rng.choice(len(b), size, replace=False)]
        kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
        m = size
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1))
                    + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="*", default=["casos/s*"],
                    help="carpetas de casos generados (globs)")
    ap.add_argument("--n_real", type=int, default=80, help="volumenes reales por modalidad")
    ap.add_argument("--slices", type=int, default=24, help="cortes por volumen para FID")
    ap.add_argument("--out", default="validacion")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sin_fid", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="replicas bootstrap para IC 95 %% de solape y W1 (0 = sin IC)")
    ap.add_argument("--bootstrap_fid", type=int, default=200,
                    help="replicas bootstrap para IC 95 %% de FID y KID (si --bootstrap > 0)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    gens = sorted({p for g in a.gen for p in glob.glob(g) if Path(p, "S.npz").exists()})
    if not gens:
        sys.exit("no hay casos generados")
    print(f"generados: {len(gens)}")

    reales = {
        "ncct": [(f, carga_real_ncct) for f in sorted(glob.glob(str(REAL_NCCT / "*.npz")))],
        "cta": [(f, carga_real_cta) for f in sorted(glob.glob(str(REAL_CTA / "isles" / "*.npz")))]
             + [(f, carga_real_cta) for f in sorted(glob.glob(str(REAL_CTA / "top*" / "*.npz")))],
    }
    for k in reales:
        reales[k] = reales[k][:a.n_real]
        print(f"reales {k}: {len(reales[k])}")

    vox = {m: {"real": {}, "gen": {}} for m in RANGOS}
    cortes = {m: {"real": [], "gen": []} for m in RANGOS}
    ventana = {"ncct": CN.HU_WINDOW, "cta": (0.0, 500.0)}

    def acumula(m, quien, hu, tis, ves):
        if tis is None:
            return
        for tej, msk in mascaras(tis, ves if m == "cta" else None).items():
            if tej in RANGOS[m] and msk.any():
                vox[m][quien].setdefault(tej, []).append(muestrea(hu, msk, rng))
        if not a.sin_fid:
            cortes[m][quien] += cortes_axiales(hu, tis, a.slices, ventana[m])

    for g in gens:
        vols, tis, ves = carga_gen(g)
        for m, hu in vols.items():
            acumula(m, "gen", hu, tis, ves)
        print(f"  gen {Path(g).name}: {list(vols)}")
    for m, lst in reales.items():
        for i, (f, fn) in enumerate(lst):
            hu, tis, ves = fn(f)
            if tis is None and a.sin_fid:
                continue
            acumula(m, "real", hu, tis, ves)
            if tis is None:
                if not a.sin_fid:
                    fake = np.where(ndi.binary_dilation(ves > 0, iterations=12), T.ENCEFALO, 0)
                    cortes[m]["real"] += cortes_axiales(hu, fake, a.slices, ventana[m])
            if (i + 1) % 20 == 0:
                print(f"  real {m}: {i + 1}/{len(lst)}")

    res = {"n_gen": len(gens), "n_real": {m: len(reales[m]) for m in reales}, "histogramas": {}}
    curvas = {}
    for m in RANGOS:
        for tej, (lo, hi, w) in RANGOS[m].items():
            if tej not in vox[m]["real"] or tej not in vox[m]["gen"]:
                continue
            vr = np.concatenate(vox[m]["real"][tej]); vg = np.concatenate(vox[m]["gen"][tej])
            r, c = compara(vr, vg, lo, hi, w)
            if a.bootstrap:
                r["ic95"] = bootstrap_hist(vox[m]["real"][tej], vox[m]["gen"][tej],
                                           lo, hi, w, a.bootstrap, rng)
            res["histogramas"][f"{m}/{tej}"] = r
            curvas[(m, tej)] = c
            ic = (f"  IC solape [{r['ic95']['solape'][0]:.2f}, {r['ic95']['solape'][1]:.2f}]"
                  f" W1 [{r['ic95']['wasserstein_HU'][0]:.1f}, {r['ic95']['wasserstein_HU'][1]:.1f}]"
                  if a.bootstrap else "")
            print(f"{m:5s} {tej:9s} solape {r['solape']:.3f}  W1 {r['wasserstein_HU']:.1f} HU  "
                  f"real {r['real_mediana_IQR'][0]:.1f}  gen {r['gen_mediana_IQR'][0]:.1f}{ic}")

    if not a.sin_fid:
        try:
            net = Inception(a.device)
        except Exception as e:
            print(f"FID omitido ({e}); pip install torchvision")
            net = None
        if net is not None:
            res["frechet"] = {}
            for m in RANGOS:
                cr, cg = cortes[m]["real"], cortes[m]["gen"]
                if len(cr) < 20 or len(cg) < 20:
                    continue
                fr, fg = net.feats(cr), net.feats(cg)
                perm = rng.permutation(len(fr)); h = len(fr) // 2
                m1, m2 = fr[perm[:h]], fr[perm[h:]]
                n = min(len(fg), h)
                k_gen = kid(fr, fg, size=min(len(fg), 300))
                k_ref = kid(m1, m2, size=min(len(fg), 300))
                res["frechet"][m] = {
                    "cortes_real": len(cr), "cortes_gen": len(cg),
                    "FID_gen_vs_real": fid(fr, fg),
                    "FID_real_vs_real_mismo_n": fid(m1[:n], m2[:n]),
                    "KID_gen_vs_real": k_gen, "KID_real_vs_real": k_ref,
                }
                if a.bootstrap:
                    res["frechet"][m]["ic95"] = bootstrap_fid(fr, fg, a.bootstrap_fid, rng)
                r = res["frechet"][m]
                print(f"{m:5s} FID gen-real {r['FID_gen_vs_real']:.1f}  "
                      f"(real-real, n={n}: {r['FID_real_vs_real_mismo_n']:.1f})   "
                      f"KID {k_gen[0]:.4f}+-{k_gen[1]:.4f} (real-real {k_ref[0]:.4f})")

    (out / "fidelidad.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    figura(curvas, out / "histogramas.png", res.get("histogramas"))
    tabla(res, out / "tabla.tex")
    print(f"-> {out}")


def figura(curvas, path, hist=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not curvas:
        return
    NOMBRE_EN = {"encefalo": "brain", "lcr": "CSF", "vaso": "vessel"}
    n = len(curvas)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.4))
    axes = np.atleast_1d(axes)
    for ax, ((m, tej), (hr, hg, edges)) in zip(axes, curvas.items()):
        x = (edges[:-1] + edges[1:]) / 2
        ax.fill_between(x, hr, step="mid", color="#525C69", alpha=0.35, label="real")
        ax.plot(x, hg, drawstyle="steps-mid", color="#2C5F83" if m == "ncct" else "#9C4F0A",
                linewidth=1.2, label="generated")
        ax.set_title(f"{m.upper()} \u00b7 {NOMBRE_EN.get(tej, tej)}", fontsize=8, loc="left")
        h = (hist or {}).get(f"{m}/{tej}")
        if h:
            ax.text(0.98, 0.97, f"overlap {h['solape']:.2f}\n$W_1$ {h['wasserstein_HU']:.1f} HU",
                    transform=ax.transAxes, ha="right", va="top", fontsize=6)
        ax.set_xlabel("HU", fontsize=7); ax.set_yticks([])
        ax.tick_params(labelsize=6)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def tabla(res, path):
    NOMBRE_EN = {"encefalo": "brain", "lcr": "CSF", "vaso": "vessel"}
    ic = lambda r, k, f: (f" [{r['ic95'][k][0]:{f}}, {r['ic95'][k][1]:{f}}]" if "ic95" in r else "")
    filas = []
    for k, r in res["histogramas"].items():
        m, tej = k.split("/")
        filas.append(f"{m.upper()} attenuation, {NOMBRE_EN.get(tej, tej)} & histogram overlap / $W_1$ & "
                     f"{r['solape']:.2f}{ic(r, 'solape', '.2f')} / "
                     f"{r['wasserstein_HU']:.1f}{ic(r, 'wasserstein_HU', '.1f')}\\,HU\\\\")
    for m, r in res.get("frechet", {}).items():
        filas.append(f"{m.upper()} slice-level fidelity & FID gen--real (real--real) & "
                     f"{r['FID_gen_vs_real']:.1f}{ic(r, 'FID_gen_vs_real', '.1f')} "
                     f"({r['FID_real_vs_real_mismo_n']:.1f})\\\\")
        filas.append(f"{m.upper()} slice-level fidelity & KID gen--real (real--real) & "
                     f"{r['KID_gen_vs_real'][0]:.4f}{ic(r, 'KID_gen_vs_real', '.4f')} "
                     f"({r['KID_real_vs_real'][0]:.4f})\\\\")
    Path(path).write_text("\n".join(filas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
