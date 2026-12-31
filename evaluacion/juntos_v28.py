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
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nibabel.processing import resample_from_to

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
import valida_v28b as V
import valida_fidelidad as VF
import tejidos as T
from valida_memorizacion import VENTANA
from figuras_v28 import seleccion

PHD = Path(str(_R.DATOS / "registro"))
N_CORTES = 24
rng = np.random.default_rng(0)
COL = {"isles": "tab:blue", "santpau": "tab:red", "real": "k", "sint": "tab:green"}


def cortes(hu, tis, ventana, n=N_CORTES):
    enc = tis == T.ENCEFALO
    area = enc.sum(axis=(0, 1))
    zs = np.nonzero(area > 0.25 * area.max())[0]
    if zs.size == 0:
        return [], []
    lo, hi = ventana
    out, zz = [], []
    for z in np.unique(np.linspace(zs[0], zs[-1], n).round().astype(int)):
        m = ndi.binary_erosion(enc[:, :, z], iterations=2)
        if m.sum() < 500:
            continue
        s = (np.clip(hu[:, :, z], lo, hi) - lo) / (hi - lo)
        s = np.where(m, s, s[m].mean())[::2, ::2].astype(np.float32)
        out.append(s); zz.append(int(z))
    return out, zz


def intracraneal(tis):
    return ((tis == T.ENCEFALO) | (tis == T.LCR))[::2, ::2, ::2]


class Base:
    def __init__(self):
        self.cortes, self.vol, self.z, self.nombres, self.mask = [], [], [], [], []
        self.hist = {"encefalo": [], "lcr": []}

    def mete(self, nombre, hu, tis, ventana, hist=True, mask=True):
        k = len(self.nombres)
        c, zz = cortes(hu, tis, ventana)
        self.cortes += c; self.vol += [k] * len(c); self.z += zz
        self.nombres.append(nombre)
        if mask:
            self.mask.append(np.packbits(intracraneal(tis).ravel()))
        if hist:
            for t, m in VF.mascaras(tis).items():
                self.hist[t].append(VF.muestrea(hu, m, rng))

    def X(self):
        X = np.stack(self.cortes).reshape(len(self.cortes), -1)
        X -= X.mean(axis=1, keepdims=True)
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
        return torch.from_numpy(X).cuda().half()

    def M(self, shape):
        n = int(np.prod(shape))
        return torch.from_numpy(np.stack([np.unpackbits(p)[:n] for p in self.mask])).cuda().half()


def ncc_por_caso(Xa, va, Xb, vb, excluye=None, bloque=256):
    best = torch.full((Xa.shape[0],), -1.0, device="cuda"); arg = torch.zeros(Xa.shape[0], dtype=torch.long,
                                                                                 device="cuda")
    vb_t = torch.tensor(vb, device="cuda")
    for i in range(0, Xa.shape[0], bloque):
        C = (Xa[i:i + bloque] @ Xb.T).float()
        if excluye is not None:
            va_t = torch.tensor(va[i:i + bloque], device="cuda")
            C[excluye[va_t][:, vb_t]] = -1.0
        b, j = C.max(dim=1)
        best[i:i + bloque] = b; arg[i:i + bloque] = j
    return best.cpu().numpy(), arg.cpu().numpy()


def max_por_vol(vals, vol):
    vol = np.asarray(vol)
    return np.array([vals[vol == k].max() for k in np.unique(vol)])


def dice_nn(Ma, Mb, mismo=None):
    inter = (Ma.float() @ Mb.float().T)
    sa, sb = Ma.float().sum(1), Mb.float().sum(1)
    D = 2 * inter / (sa[:, None] + sb[None, :] + 1e-9)
    if mismo is not None:
        D[mismo] = -1
    v, j = D.max(dim=1)
    return v.cpu().numpy(), j.cpu().numpy()


def pid(stem):
    import re
    m = re.search(r"stroke_?(\d+)", stem)
    return f"isles{int(m.group(1))}" if m else stem


def carga_santpau(n):
    ids = json.loads((PHD / "santpau_ids.json").read_text(encoding="utf-8"))
    sps = sorted(ids)
    if n and n < len(sps):
        sps = sorted(rng.choice(sps, n, replace=False))
    for sp in sps:
        v = ids[sp]
        f = PHD / v["grupo"] / f"{v['id_origen']}.nii.gz"
        don = RAIZ / "donantes" / "santpau_real" / f"{sp}.npz"
        if not (f.exists() and don.exists()):
            continue
        d = np.load(don)
        ref = nib.Nifti1Image(np.zeros(d["tis"].shape, np.float32), d["affine"].astype(np.float64))
        im = nib.load(str(f))
        if im.ndim > 3:
            im = im.slicer[..., 0]
        hu = np.asanyarray(resample_from_to(im, ref, order=1, cval=-1024).dataobj).astype(np.float32)
        yield sp, v["id_origen"], hu, d["tis"]


def synth_cases(sel, out, cols=2):
    from figuras_v28 import corte_vaso
    items = sorted(sel.items())
    rows = int(np.ceil(len(items) / cols))
    fig, ax = plt.subplots(rows, 4 * cols, figsize=(4.4 * 2 * cols, 2.3 * rows))
    for n, (s, (d, _)) in enumerate(items):
        i, j0 = n % rows, 4 * (n // rows)
        ncct = np.asarray(nib.load(d / "ncct.nii.gz").dataobj, np.float32)
        cta = np.asarray(nib.load(d / "cta.nii.gz").dataobj, np.float32)
        S = np.load(d / "S.npz"); les = S["les"] > 0
        zv = corte_vaso(S["ves"])
        z = int(np.argmax(les.sum(axis=(0, 1)))) if les.any() else zv
        ocl = json.loads((d / "info.json").read_text(encoding="utf-8")).get("oclusion", {}).get("arteria", "")
        ims = [(ncct[..., z], 0, 80), (ncct[..., z], 0, 80), (cta[..., zv], 0, 300),
               (cta[..., max(0, zv - 15):zv + 15].max(axis=2), 0, 500)]
        for k, (im, lo, hi) in enumerate(ims):
            a = ax[i, j0 + k]
            a.imshow(np.rot90(im), cmap="gray", vmin=lo, vmax=hi); a.set_xticks([]); a.set_yticks([])
            if k == 1 and les[..., z].any():
                a.contour(np.rot90(les[..., z]), [0.5], colors="r", linewidths=0.7)
            if i == 0:
                a.set_title(["NCCT", "NCCT + infarct", "CTA", "CTA MIP"][k], fontsize=9)
        ax[i, j0].set_ylabel(f"Synth {n + 1:02d}\nocclusion {ocl}", fontsize=7)
    for n in range(len(items), rows * cols):
        for k in range(4):
            ax[n % rows, 4 * (n // rows) + k].axis("off")
    fig.tight_layout(); fig.savefig(out / "synth_cases.png", dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path.home() / "Desktop" / "FIGURAS"))
    ap.add_argument("--n_santpau", type=int, default=0, help="0 = los 186")
    ap.add_argument("--gen", nargs="*", default=None,
                    help="carpetas de sinteticos (globs); por defecto una por semilla de casos/")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.gen:
        ds = sorted({Path(p) for g in a.gen for p in glob.glob(str(RAIZ / g)) if Path(p, "ncct.nii.gz").exists()})
        sel = {int(json.loads((d / "info.json").read_text(encoding="utf-8"))["seed"]): (d, "param") for d in ds}
    else:
        sel = seleccion()

    real = {"ncct": Base(), "cta": Base()}
    grupo_real, paciente = [], []
    for f in sorted(glob.glob(str(VF.REAL_NCCT / "*.npz"))):
        hu, tis, _ = VF.carga_real_ncct(f)
        real["ncct"].mete(f"ISLES {Path(f).stem}", hu, tis, VENTANA["ncct"])
        grupo_real.append("isles"); paciente.append(pid(Path(f).stem))
    print("ISLES NCCT", len(grupo_real))
    for sp, nhc, hu, tis in carga_santpau(a.n_santpau):
        real["ncct"].mete(f"SantPau {sp}", hu, tis, VENTANA["ncct"])
        grupo_real.append("santpau"); paciente.append(f"sp{nhc}")
    print("Sant Pau NCCT", grupo_real.count("santpau"))
    for f in sorted(glob.glob(str(VF.REAL_CTA / "isles" / "*.npz"))):
        hu, tis, _ = VF.carga_real_cta(f)
        if tis is not None:
            real["cta"].mete(f"ISLES CTA {Path(f).stem}", hu, tis, VENTANA["cta"], hist=False)
    gen = {"ncct": Base(), "cta": Base()}
    gen_grupo = []
    for s, (d, g) in sorted(sel.items()):
        S = np.load(d / "S.npz")
        tis_n, _ = V.tis_ncct(d, S)
        gen["ncct"].mete(f"s{s}", np.asarray(nib.load(d / "ncct.nii.gz").dataobj, np.float32), tis_n,
                         VENTANA["ncct"])
        gen["cta"].mete(f"s{s}", np.asarray(nib.load(d / "cta.nii.gz").dataobj, np.float32), S["tis"],
                        VENTANA["cta"], hist=False, mask=False)
        gen_grupo.append(g)
    res = {"n": {"real_isles": grupo_real.count("isles"), "real_santpau": grupo_real.count("santpau"),
                 "real_isles_cta": len(real["cta"].nombres), "sint": len(gen_grupo)}}

    gr = np.array(grupo_real)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.arange(-10, 91, 1.0)
    res["hist"] = {}
    for x, t in zip(ax, ("encefalo", "lcr")):
        R = real["ncct"].hist[t]
        cur = {"real ISLES": np.concatenate([R[i] for i in np.nonzero(gr == "isles")[0]]),
               "real Sant Pau": np.concatenate([R[i] for i in np.nonzero(gr == "santpau")[0]]),
               "real ISLES+Sant Pau": np.concatenate(R),
               "sinteticos": np.concatenate(gen["ncct"].hist[t])}
        for k, lab_, c in (("real ISLES+Sant Pau", "Real data", "k"), ("sinteticos", "Synth", COL["sint"])):
            v = cur[k]
            x.hist(v, bins, density=True, histtype="step", lw=1.8, color=c,
                   label=f"{lab_} (median {np.median(v):.1f} HU)")
        lo, hi, w = VF.RANGOS["ncct"][t]
        r, _ = VF.compara(cur["real ISLES+Sant Pau"], cur["sinteticos"], lo, hi, w)
        res["hist"][t] = {k: float(np.median(v)) for k, v in cur.items()} | {
            "solape": r["solape"], "W1": r["wasserstein_HU"]}
        nom = {"encefalo": "brain parenchyma", "lcr": "CSF"}[t]
        x.set_title(f"NCCT, {nom}: overlap {r['solape']:.2f}, W1 {r['wasserstein_HU']:.1f} HU")
        x.set_xlabel("HU"); x.set_ylabel("density"); x.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "ncct_histograms.png", dpi=150); plt.close(fig)
    print(res["hist"])

    pac = np.array(paciente)
    mismo_pac = torch.from_numpy(pac[:, None] == pac[None, :]).cuda()
    pac_d = np.array(paciente + [pid(n.split()[-1]) for n in real["cta"].nombres])
    mismo_d = torch.from_numpy(pac_d[:, None] == pac_d[None, :]).cuda()
    nom_d = real["ncct"].nombres + real["cta"].nombres
    shape = intracraneal(np.zeros((256, 256, 192), np.uint8)).shape
    Mr = torch.cat([real["ncct"].M(shape), real["cta"].M(shape)]); Mg = gen["ncct"].M(shape)
    dg, jg = dice_nn(Mg, Mr)
    dr, _ = dice_nn(Mr, Mr, mismo=mismo_d)
    memo = {"dice": (dg, dr)}
    vecinos = {}
    for m in ("ncct", "cta"):
        Xr, Xg = real[m].X(), gen[m].X()
        vr = np.array(real[m].vol)
        if m == "ncct":
            exc = mismo_pac
        else:
            exc = torch.eye(len(real[m].nombres), dtype=torch.bool, device="cuda")
        g, arg = ncc_por_caso(Xg, gen[m].vol, Xr, vr)
        r, _ = ncc_por_caso(Xr, vr, Xr, vr, excluye=exc)
        memo[f"ncc_{m}"] = (max_por_vol(g, gen[m].vol), max_por_vol(r, vr))
        vecinos[m] = (g, arg)
        torch.cuda.empty_cache()
    gg = np.array(gen_grupo)
    res["memo"] = {}
    tit = {"dice": "Intracranial mask, max Dice", "ncc_ncct": "NCCT, max intracerebral NCC",
           "ncc_cta": "CTA, max intracerebral NCC"}
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    for x, (k, (g, r)) in zip(ax, memo.items()):
        p = float(np.percentile(r, 95))
        res["memo"][k] = {"sint_mediana": float(np.median(g)), "sint_max": float(g.max()),
                          **{f"sint_{q}_mediana": float(np.median(g[gg == q])) for q in np.unique(gg)},
                          "real_real_mediana": float(np.median(r)), "real_real_p95": p,
                          "sint_sobre_p95": int((g > p).sum()), "n_sint": int(g.size)}
        x.violinplot([r], [0], showmedians=True)
        x.scatter(rng.uniform(-0.1, 0.1, r.size), r, s=5, color="gray", alpha=0.5)
        x.scatter(1 + rng.uniform(-0.1, 0.1, g.size), g, s=24, color=COL["sint"], label="Synth")
        x.hlines(np.median(g), 0.75, 1.25, color="k", lw=2)
        x.axhline(p, color="k", ls="--", lw=1, label=f"Real data p95 ({p:.3f})")
        x.set_xticks([0, 1], ["Real data\n(nearest other real)", "Synth\n(nearest real)"])
        x.set_title(tit[k], fontsize=10)
        x.legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "memorization.png", dpi=150); plt.close(fig)
    print(res["memo"])

    res["dice_vecino"] = {gen["ncct"].nombres[i]: nom_d[j] for i, j in enumerate(jg)}

    filas = []
    for m in ("ncct", "cta"):
        g, arg = vecinos[m]
        vg = np.array(gen[m].vol)
        for k in np.unique(vg):
            i = np.nonzero(vg == k)[0]; i = i[g[i].argmax()]
            filas.append((m, gen[m].nombres[k], gen[m].cortes[i], real[m].nombres[real[m].vol[arg[i]]],
                          real[m].cortes[arg[i]], float(g[i])))
    sel_f = [f for f in filas if f[0] == "ncct"][:6] + [f for f in filas if f[0] == "cta"][:6]
    fig, ax = plt.subplots(len(sel_f) // 2, 4, figsize=(10, 2.6 * len(sel_f) // 2))
    for n, (m, ng, cg, nr, cr, v) in enumerate(sel_f):
        i, j = n % (len(sel_f) // 2), 2 * (n // (len(sel_f) // 2))
        ax[i, j].imshow(np.rot90(cg), cmap="gray", vmin=0, vmax=1); ax[i, j].set_title(f"Synth {m.upper()}", fontsize=8)
        ax[i, j + 1].imshow(np.rot90(cr), cmap="gray", vmin=0, vmax=1)
        ax[i, j + 1].set_title(f"Nearest real data\nNCC {v:.3f}", fontsize=8)
        ax[i, j].axis("off"); ax[i, j + 1].axis("off")
    fig.tight_layout(); fig.savefig(out / "nearest_neighbour.png", dpi=130); plt.close(fig)
    synth_cases(sel, out)
    res["vecino_por_caso"] = [{"mod": f[0], "sint": f[1], "real": f[3], "ncc": f[5]} for f in filas]
    (out / "juntos.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
