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
from valida_fidelidad import (Inception, cortes_axiales, carga_gen, carga_real_ncct,
                              carga_real_cta, REAL_NCCT, REAL_CTA)
sys.path.insert(0, str(RAIZ / "ncct_gen"))
sys.path.insert(0, str(RAIZ / "cta_gen"))
import common_ncct as CN
import tejidos as T

VENTANA = {"ncct": CN.HU_WINDOW, "cta": (0.0, 500.0)}


def descriptor(feats):
    v = feats.mean(axis=0)
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-8)


def dist_corr(a, b):
    return 1.0 - a @ b.T


def vecino_gen_real(D):
    j = D.argmin(axis=1)
    return D[np.arange(D.shape[0]), j], j


def vecino_real_real(D):
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    j = D.argmin(axis=1)
    return D[np.arange(D.shape[0]), j], j


def normaliza_cortes(cortes):
    X = np.stack(cortes).reshape(len(cortes), -1).astype(np.float32)
    X -= X.mean(axis=1, keepdims=True)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
    return X


def ncc_max(Xg, Xr, bloque=128):
    best = np.full(len(Xg), -1.0, dtype=np.float32)
    arg = np.zeros(len(Xg), dtype=np.int64)
    for i in range(0, len(Xg), bloque):
        C = Xg[i:i + bloque] @ Xr.T
        j = C.argmax(axis=1)
        best[i:i + bloque] = C[np.arange(C.shape[0]), j]
        arg[i:i + bloque] = j
    return best, arg


def ncc_max_real_real(Xr, vol_r, bloque=128):
    best = np.full(len(Xr), -1.0, dtype=np.float32)
    for i in range(0, len(Xr), bloque):
        C = Xr[i:i + bloque] @ Xr.T
        C[vol_r[i:i + bloque, None] == vol_r[None, :]] = -1.0
        best[i:i + bloque] = C.max(axis=1)
    return best


def _nombre_donante(g):
    try:
        return json.loads(Path(g, "info.json").read_text(encoding="utf-8")).get("donante")
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="*", default=["casos/s*"], help="carpetas de casos generados (globs)")
    ap.add_argument("--n_real", type=int, default=0, help="volumenes reales por modalidad (0 = todos)")
    ap.add_argument("--slices", type=int, default=24)
    ap.add_argument("--out", default="validacion")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--p_rasgos", type=float, default=5.0)
    ap.add_argument("--p_ncc", type=float, default=95.0)
    a = ap.parse_args()

    out = Path(a.out); (out / "marcados").mkdir(parents=True, exist_ok=True)
    gens = sorted({p for g in a.gen for p in glob.glob(g)
                   if Path(p, "S.npz").exists() and Path(p, "cta.nii.gz").exists()})
    if not gens:
        sys.exit("no hay casos generados")
    reales = {
        "ncct": [(f, carga_real_ncct) for f in sorted(glob.glob(str(REAL_NCCT / "*.npz")))],
        "cta": [(f, carga_real_cta) for f in sorted(glob.glob(str(REAL_CTA / "isles" / "*.npz")))]
             + [(f, carga_real_cta) for f in sorted(glob.glob(str(REAL_CTA / "top*" / "*.npz")))],
    }
    if a.n_real:
        reales = {m: v[:a.n_real] for m, v in reales.items()}
    print(f"generados {len(gens)}; reales ncct {len(reales['ncct'])}, cta {len(reales['cta'])}")
    donantes = {Path(g).name: _nombre_donante(g) for g in gens}

    net = Inception(a.device)
    res = {"n_gen": len(gens), "n_real": {m: len(v) for m, v in reales.items()},
           "umbral_percentil": {"rasgos": a.p_rasgos, "ncc": a.p_ncc},
           "donantes": donantes, "modalidad": {}}
    figs = {}

    for m in ("ncct", "cta"):
        cg, vol_g, nombres_g = [], [], []
        for g in gens:
            vols, tis, _ = carga_gen(g)
            if m not in vols:
                continue
            c = cortes_axiales(vols[m], tis, a.slices, VENTANA[m])
            cg += c; vol_g += [len(nombres_g)] * len(c); nombres_g.append(Path(g).name)
        if not cg:
            continue
        cr, vol_r, nombres_r = [], [], []
        for f, fn in reales[m]:
            hu, tis, ves = fn(f)
            if tis is None:
                if ves is None:
                    continue
                tis = np.where(ndi.binary_dilation(ves > 0, iterations=12), T.ENCEFALO, 0)
            c = cortes_axiales(hu, tis, a.slices, VENTANA[m])
            if c:
                cr += c; vol_r += [len(nombres_r)] * len(c); nombres_r.append(Path(f).stem)
        vol_g, vol_r = np.array(vol_g), np.array(vol_r)
        assert cg[0].shape == cr[0].shape, (cg[0].shape, cr[0].shape)
        print(f"{m}: {len(cg)} cortes generados de {len(nombres_g)}; {len(cr)} reales de {len(nombres_r)}")

        fg, fr = net.feats(cg), net.feats(cr)
        Dg = np.stack([descriptor(fg[vol_g == k]) for k in range(len(nombres_g))])
        Dr = np.stack([descriptor(fr[vol_r == k]) for k in range(len(nombres_r))])
        D = dist_corr(Dg, Dr)
        d_gr, j_gr = vecino_gen_real(D)
        d_rr, _ = vecino_real_real(dist_corr(Dr, Dr))
        umbral_r = float(np.percentile(d_rr, a.p_rasgos))
        marcados_r = [nombres_g[i] for i in np.nonzero(d_gr < umbral_r)[0]]

        idx_r = {n: k for k, n in enumerate(nombres_r)}
        por_caso = {}
        for i, n in enumerate(nombres_g):
            don = donantes.get(n); jd = idx_r.get(don) if don else None
            fila = {"dist_vecino": float(d_gr[i]), "vecino": nombres_r[j_gr[i]]}
            if jd is not None:
                otros = np.delete(D[i], jd)
                fila.update(donante=don, dist_donante=float(D[i, jd]),
                            vecino_es_donante=bool(j_gr[i] == jd),
                            dist_vecino_no_donante=float(otros.min()),
                            vecino_no_donante=nombres_r[int(np.delete(np.arange(len(nombres_r)), jd)[otros.argmin()])])
            por_caso[n] = fila

        Xg, Xr = normaliza_cortes(cg), normaliza_cortes(cr)
        ncc_g, arg_g = ncc_max(Xg, Xr)
        ncc_r = ncc_max_real_real(Xr, vol_r)
        umbral_n = float(np.percentile(ncc_r, a.p_ncc))
        marc_n = np.nonzero(ncc_g > umbral_n)[0]
        marcados_n = sorted({nombres_g[vol_g[i]] for i in marc_n})
        ncc_por_caso = {n: float(ncc_g[vol_g == k].max()) for k, n in enumerate(nombres_g)}
        for i in marc_n[:60]:
            montaje(cg[i], cr[arg_g[i]], nombres_g[vol_g[i]], nombres_r[vol_r[arg_g[i]]],
                    float(ncc_g[i]), out / "marcados" / f"{m}_{nombres_g[vol_g[i]]}_{i}.png")

        n_don = sum(1 for v in por_caso.values() if v.get("vecino_es_donante"))
        res["modalidad"][m] = {
            "rasgos": {"gen_real_min": float(d_gr.min()), "gen_real_mediana": float(np.median(d_gr)),
                       "real_real_p5": umbral_r, "real_real_mediana": float(np.median(d_rr)),
                       "marcados": marcados_r, "vecino_es_donante_n": n_don, "por_caso": por_caso},
            "ncc": {"gen_max": float(ncc_g.max()), "gen_mediana": float(np.median(ncc_g)),
                    "real_real_p95": umbral_n, "real_real_mediana": float(np.median(ncc_r)),
                    "cortes_marcados": int(len(marc_n)), "casos_marcados": marcados_n,
                    "max_por_caso": ncc_por_caso},
        }
        figs[m] = (d_gr, d_rr, ncc_g, ncc_r)
        print(f"  rasgos: gen-real min {d_gr.min():.3f} / mediana {np.median(d_gr):.3f}; "
              f"real-real p5 {umbral_r:.3f} / mediana {np.median(d_rr):.3f}; "
              f"marcados {len(marcados_r)}; vecino = donante en {n_don}/{len(nombres_g)}")
        print(f"  NCC:    gen max {ncc_g.max():.3f} / mediana {np.median(ncc_g):.3f}; "
              f"real-real p95 {umbral_n:.3f} / mediana {np.median(ncc_r):.3f}; "
              f"cortes marcados {len(marc_n)} en {len(marcados_n)} casos")

    (out / "memorizacion.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    figura(figs, out / "memorizacion.png")
    tabla(res, out / "memorizacion_tabla.tex")
    print(f"-> {out}")


def montaje(cg, cr, ng, nr, ncc, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(5, 2.6))
    for a_, im, t in zip(ax, (cg, cr), (f"generated {ng[:28]}", f"nearest real {nr}")):
        a_.imshow(im.T[::-1], cmap="gray", vmin=0, vmax=255); a_.set_title(t, fontsize=6); a_.axis("off")
    fig.suptitle(f"NCC = {ncc:.3f}", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150, facecolor="white"); plt.close(fig)


def figura(figs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not figs:
        return
    fig, axes = plt.subplots(2, len(figs), figsize=(3.4 * len(figs), 4.6), squeeze=False)
    for k, (m, (d_gr, d_rr, ncc_g, ncc_r)) in enumerate(figs.items()):
        col = "#2C5F83" if m == "ncct" else "#9C4F0A"
        ax = axes[0, k]
        ax.hist(d_rr, bins=30, color="#525C69", alpha=0.35, density=True, label="real vs real")
        ax.hist(d_gr, bins=15, histtype="step", color=col, density=True, linewidth=1.2, label="generated vs real")
        ax.set_title(f"{m.upper()} · feature-space NN distance", fontsize=8, loc="left")
        ax.set_xlabel("1 $-$ correlation", fontsize=7)
        ax = axes[1, k]
        ax.hist(ncc_r, bins=30, color="#525C69", alpha=0.35, density=True, label="real vs real")
        ax.hist(ncc_g, bins=30, histtype="step", color=col, density=True, linewidth=1.2, label="generated vs real")
        ax.set_title(f"{m.upper()} · voxel-space max NCC per slice", fontsize=8, loc="left")
        ax.set_xlabel("NCC", fontsize=7)
    for ax in axes.ravel():
        ax.set_yticks([]); ax.tick_params(labelsize=6)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    axes[0, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=300, facecolor="white"); plt.close(fig)


def tabla(res, path):
    filas = []
    for m, r in res["modalidad"].items():
        f, n = r["rasgos"], r["ncc"]
        filas.append(f"memorisation, {m.upper()}, feature space & NN distance, min gen--real "
                     f"(real--real p5) & {f['gen_real_min']:.3f} ({f['real_real_p5']:.3f}); "
                     f"{len(f['marcados'])} of {res['n_gen']} flagged\\\\")
        filas.append(f"memorisation, {m.upper()}, voxel space & max NCC, gen--real "
                     f"(real--real p95) & {n['gen_max']:.3f} ({n['real_real_p95']:.3f}); "
                     f"{n['cortes_marcados']} slices in {len(n['casos_marcados'])} cases\\\\")
        if m == "cta":
            filas.append(f"nearest real CTA is the case's own donor & cases & "
                         f"{f['vecino_es_donante_n']} of {res['n_gen']}\\\\")
    Path(path).write_text("\n".join(filas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
