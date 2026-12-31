from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R

import argparse
import glob
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import nibabel as nib
import scipy.ndimage as ndi

RAIZ = Path(__file__).resolve().parents[1]
for p in (RAIZ, RAIZ / "cta_gen", RAIZ / "ncct_gen", RAIZ / "lib"):
    sys.path.insert(0, str(p))
import common as CC
import common_ncct as CN
import tejidos as T

NCCT_DIRS = [Path(str(_R.REPO / "ncct_gen/datos/train")),
             Path(str(_R.REPO / "ncct_gen/datos/val"))]
REAL_CTA = Path(str(_R.REPO / "cta_gen/prep"))
SEM = Path(str(_R.REPO / "cta_gen/sem"))
CORTES = (-1.0, -2.5, -4.0)
FASE_NOM = {1: "oculto", 2: "sutil", 3: "evidente", 4: "marcado"}
rng = np.random.default_rng(0)


def _ref_aisd():
    f = Path(__file__).resolve().parent / "validacion_v28" / "revision" / "aisd_referencia.json"
    r = json.loads(f.read_text(encoding="utf-8"))["aisd_diana_recalculada"]
    return {k: r[k] for k in ("mediana", "p25", "p10")} | {"n": r["medidos"], "diana_HU": r["diana_HU"]}


def gens_unicos(gens):
    vistos, out = set(), []
    for g in gens:
        s = json.loads((g / "info.json").read_text(encoding="utf-8"))["seed"]
        if s not in vistos:
            vistos.add(s); out.append(g)
    return out


def tis_ncct(g, S):
    info = json.loads((g / "info.json").read_text(encoding="utf-8"))
    if info.get("fuente_anatomia") == "cta":
        from fusion_lcr import fusiona
        t, p, _ = fusiona(S["tis"], S["par"], info.get("donante", ""), T)
        return t, p
    return S["tis"], S["par"]


def q(v):
    v = np.asarray(v, float)
    return {"mediana": float(np.median(v)), "p25": float(np.percentile(v, 25)),
            "p75": float(np.percentile(v, 75)), "n": int(v.size)}


def eje_lr(dentro):
    mejor, eje = -1.0, 0
    for a in (0, 1):
        f = np.flip(dentro, axis=a)
        j = (dentro & f).sum() / max((dentro | f).sum(), 1)
        if j > mejor:
            mejor, eje = j, a
    return eje, mejor


def contraste_espejo(hu, tis, les):
    dentro = (tis == T.ENCEFALO) | (tis == T.LCR)
    eje, sim = eje_lr(dentro)
    enc = tis == T.ENCEFALO
    hf, ef, lf = np.flip(hu, eje), np.flip(enc, eje), np.flip(les, eje)
    ok = les & enc & ef & ~lf
    if ok.sum() < 300:
        return None
    return float(np.median(hu[ok] - hf[ok])), int(ok.sum()), float(sim)


def bloque_infarto(gens):
    filas = []
    for g in gens_unicos(gens):
        S = np.load(g / "S.npz")
        fase = int(S["les"].max())
        if fase == 0:
            continue
        hu = np.asarray(nib.load(g / "ncct.nii.gz").dataobj, dtype=np.float32)
        r = contraste_espejo(hu, tis_ncct(g, S)[0], S["les"] > 0)
        if r:
            filas.append({"caso": g.name, "fase": fase, "contraste": r[0], "n_vox": r[1], "sim": r[2]})
            print(f"  {g.name[:48]:48s} fase {fase}  {r[0]:+.2f} HU  (n {r[1]})")
    por_fase = {FASE_NOM[f]: q([x["contraste"] for x in filas if x["fase"] == f])
                for f in sorted({x["fase"] for x in filas})}
    reales = []
    for d in NCCT_DIRS:
        for f in sorted(d.glob("*.npz")):
            z = np.load(f)
            if z["les"].sum() < 300:
                continue
            r = contraste_espejo(CN.to_hu(z["img"].astype(np.float32)), z["tis"], z["les"] > 0)
            if r:
                reales.append(r[0])
    rr = np.array(reales)
    n_clase = {"oculto (> -1)": int((rr > -1).sum()), "sutil (-2.5, -1]": int(((rr <= -1) & (rr > -2.5)).sum()),
               "evidente (-4, -2.5]": int(((rr <= -2.5) & (rr > -4)).sum()), "marcado (<= -4)": int((rr <= -4).sum())}
    def clase(c):
        return 1 if c > -1 else 2 if c > -2.5 else 3 if c > -4 else 4
    acierto = [clase(x["contraste"]) == x["fase"] for x in filas]
    res = {"por_caso": filas, "por_fase": por_fase,
           "clase_medida_igual_a_pedida": f"{sum(acierto)}/{len(acierto)}",
           "real_isles": {**q(rr), "p10": float(np.percentile(rr, 10)), "p90": float(np.percentile(rr, 90)),
                          "min": float(rr.min()), "por_clase": n_clase},
           "referencia_aisd": _ref_aisd()}
    print("  por fase:", {k: round(v["mediana"], 2) for k, v in por_fase.items()})
    print(f"  ISLES real n={rr.size} mediana {np.median(rr):.2f} p10 {np.percentile(rr, 10):.2f} {n_clase}")
    return res


def bloque_vaso(gens):
    vr, er, per_vol = [], [], []
    fs = [f for ds in ("isles", "topaneu", "topcow") for f in sorted((SEM / ds).glob("*.npz"))]
    for i, f in enumerate(fs):
        s = np.load(f)
        pf = REAL_CTA / f.parent.name / f.name
        if not pf.exists():
            continue
        hu = CC.to_hu(np.load(pf)["img"].astype(np.float32))
        v = hu[s["ves"] > 0]; e = hu[ndi.binary_erosion(s["tis"] == T.ENCEFALO)]
        vr.append(v); er.append(rng.choice(e, min(e.size, 300_000), replace=False))
        per_vol.append(float(np.median(v) - np.median(e)))
        if (i + 1) % 50 == 0:
            print(f"  real {i + 1}/{len(fs)}")
    vg, eg, per_gen = [], [], []
    for g in gens:
        S = np.load(g / "S.npz")
        hu = np.asarray(nib.load(g / "cta.nii.gz").dataobj, dtype=np.float32)
        v = hu[S["ves"] > 0]; e = hu[ndi.binary_erosion(S["tis"] == T.ENCEFALO)]
        vg.append(v); eg.append(e); per_gen.append(float(np.median(v) - np.median(e)))
    from scipy.stats import wasserstein_distance
    VR, VG = np.concatenate(vr), np.concatenate(vg)
    bins = np.arange(0, 705, 5)
    hr, _ = np.histogram(np.clip(VR, 0, 700), bins); hg, _ = np.histogram(np.clip(VG, 0, 700), bins)
    solape = float(np.minimum(hr / hr.sum(), hg / hg.sum()).sum())
    w1 = float(wasserstein_distance(rng.choice(VR, 200_000), rng.choice(VG, 200_000)))
    def st(V, E):
        return {"vaso_p50": float(np.median(V)), "vaso_p25": float(np.percentile(V, 25)),
                "vaso_p75": float(np.percentile(V, 75)), "vaso_p95": float(np.percentile(V, 95)),
                "encefalo_p50": float(np.median(E)), "contraste": float(np.median(V) - np.median(E))}
    res = {"real_209_arbol_completado": {**st(VR, np.concatenate(er)), "n_vol": len(vr),
                                         "contraste_por_volumen": q(per_vol)},
           "gen": {**st(VG, np.concatenate(eg)), "n": len(vg), "contraste_por_caso": q(per_gen)},
           "solape": solape, "W1_HU": w1}
    gpor = {}
    for g, c in zip(gens, per_gen):
        gg = json.loads((g / "info.json").read_text(encoding="utf-8")).get("guidance_cta")
        gpor.setdefault(gg, []).append(c)
    res["gen_contraste_por_guidance"] = {str(k): q(v) for k, v in gpor.items()}
    print("  real:", {k: round(v, 1) for k, v in res["real_209_arbol_completado"].items() if isinstance(v, float)})
    print("  gen: ", {k: round(v, 1) for k, v in res["gen"].items() if isinstance(v, float)},
          f"solape {solape:.3f} W1 {w1:.1f}")
    return res


def frac_lcr(tis):
    e, l = (tis == T.ENCEFALO).sum(), (tis == T.LCR).sum()
    return float(l / (e + l))


def bloque_lcr(gens, sinteticos):
    g, gf = {}, {}
    for x in gens_unicos(gens):
        S = np.load(x / "S.npz")
        g[x.name] = frac_lcr(S["tis"]); gf[x.name] = frac_lcr(tis_ncct(x, S)[0])
    s = {Path(x).parent.name: frac_lcr(np.load(x)["tis"]) for x in sinteticos}
    r = [frac_lcr(np.load(f)["tis"]) for d in NCCT_DIRS for f in sorted(d.glob("*.npz"))]
    ri = [frac_lcr(np.load(f)["tis"]) for f in sorted((SEM / "isles").glob("*.npz"))]
    gi = [v for k, v in g.items() if "santpau" not in k]; gs = [v for k, v in g.items() if "santpau" in k]
    res = {"gen_donante_isles": q(gi), "gen_donante_santpau": q(gs), "parametrica": s,
           "real_ncct_isles_148": q(r), "real_cta_isles_26_sem": q(ri), "por_caso": g,
           "gen_donante_isles_mapa_ncct_fusionado": q([v for k, v in gf.items() if "santpau" not in k]),
           "por_caso_fusionado": gf}
    print(f"  LCR gen ISLES {np.median(gi):.3f} | gen SP {np.median(gs):.3f} | parametrica "
          f"{[round(v, 3) for v in s.values()]} | real NCCT {np.median(r):.3f} | real CTA-sem {np.median(ri):.3f}")
    return res


def bloque_densidad(gens):
    from postproceso import mide
    filas = {}
    for g in gens_unicos(gens):
        S = np.load(g / "S.npz")
        hu = np.asarray(nib.load(g / "ncct.nii.gz").dataobj, dtype=np.float32)
        t, p = tis_ncct(g, S)
        filas[g.name] = mide(hu, t, p)
    res = {"todos": {k: q([v[k] for v in filas.values()]) for k in ("lcr", "gris", "blanca")},
           "isles": {k: q([v[k] for n, v in filas.items() if "santpau" not in n]) for k in ("lcr", "gris", "blanca")},
           "santpau": {k: q([v[k] for n, v in filas.items() if "santpau" in n]) for k in ("lcr", "gris", "blanca")},
           "por_caso": filas}
    print("  densidad (mapa del NCCT):", {k: round(v["mediana"], 1) for k, v in res["todos"].items()})
    return res


def bloque_ncct_hist(gens, B=1000):
    import valida_fidelidad as VF
    from valida_fidelidad import carga_real_ncct, REAL_NCCT
    lg, lr = {"encefalo": [], "lcr": []}, {"encefalo": [], "lcr": []}
    for g in gens:
        S = np.load(g / "S.npz")
        hu = np.asarray(nib.load(g / "ncct.nii.gz").dataobj, dtype=np.float32)
        for k, m in VF.mascaras(tis_ncct(g, S)[0]).items():
            lg[k].append(VF.muestrea(hu, m, rng))
    for f in sorted(glob.glob(str(REAL_NCCT / "*.npz"))):
        hu, tis, _ = carga_real_ncct(f)
        for k, m in VF.mascaras(tis).items():
            lr[k].append(VF.muestrea(hu, m, rng))
    res = {}
    for k in lg:
        lo, hi, w = VF.RANGOS["ncct"][k]
        r, _ = VF.compara(np.concatenate(lr[k]), np.concatenate(lg[k]), lo, hi, w)
        r["ic95"] = VF.bootstrap_hist(lr[k], lg[k], lo, hi, w, B, rng)
        res[k] = r
        print(f"  ncct {k}: solape {r['solape']:.3f} {r['ic95']['solape']}  W1 {r['wasserstein_HU']:.1f} "
              f"{r['ic95']['wasserstein_HU']}  gen {r['gen_mediana_IQR']}  real {r['real_mediana_IQR']}")
    return res


def mascaras_img(cta, ncct):
    hueso_c = cta > 300
    hueso_n = ncct >= 79.0
    cab_c = ndi.binary_fill_holes(cta > -20)
    cab_n = ndi.binary_fill_holes(ncct > 0.5)
    return hueso_c, hueso_n, cab_c, cab_n


def dice(a, b):
    return float(2 * (a & b).sum() / (a.sum() + b.sum() + 1e-9))


def bloque_consist(gens):
    us = gens_unicos(gens)
    M = []
    for g in us:
        cta = np.asarray(nib.load(g / "cta.nii.gz").dataobj, dtype=np.float32)[::2, ::2, ::2]
        nc = np.asarray(nib.load(g / "ncct.nii.gz").dataobj, dtype=np.float32)[::2, ::2, ::2]
        S = np.load(g / "S.npz")
        ves = S["ves"][::2, ::2, ::2] > 0
        hc, hn, cc, cn = mascaras_img(cta, nc)
        hc &= ~ndi.binary_dilation(ves, iterations=1)
        M.append((g.name, hc, hn, cc, cn))
    mismo = [{"caso": n, "dice_hueso": dice(hc, hn), "dice_cabeza": dice(cc, cn)} for n, hc, hn, cc, cn in M]
    otro = [{"dice_hueso": dice(M[i][1], M[j][2]), "dice_cabeza": dice(M[i][3], M[j][4])}
            for i in range(len(M)) for j in range(len(M)) if i != j]
    res = {"mismo_caso": {k: q([x[k] for x in mismo]) for k in ("dice_hueso", "dice_cabeza")},
           "casos_distintos": {k: q([x[k] for x in otro]) for k in ("dice_hueso", "dice_cabeza")},
           "por_caso": mismo,
           "nota": "lesion y arbol: un solo `les` y un solo `ves` en S.npz alimentan las dos redes"}
    print("  mismo caso:", {k: round(v["mediana"], 3) for k, v in res["mismo_caso"].items()},
          " distintos:", {k: round(v["mediana"], 3) for k, v in res["casos_distintos"].items()})
    return res


def prdc(real, fake, k=5):
    from scipy.spatial.distance import cdist
    rr = cdist(real, real); ff = cdist(fake, fake); rf = cdist(real, fake)
    r_rad = np.sort(rr, axis=1)[:, k]; f_rad = np.sort(ff, axis=1)[:, k]
    precision = float((rf < r_rad[:, None]).any(axis=0).mean())
    recall = float((rf < f_rad[None, :]).any(axis=1).mean())
    density = float((1.0 / k) * (rf < r_rad[:, None]).sum(axis=0).mean())
    coverage = float((rf.min(axis=1) < r_rad).mean())
    return {"precision": precision, "recall": recall, "density": density, "coverage": coverage}


def ssim_pares(vols, n_pares=200):
    from skimage.metrics import structural_similarity as ssim
    pares = list(combinations(range(len(vols)), 2))
    if len(pares) > n_pares:
        pares = [pares[i] for i in rng.choice(len(pares), n_pares, replace=False)]
    out = []
    for i, j in pares:
        a, b = vols[i], vols[j]
        n = min(len(a), len(b))
        out.append(float(np.mean([ssim(a[k], b[k], data_range=255) for k in range(n)])))
    return out


def bloque_divers(gens, device):
    from valida_fidelidad import Inception, cortes_axiales, carga_real_ncct, carga_real_cta, REAL_NCCT
    net = Inception(device)
    us = gens_unicos(gens)
    ven = {"ncct": CN.HU_WINDOW, "cta": (0.0, 500.0)}
    res = {}
    for m in ("ncct", "cta"):
        gv = []
        for g in us:
            S = np.load(g / "S.npz")
            hu = np.asarray(nib.load(g / f"{m}.nii.gz").dataobj, dtype=np.float32)
            gv.append(cortes_axiales(hu, S["tis"], 24, ven[m]))
        if m == "ncct":
            fs = sorted(glob.glob(str(REAL_NCCT / "*.npz"))); fn = carga_real_ncct
        else:
            fs = sorted(glob.glob(str(REAL_CTA / "isles" / "*.npz"))); fn = carga_real_cta
        rv = []
        for f in fs:
            hu, tis, _ = fn(f)
            if tis is not None:
                rv.append(cortes_axiales(hu, tis, 24, ven[m]))
        fg = net.feats([c for v in gv for c in v]); fr = net.feats([c for v in rv for c in v])
        idx = rng.choice(len(fr), min(len(fr), 3000), replace=False)
        p = prdc(fr[idx], fg, k=5)
        sel = rng.choice(len(rv), len(gv), replace=False) if len(rv) > len(gv) else np.arange(len(rv))
        s_g = ssim_pares(gv); s_r = ssim_pares([rv[i] for i in sel])
        res[m] = {**p, "ssim_gen_gen": q(s_g), "ssim_real_real": q(s_r),
                  "n_gen_vol": len(gv), "n_real_vol": len(rv), "n_real_vol_ssim": int(len(sel))}
        print(f"  {m}: P {p['precision']:.2f} R {p['recall']:.2f} D {p['density']:.2f} C {p['coverage']:.2f}"
              f"  SSIM gen-gen {np.median(s_g):.3f} real-real {np.median(s_r):.3f}")
    return res


def bloque_territ():
    import infarto as INF
    import territorios as TE
    at_img = nib.load(INF.ATLAS / "atlas_territories.nii.gz")
    terr = np.asanyarray(at_img.dataobj).squeeze().astype(np.float32)
    filas = []
    for d in NCCT_DIRS:
        for f in sorted(d.glob("*.npz")):
            z = np.load(f)
            les = z["les"] > 0
            if les.sum() < 4630 * 0.5:
                continue
            try:
                tp, _ = INF.atlas_a_paciente(terr, at_img.affine, z["tis"], z["affine"])
                tp = INF._por_hemisferio(np.rint(tp).astype(np.int16), z["sem"], z["tis"])
            except Exception as e:
                print("  fallo", f.name, e); continue
            ids, cnt = np.unique(tp[les], return_counts=True)
            tot = les.sum()
            toca = sorted(TE.NOMBRE[int(i)] for i, c in zip(ids, cnt) if i > 0 and c / tot >= 0.10)
            filas.append({"caso": f.stem, "ml": round(float(tot) / 4630.0, 1), "territorios": toca})
    from collections import Counter
    patrones = Counter(" + ".join(x["territorios"]) or "(fuera del atlas)" for x in filas)
    def con(a, b):
        A = [x for x in filas if any(t.startswith(a) for t in x["territorios"])]
        return {"n": len(A), "tambien": sum(any(t.startswith(b) for t in x["territorios"]) for x in A)}
    res = {"n": len(filas), "patrones": patrones.most_common(),
           "MCA_con_profundo": con("MCA", "profundo"), "profundo_con_MCA": con("profundo", "MCA"),
           "PCA_con_fosa_post": con("PCA", "fosa"), "ACA_con_MCA": con("ACA", "MCA"),
           "bilaterales": sum(1 for x in filas if any(" izq" in t for t in x["territorios"])
                              and any(" der" in t for t in x["territorios"])),
           "por_caso": filas}
    print(f"  ISLES con lesion: {len(filas)}; patrones: {patrones.most_common(8)}")
    for k in ("MCA_con_profundo", "profundo_con_MCA", "PCA_con_fosa_post", "ACA_con_MCA", "bilaterales"):
        print(f"  {k}: {res[k]}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="casos/s*")
    ap.add_argument("--out", default="validacion_v28")
    ap.add_argument("--sinteticos", nargs="*", default=[], help="S.npz de mapas parametricos (--solo_mapa)")
    ap.add_argument("--solo", nargs="*", default=["infarto", "vaso", "lcr", "consist", "divers", "territ",
                                                  "densidad", "ncct_hist"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = RAIZ / a.out; out.mkdir(parents=True, exist_ok=True)
    gens = sorted(p for p in RAIZ.glob(a.gen) if (p / "S.npz").exists())
    print(f"generados: {len(gens)} ({len(gens_unicos(gens))} seeds)")
    f = out / "v28b.json"
    res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for b in a.solo:
        print(f"== {b}")
        res[b] = {"infarto": lambda: bloque_infarto(gens), "vaso": lambda: bloque_vaso(gens),
                  "lcr": lambda: bloque_lcr(gens, a.sinteticos), "consist": lambda: bloque_consist(gens),
                  "divers": lambda: bloque_divers(gens, a.device), "territ": bloque_territ,
                  "densidad": lambda: bloque_densidad(gens), "ncct_hist": lambda: bloque_ncct_hist(gens)}[b]()
        f.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f"-> {f}")


if __name__ == "__main__":
    main()
