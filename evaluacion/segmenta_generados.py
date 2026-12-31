from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R

import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.ndimage as ndi
from scipy.stats import mannwhitneyu, spearmanr

RAIZ = Path(__file__).resolve().parents[1]
OUT = RAIZ / "validacion_v28" / "segmenta_generados"
NN = Path(str(_R.DATOS / "nnunet_util"))
MOD = Path(str(_R.MODELOS))
CTA_GEN = Path(str(_R.REPO / "cta_gen"))
GRADOS = ["oculto", "sutil", "evidente", "marcado"]


def casos(pat):
    return sorted(Path(p) for p in glob.glob(str(RAIZ / pat)) if (Path(p) / "ncct.nii.gz").exists())


def q(v):
    v = np.asarray([x for x in v if x is not None], float)
    if not v.size:
        return None
    return {"n": int(v.size), "media": float(v.mean()), "mediana": float(np.median(v)),
            "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75))}


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else None


def _env():
    e = dict(os.environ)
    e.update(nnUNet_raw=str(NN / "nnUNet_raw"), nnUNet_preprocessed=str(NN / "nnUNet_preprocessed"),
             nnUNet_results=str(NN / "nnUNet_results"), PYTHONIOENCODING="utf-8")
    return e


def _modelo(nm):
    base, _, s = nm.partition("_s")
    d = next(p.name for p in (NN / "nnUNet_raw").iterdir() if p.name.endswith("_" + base) and p.name.startswith("Dataset"))
    return d[7:10], "nnUNetTrainer_250epochs" + (f"_s{s}" if s else "")


def infarto(a):
    gen = casos(a.gen)
    if a.tag == "nuestro":
        ids = [f"synthA_{g.name}" for g in gen]
        raiz = OUT / "infarto"; entrada = raiz / "img"; labdir = NN / "pool" / "lab"
        entrada.mkdir(parents=True, exist_ok=True)
        for i in ids:
            src = NN / "pool" / "img" / f"{i}_0000.nii.gz"
            dst = entrada / src.name
            if not dst.exists():
                dst.write_bytes(src.read_bytes())
    else:
        sys.path.insert(0, str(RAIZ / "cta_gen"))
        import nnunet_util as U
        import tejidos as T
        ids = [f"{a.tag}_{g.name}" for g in gen]
        raiz = OUT / f"infarto_{a.tag}"; entrada = raiz / "img"; labdir = raiz / "lab"
        for g, i in zip(gen, ids):
            if not (entrada / f"{i}_0000.nii.gz").exists() or not (labdir / f"{i}.nii.gz").exists():
                n = nib.load(str(g / "ncct.nii.gz")); S = np.load(g / "S.npz")
                U.guarda(U.normaliza(np.asarray(n.dataobj, np.float32),
                                     ndi.binary_erosion(S["tis"] == T.ENCEFALO, iterations=2)),
                         S["les"] > 0, S["affine"], entrada, labdir, i)
    real = json.loads((NN / "resultados.json").read_text(encoding="utf-8"))
    res = {"tag": a.tag, "gen": a.gen, "modelos": {}, "nota": "nnU-Net solo con reales sobre los NCCT generados; referencia = mismo modelo en ISLES'24 test"}
    for nm in a.modelos:
        did, tr = _modelo(nm)
        pd = raiz / "pred" / nm
        if not all((pd / f"{i}.nii.gz").exists() for i in ids):
            pd.mkdir(parents=True, exist_ok=True)
            cmd = [str(NN / "venv" / "Scripts" / "nnUNetv2_predict.exe"), "-i", str(entrada), "-o", str(pd),
                   "-d", did, "-c", "3d_fullres", "-f", "0", "-tr", tr]
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, check=True, env=_env(), stdout=subprocess.DEVNULL)
        filas = {}
        for g, i in zip(gen, ids):
            lab = nib.load(str(labdir / f"{i}.nii.gz"))
            gt = np.asarray(lab.dataobj) > 0
            pr = np.asarray(nib.load(str(pd / f"{i}.nii.gz")).dataobj) > 0
            ml = float(np.prod(lab.header.get_zooms()[:3])) / 1000
            info = json.loads((g / "info.json").read_text(encoding="utf-8"))
            les = info.get("lesion") or {}
            tp = (gt & pr).sum()
            filas[g.name] = {"grado": les.get("fase") if gt.any() else None, "ml_real": float(gt.sum() * ml),
                             "dice": dice(gt, pr) if gt.any() else None,
                             "cobertura": float(tp / gt.sum()) if gt.any() else None,
                             "detectado": bool(tp > 0) if gt.any() else None,
                             "detectado_10": bool(tp / gt.sum() >= 0.10) if gt.any() else None,
                             "ml_fp": float((pr & ~gt).sum() * ml)}
        con = [f for f in filas.values() if f["ml_real"] > 0]
        sin = [f for f in filas.values() if f["ml_real"] == 0]
        r = {"n_con_infarto": len(con), "n_sin": len(sin),
             "dice": q([f["dice"] for f in con]), "cobertura": q([f["cobertura"] for f in con]),
             "deteccion": float(np.mean([f["detectado"] for f in con])),
             "deteccion_10": float(np.mean([f["detectado_10"] for f in con])),
             "fp_ml_con": q([f["ml_fp"] for f in con]), "fp_ml_sin": q([f["ml_fp"] for f in sin]),
             "sin_infarto_con_fp_1ml": int(sum(f["ml_fp"] >= 1 for f in sin)),
             "por_grado": {}}
        for gr in GRADOS:
            s = [f for f in con if f["grado"] == gr]
            if s:
                r["por_grado"][gr] = {"n": len(s), "dice_mediana": float(np.median([f["dice"] for f in s])),
                                      "cobertura_mediana": float(np.median([f["cobertura"] for f in s])),
                                      "deteccion": float(np.mean([f["detectado"] for f in s])),
                                      "deteccion_10": float(np.mean([f["detectado_10"] for f in s]))}
        rank = [GRADOS.index(f["grado"]) for f in con if f["grado"] in GRADOS]
        cob = [f["cobertura"] for f in con if f["grado"] in GRADOS]
        if len(set(rank)) > 1:
            rho = spearmanr(rank, cob)
            r["spearman_grado_cobertura"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
        k = f"{nm}/isles"
        if k in real:
            rc = [x for x in real[k]["por_caso"].values() if x["ml_real"] > 0]
            r["referencia_isles_test"] = {"n": len(rc), "dice": q([x["dice"] for x in rc]),
                                          "deteccion": float(np.mean([x["detectado"] for x in rc]))}
            r["mannwhitney_dice_gen_vs_real"] = float(mannwhitneyu([f["dice"] for f in con],
                                                                   [x["dice"] for x in rc]).pvalue)
        res["modelos"][nm] = {"resumen": r, "por_caso": filas}
        print(nm, json.dumps(r), flush=True)
    _guarda(res, "infarto.json" if a.tag == "nuestro" else f"infarto_{a.tag}.json")


def _seg_tejido(dev):
    import torch
    sys.path.insert(0, str(MOD / "00_segmentador"))
    from train_seg import UNet3D
    ck = torch.load(MOD / "00_segmentador" / "ckpt" / "seg_best.pt", map_location=dev, weights_only=False)
    net = UNet3D(24).to(dev); net.load_state_dict(ck["model"]); net.eval()

    def seg(hu, dentro):
        idx = np.argwhere(dentro)
        lo = np.maximum(idx.min(0) - 2, 0); hi = np.minimum(idx.max(0) + 3, dentro.shape)
        cb = tuple(slice(a, b) for a, b in zip(lo, hi))
        vb = hu[cb]
        xb = np.clip(ndi.zoom(vb, [128 / s for s in vb.shape], order=1) / 80.0 * 2 - 1, -1.2, 1.2)
        with torch.no_grad():
            pb = net(torch.from_numpy(xb.astype(np.float32))[None, None].to(dev)).argmax(1)[0].cpu().numpy()
        pb = ndi.zoom(pb.astype(np.uint8), [s / 128 for s in vb.shape], order=0)
        tmp = np.zeros(vb.shape, np.uint8)
        sub = tuple(slice(0, min(a, b)) for a, b in zip(pb.shape, vb.shape)); tmp[sub] = pb[sub]
        p = np.zeros(hu.shape, np.uint8); p[cb] = tmp
        return p
    return seg


def _dice_tejido(seg, tis, par, T):
    dentro = np.isin(tis, (T.ENCEFALO, T.LCR))
    gt = {"lcr": tis == T.LCR, "gris": (tis == T.ENCEFALO) & (par == T.GRIS),
          "blanca": (tis == T.ENCEFALO) & np.isin(par, (T.BLANCA, T.WMH))}
    pr = {"lcr": seg == 1, "gris": seg == 2, "blanca": seg == 3}
    return {k: dice(gt[k] & dentro, pr[k] & dentro) for k in gt}


def tejido(a):
    import valida_fidelidad as VF
    import valida_v28b as V
    T = VF.T
    seg = _seg_tejido(a.device)
    res = {"generados": {}, "reales_val": {}}
    for g in casos(a.gen):
        S = np.load(g / "S.npz")
        tis, par = V.tis_ncct(g, S)
        hu = np.asarray(nib.load(str(g / "ncct.nii.gz")).dataobj, np.float32)
        res["generados"][g.name] = _dice_tejido(seg(hu, np.isin(tis, (T.ENCEFALO, T.LCR))), tis, par, T)
        print(g.name, res["generados"][g.name], flush=True)
    for f in sorted((VF.REAL_NCCT.parent / "val").glob("*.npz")):
        d = np.load(f)
        hu = VF.CN.to_hu(d["img"].astype(np.float32)); tis, par = d["tis"], d["par"]
        res["reales_val"][f.stem] = _dice_tejido(seg(hu, np.isin(tis, (T.ENCEFALO, T.LCR))), tis, par, T)
        print(f.stem, res["reales_val"][f.stem], flush=True)
    res["resumen"] = {}
    for k in ("lcr", "gris", "blanca"):
        x = [v[k] for v in res["generados"].values()]; y = [v[k] for v in res["reales_val"].values()]
        res["resumen"][k] = {"generados": q(x), "reales": q(y), "mannwhitney_p": float(mannwhitneyu(x, y).pvalue)}
    print(json.dumps(res["resumen"], indent=1))
    _guarda(res, "tejido.json")


def vasos(a):
    sys.path.insert(0, str(CTA_GEN))
    import common as C
    import pseudolabel as P
    P.DEV = a.device
    net, patch = P.load_seg()
    COW = range(1, 14)
    nombres = {v: k for k, v in C.VID.items()}

    def mide(pred, ref, clases):
        d = {nombres.get(c, str(c)): dice(ref == c, pred == c) for c in clases if (ref == c).any()}
        return {"dice_arbol": dice(ref > 0, pred > 0), "dice_clase_media": float(np.mean(list(d.values()))),
                "por_clase": d}

    res = {"generados": {}, "reales": {}}
    for g in sorted(Path(p) for p in glob.glob(str(RAIZ / a.gen)) if (Path(p) / "cta.nii.gz").exists()):
        S = np.load(g / "S.npz"); ves = S["ves"]
        hu = np.asarray(nib.load(str(g / "cta.nii.gz")).dataobj, np.float32)
        pred = P.predict(net, C.to_unit(hu).astype(np.float32), patch)
        r = mide(pred, ves, range(1, 37)); rc = mide(pred, ves, COW)
        r["dice_cow_media"] = rc["dice_clase_media"]; r["dice_cow_arbol"] = dice(np.isin(ves, COW), np.isin(pred, COW))
        info = json.loads((g / "info.json").read_text(encoding="utf-8"))
        art = (info.get("oclusion") or {}).get("arteria")
        if art and art in C.VID:
            c = C.VID[art]
            vi, vo = int((S["ves_intacto"] == c).sum()), int((pred == c).sum())
            r["ocluida"] = {"arteria": art, "vox_intacto": vi, "vox_pedido": int((ves == c).sum()), "vox_segmentado": vo,
                            "frac_segmentada_vs_intacto": vo / vi if vi else None}
        res["generados"][g.name] = r
        print(g.name, round(r["dice_arbol"], 3), round(r["dice_cow_media"], 3), r.get("ocluida"), flush=True)
    reales = sorted(glob.glob(str(CTA_GEN / "prep" / "isles" / "*.npz")))
    reales += sorted(glob.glob(str(CTA_GEN / "prep" / "topcow*" / "*.npz")))[: a.n_topcow]
    for f in reales:
        d = np.load(f)
        if "ves" not in d:
            continue
        pred = P.predict(net, d["img"].astype(np.float32), patch)
        ves = d["ves"]
        r = mide(pred, ves, COW)
        res["reales"][f"{Path(f).parent.name}/{Path(f).stem}"] = {"dice_cow_media": r["dice_clase_media"],
                                                                 "dice_cow_arbol": dice(np.isin(ves, COW), np.isin(pred, COW)),
                                                                 "por_clase": r["por_clase"]}
        print(Path(f).stem, round(r["dice_clase_media"], 3), flush=True)
    G, R = res["generados"], res["reales"]
    oc = [v["ocluida"]["frac_segmentada_vs_intacto"] for v in G.values() if v.get("ocluida") and v["ocluida"]["frac_segmentada_vs_intacto"] is not None]
    res["resumen"] = {
        "generados_dice_arbol": q([v["dice_arbol"] for v in G.values()]),
        "generados_dice_clase_media_36": q([v["dice_clase_media"] for v in G.values()]),
        "generados_dice_cow_media": q([v["dice_cow_media"] for v in G.values()]),
        "reales_dice_cow_media": q([v["dice_cow_media"] for v in R.values()]),
        "mannwhitney_cow_p": float(mannwhitneyu([v["dice_cow_media"] for v in G.values()],
                                                [v["dice_cow_media"] for v in R.values()]).pvalue),
        "ocluida_frac_segmentada_vs_intacto": q(oc),
        "ocluida_menos_de_la_mitad": int(sum(x < 0.5 for x in oc)), "n_ocluidas": len(oc)}
    print(json.dumps(res["resumen"], indent=1))
    _guarda(res, "vasos.json" if a.tag == "nuestro" else f"vasos_{a.tag}.json")


def _guarda(res, nombre):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / nombre).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("->", OUT / nombre)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("que", choices=["infarto", "tejido", "vasos"])
    ap.add_argument("--gen", default="casos_aprendida/sint_*")
    ap.add_argument("--modelos", nargs="*", default=["R100", "R25", "R25_s1", "R25_s2"])
    ap.add_argument("--tag", default="nuestro", help="otro generador (gan...): carpeta y json propios")
    ap.add_argument("--n_topcow", type=int, default=20)
    ap.add_argument("--device", default="cpu", help="cpu por defecto: la GPU va llena con las colas")
    a = ap.parse_args()
    {"infarto": infarto, "tejido": tejido, "vasos": vasos}[a.que](a)


if __name__ == "__main__":
    main()
