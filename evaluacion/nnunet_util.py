from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R

import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import nibabel as nib
import scipy.ndimage as ndi

RAIZ = Path(__file__).resolve().parents[1]
BASE = Path(str(_R.DATOS / "nnunet_util"))
RAW = BASE / "nnUNet_raw"
TEST = BASE / "test"
ISLES_NCCT = Path(str(_R.DATOS / "isles24_full/extraido/train/raw_data"))
ISLES_MASK = Path(str(_R.DATOS / "ISLES_train_package/masks_native_3d"))
AISD = Path(str(_R.DATOS / "AISD"))
AISD_PIX = (0.45, 0.45, 5.0)
SINT = ["casos_util/sint_*", "casos_param/sint_*"]
MED = 30.0
DS = {501: "R100", 502: "R100S", 503: "R25", 504: "R25S", 505: "S"}


def normaliza(hu, dentro=None):
    hu = np.clip(hu.astype(np.float32), 0, 80)
    if dentro is None:
        dentro = (hu > 15) & (hu < 60)
        dentro = ndi.binary_erosion(dentro, iterations=2)
    v = hu[dentro]
    m = float(np.median(v)) if v.size > 1000 else MED
    return np.clip(hu * (MED / m), 0, 80).astype(np.float32)


def guarda(img, lab, aff, dimg, dlab, nombre):
    dimg.mkdir(parents=True, exist_ok=True); dlab.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(img, aff), str(dimg / f"{nombre}_0000.nii.gz"))
    nib.save(nib.Nifti1Image(lab.astype(np.uint8), aff), str(dlab / f"{nombre}.nii.gz"))


def isles():
    pares = []
    for mp in sorted(ISLES_MASK.glob("*_mask.nii.gz")):
        cid = re.search(r"(sub-stroke\d+)", mp.name).group(1)
        f = ISLES_NCCT / cid / "ses-01" / f"{cid}_ses-01_ncct.nii.gz"
        if f.exists():
            pares.append((cid, f, mp))
    return [p for i, p in enumerate(pares) if i % 8 != 0], [p for i, p in enumerate(pares) if i % 8 == 0]


def aisd_casos():
    sys.path.insert(0, str(_R.REPO / "lib"))
    import prep_aisd as A
    z = zipfile.ZipFile(AISD / "image.zip"); zm = zipfile.ZipFile(AISD / "mask.zip")
    casos = sorted({n.split("/")[1] for n in z.namelist() if n.count("/") >= 2 and n.endswith(".png")})
    for c in casos:
        img, les = A._volumen(z, zm, c)
        if img is None:
            continue
        dentro = A.intracraneal(img)
        hu = A.a_escala_corpus(img, dentro)
        if hu is None:
            continue
        hu = np.transpose(hu, (1, 0, 2))[:, ::-1]
        les = np.transpose(les, (1, 0, 2))[:, ::-1]
        dentro = np.transpose(dentro, (1, 0, 2))[:, ::-1]
        aff = np.diag([-AISD_PIX[0], AISD_PIX[1], AISD_PIX[2], 1.0])
        yield c, normaliza(hu, ndi.binary_erosion(dentro, iterations=2)), les, aff


def prep():
    import glob
    tr, te = isles()
    rng = np.random.default_rng(0)
    ids = [p[0] for p in tr]
    perm = rng.permutation(len(ids))
    val = sorted(ids[i] for i in perm[:20])
    resto = [ids[i] for i in perm[20:]]
    r25 = sorted(resto[:int(round(0.25 * len(resto)))])
    print(f"ISLES train {len(tr)} (val {len(val)}, R25 {len(r25)}) test {len(te)}", flush=True)

    POOL = BASE / "pool"
    for cid, f, mp in tr + te:
        if (POOL / "img" / f"{cid}_0000.nii.gz").exists():
            continue
        n = nib.load(str(f)); hu = np.asarray(n.dataobj, np.float32)
        lab = (np.asarray(nib.load(str(mp)).dataobj) == 7)
        guarda(normaliza(hu), lab, n.affine, POOL / "img", POOL / "lab", cid)
    sint = sorted({Path(p) for g in SINT for p in glob.glob(str(RAIZ / g)) if Path(p, "ncct.nii.gz").exists()})
    for d in sint:
        nm = f"synth_{d.name}"
        if (POOL / "img" / f"{nm}_0000.nii.gz").exists():
            continue
        n = nib.load(str(d / "ncct.nii.gz")); S = np.load(d / "S.npz")
        tis = S["tis"]
        import tejidos as T
        guarda(normaliza(np.asarray(n.dataobj, np.float32), ndi.binary_erosion(tis == T.ENCEFALO, iterations=2)),
               S["les"] > 0, S["affine"], POOL / "img", POOL / "lab", nm)
    snames = [f"synth_{d.name}" for d in sint]
    print(f"sinteticos {len(snames)}", flush=True)

    conj = {501: ids, 502: ids + snames, 503: val + r25, 504: val + r25 + snames, 505: val + snames}
    import os
    for k, casos in conj.items():
        d = RAW / f"Dataset{k}_{DS[k]}"
        for sub in ("imagesTr", "labelsTr"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        for c in casos:
            for src, dst in ((POOL / "img" / f"{c}_0000.nii.gz", d / "imagesTr" / f"{c}_0000.nii.gz"),
                             (POOL / "lab" / f"{c}.nii.gz", d / "labelsTr" / f"{c}.nii.gz")):
                if not dst.exists():
                    os.link(src, dst)
        (d / "dataset.json").write_text(json.dumps({
            "channel_names": {"0": "CT"}, "labels": {"background": 0, "infarct": 1},
            "numTraining": len(casos), "file_ending": ".nii.gz",
            "overwrite_image_reader_writer": "NibabelIOWithReorient"}, indent=1), encoding="utf-8")
        tr_k = [c for c in casos if c not in val]
        (d / "splits_final.json").write_text(json.dumps([{"train": sorted(tr_k), "val": val}], indent=1),
                                             encoding="utf-8")
        print(f"Dataset{k}_{DS[k]}: {len(casos)} ({len(tr_k)} train / {len(val)} val)", flush=True)

    for cid, _, _ in te:
        for src, dst in ((POOL / "img" / f"{cid}_0000.nii.gz", TEST / "isles" / "img" / f"{cid}_0000.nii.gz"),
                         (POOL / "lab" / f"{cid}.nii.gz", TEST / "isles" / "lab" / f"{cid}.nii.gz")):
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                os.link(src, dst)
    n = 0
    for c, img, les, aff in aisd_casos():
        if not (TEST / "aisd" / "img" / f"aisd_{c}_0000.nii.gz").exists():
            guarda(img, les, aff, TEST / "aisd" / "img", TEST / "aisd" / "lab", f"aisd_{c}")
        n += 1
    print(f"test ISLES {len(te)}, AISD {n}", flush=True)
    (BASE / "split.json").write_text(json.dumps({"val": val, "r25": r25, "test_isles": [p[0] for p in te],
                                                 "sint": snames}, indent=1), encoding="utf-8")


def evalua():
    from scipy.stats import wilcoxon
    res = {}
    for nm in sorted(p.name for p in (BASE / "pred").iterdir() if p.is_dir()):
        for t in ("isles", "aisd"):
            pd = BASE / "pred" / nm / t
            if not pd.exists():
                continue
            filas = {}
            for f in sorted((TEST / t / "lab").glob("*.nii.gz")):
                p = pd / f.name
                if not p.exists():
                    continue
                g = np.asarray(nib.load(str(f)).dataobj) > 0
                q = np.asarray(nib.load(str(p)).dataobj) > 0
                vox = float(np.prod(nib.load(str(f)).header.get_zooms()[:3])) / 1000
                inter = (g & q).sum()
                lab, nl = ndi.label(g)
                det_les = [bool((q & (lab == i)).any()) for i in range(1, nl + 1)]
                filas[f.name] = {"dice": float(2 * inter / (g.sum() + q.sum())) if (g.sum() + q.sum()) else 1.0,
                                 "detectado": bool(inter > 0) if g.any() else None,
                                 "ml_real": float(g.sum() * vox), "ml_pred": float(q.sum() * vox),
                                 "ml_fp": float((q & ~g).sum() * vox),
                                 "lesiones": nl, "lesiones_detectadas": int(sum(det_les))}
            d = np.array([x["dice"] for x in filas.values() if x["ml_real"] > 0])
            res[f"{nm}/{t}"] = {"n": len(filas), "dice_media": float(d.mean()), "dice_mediana": float(np.median(d)),
                                "deteccion_paciente": float(np.mean([x["detectado"] for x in filas.values()
                                                                     if x["detectado"] is not None])),
                                "sens_lesion": float(sum(x["lesiones_detectadas"] for x in filas.values())
                                                     / max(sum(x["lesiones"] for x in filas.values()), 1)),
                                "ml_fp_mediana": float(np.median([x["ml_fp"] for x in filas.values()])),
                                "por_caso": filas}
    pares = [("R100", "R100S"), ("R25", "R25S"), ("R100", "R100Sa"), ("R25", "R25Sa"),
             ("R25", "R25Sa46"), ("R100", "R100Sa46"), ("R25", "R25Sd46"), ("R100", "R100Sd46")] +             [(f"R25_s{i}", f"R25Sd46_s{i}") for i in (1, 2)] +             [(f"R25_s{i}", f"R25Sa46_s{i}") for i in (1, 2)] +             [(f"R25_s{i}", f"R25S_s{i}") for i in (1, 2)] + [(f"R25_s{i}", f"R25Sa_s{i}") for i in (1, 2)]
    for base, aum in pares:
        for t in ("isles", "aisd"):
            a, b = res.get(f"{base}/{t}"), res.get(f"{aum}/{t}")
            if a and b:
                ks = [k for k in a["por_caso"] if k in b["por_caso"] and a["por_caso"][k]["ml_real"] > 0]
                x = [a["por_caso"][k]["dice"] for k in ks]; y = [b["por_caso"][k]["dice"] for k in ks]
                b["wilcoxon_p_vs_" + base] = float(wilcoxon(x, y).pvalue) if np.any(np.array(x) != y) else 1.0
    for t in ("isles", "aisd"):
        cfg = {}
        for c in ("R25", "R25S", "R25Sa", "R25Sa46", "R25Sd46"):
            runs = [res[k] for k in (f"{c}/{t}", f"{c}_s1/{t}", f"{c}_s2/{t}") if k in res]
            if not runs:
                continue
            ks = [k for k in runs[0]["por_caso"] if runs[0]["por_caso"][k]["ml_real"] > 0
                  and all(k in r["por_caso"] for r in runs)]
            cfg[c] = {"n_semillas": len(runs), "casos": ks,
                      "dice": {k: float(np.mean([r["por_caso"][k]["dice"] for r in runs])) for k in ks},
                      "dice_media_por_semilla": [r["dice_media"] for r in runs],
                      "deteccion_por_semilla": [r["deteccion_paciente"] for r in runs],
                      "fp_por_semilla": [r["ml_fp_mediana"] for r in runs]}
        if "R25" in cfg and "R25S" in cfg:
            ks = [k for k in cfg["R25"]["casos"] if k in cfg["R25S"]["dice"]]
            x = [cfg["R25"]["dice"][k] for k in ks]; y = [cfg["R25S"]["dice"][k] for k in ks]
            res[f"semillas/{t}"] = {c: {q: v for q, v in cfg[c].items() if q not in ("casos", "dice")} for c in cfg}
            res[f"semillas/{t}"]["wilcoxon_p"] = float(wilcoxon(x, y).pvalue)
            if "R25Sa46" in cfg:
                ks = [k for k in cfg["R25"]["casos"] if k in cfg["R25Sa46"]["dice"]]
                x = [cfg["R25"]["dice"][k] for k in ks]; y = [cfg["R25Sa46"]["dice"][k] for k in ks]
                res[f"semillas/{t}"]["wilcoxon_p_aprendida46"] = float(wilcoxon(x, y).pvalue)
            if "R25Sd46" in cfg:
                ks = [k for k in cfg["R25"]["casos"] if k in cfg["R25Sd46"]["dice"]]
                x = [cfg["R25"]["dice"][k] for k in ks]; y = [cfg["R25Sd46"]["dice"][k] for k in ks]
                res[f"semillas/{t}"]["wilcoxon_p_donantes46"] = float(wilcoxon(x, y).pvalue)
            for c in ("R25Sa46", "R25Sd46"):
                if c in cfg:
                    print(f"semillas {t}: R25 {np.mean(cfg['R25']['dice_media_por_semilla']):.3f} vs {c} "
                          f"{np.mean(cfg[c]['dice_media_por_semilla']):.3f} "
                          f"(sd {np.std(cfg[c]['dice_media_por_semilla']):.3f})  n_sem {cfg[c]['n_semillas']}")
            if "R25Sa" in cfg:
                ks = [k for k in cfg["R25"]["casos"] if k in cfg["R25Sa"]["dice"]]
                x = [cfg["R25"]["dice"][k] for k in ks]; y = [cfg["R25Sa"]["dice"][k] for k in ks]
                res[f"semillas/{t}"]["wilcoxon_p_aprendida"] = float(wilcoxon(x, y).pvalue)
            print(f"semillas {t}: R25 {np.mean(cfg['R25']['dice_media_por_semilla']):.3f} "
                  f"(sd {np.std(cfg['R25']['dice_media_por_semilla']):.3f}) vs R25S "
                  f"{np.mean(cfg['R25S']['dice_media_por_semilla']):.3f} "
                  f"(sd {np.std(cfg['R25S']['dice_media_por_semilla']):.3f})  n_sem {cfg['R25']['n_semillas']}/"
                  f"{cfg['R25S']['n_semillas']}  p {res[f'semillas/{t}']['wilcoxon_p']:.3g}")
    (BASE / "resultados.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res.items():
        if k.startswith("semillas"):
            continue
        print(f"{k:14s} n {v['n']:3d}  Dice {v['dice_media']:.3f} (med {v['dice_mediana']:.3f})  "
              f"det {v['deteccion_paciente']:.2f}  sens_les {v['sens_lesion']:.2f}  FP {v['ml_fp_mediana']:.1f} ml  "
              + " ".join(f"{q} {v[q]:.3g}" for q in v if q.startswith("wil")))


if __name__ == "__main__":
    sys.path.insert(0, str(RAIZ / "cta_gen"))
    {"prep": prep, "eval": evalua}[sys.argv[1]]()
