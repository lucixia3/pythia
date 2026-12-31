from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R

import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.ndimage as ndi

import nnunet_util as U

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "cta_gen"))
import tejidos as T

CANON = Path(str(_R.REPO / "ncct_gen/datos/train"))
HU_LO, HU_HI = None, None
POOL = U.BASE / "pool"
FUENTES = {"g": RAIZ / "validacion_v28" / "gan" / "casos",
           "i": RAIZ / "validacion_v28" / "revision" / "baseline_intensidad"}
PREF = {"g": "ganB", "i": "intB", "c": "carv"}


def to_hu(x):
    sys.path.insert(0, str(_R.REPO / "ncct_gen"))
    import common_ncct as N
    return N.to_hu(x)


def prepara_gen(k):
    ids = []
    for g in sorted(FUENTES[k].glob("sint_*")):
        i = f"{PREF[k]}_{g.name}"
        ids.append((g.name, i))
        if (POOL / "img" / f"{i}_0000.nii.gz").exists():
            continue
        n = nib.load(str(g / "ncct.nii.gz")); S = np.load(g / "S.npz")
        ref = np.asarray(nib.load(str(POOL / "lab" / f"synthA_{g.name}.nii.gz")).dataobj) > 0
        assert ((S["les"] > 0) == ref).all(), f"etiqueta distinta de synthA en {g.name}"
        U.guarda(U.normaliza(np.asarray(n.dataobj, np.float32), ndi.binary_erosion(S["tis"] == T.ENCEFALO, iterations=2)),
                 S["les"] > 0, S["affine"], POOL / "img", POOL / "lab", i)
    assert len(ids) == 46, (k, len(ids))
    return ids


def carvemix(sub, reales, n=46, semilla=0):
    rng = np.random.default_rng(1000 + sub + semilla)
    con_les = [c for c in reales if (np.load(CANON / f"{c}.npz")["les"] > 0).any()]
    ids = []
    for j in range(n):
        i = f"{PREF['c']}{sub}_{j:03d}"
        ids.append(i)
        if (POOL / "img" / f"{i}_0000.nii.gz").exists():
            continue
        dst = str(rng.choice(reales)); src = str(rng.choice([c for c in con_les if c != dst]))
        D, S = np.load(CANON / f"{dst}.npz"), np.load(CANON / f"{src}.npz")
        hd, hs = to_hu(D["img"].astype(np.float32)), to_hu(S["img"].astype(np.float32))
        enc_d = D["tis"] == T.ENCEFALO
        ls = S["les"] > 0
        marg = rng.uniform(0, 6.0) / 0.6
        corte = (ndi.distance_transform_edt(~ls) <= marg) & enc_d & (S["tis"] == T.ENCEFALO)
        img = np.where(corte, hs, hd)
        lab = (ls & corte) | ((D["les"] > 0) & ~corte)
        U.guarda(U.normaliza(img, ndi.binary_erosion(enc_d, iterations=2)), lab, D["affine"].astype(np.float64),
                 POOL / "img", POOL / "lab", i)
        print(f"  {i}: {src} -> {dst}, margen {marg * 0.6:.1f} mm, lesion {lab.sum() * 0.216 / 1000:.1f} ml", flush=True)
    return ids


def dataset(k, nom, casos, val):
    d = U.RAW / f"Dataset{k}_{nom}"
    otros = [x.name for x in U.RAW.glob(f"Dataset{k}_*") if x.name != d.name]
    assert not otros, f"el ID {k} ya lo usa {otros}"
    for s in ("imagesTr", "labelsTr"):
        (d / s).mkdir(parents=True, exist_ok=True)
    for c in casos:
        for src, dst in ((POOL / "img" / f"{c}_0000.nii.gz", d / "imagesTr" / f"{c}_0000.nii.gz"),
                         (POOL / "lab" / f"{c}.nii.gz", d / "labelsTr" / f"{c}.nii.gz")):
            if not dst.exists():
                os.link(src, dst)
    (d / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "CT"}, "labels": {"background": 0, "infarct": 1},
        "numTraining": len(casos), "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": "NibabelIOWithReorient"}, indent=1), encoding="utf-8")
    trn = [c for c in casos if c not in val]
    (d / "splits_final.json").write_text(json.dumps([{"train": sorted(trn), "val": val}], indent=1), encoding="utf-8")
    print(f"Dataset{k}_{nom}: {len(casos)} ({len(trn)} train / {len(val)} val)", flush=True)


def main():
    sp = json.loads((U.BASE / "split.json").read_text(encoding="utf-8"))
    val = sp["val"]
    subs = {0: sp["r25"], **{int(k): v for k, v in json.loads((U.BASE / "subconjuntos_r25.json").read_text()).items()
                             if k != "0"}}
    sint = sorted(p.name[:-7] for p in (U.RAW / "Dataset511_R25Sa46" / "labelsTr").glob("synthA_*.nii.gz"))
    orden = [sint[i][len("synthA_"):] for i in np.random.default_rng(0).permutation(len(sint))]
    suf = {0: "", 1: "b", 2: "c"}
    gen = {k: dict(prepara_gen(k)) for k in ("g", "i")}
    for k, base in (("g", 547), ("i", 550)):
        for s in (0, 1, 2):
            dataset(base + s, f"R25{suf[s]}S{k}46", val + subs[s] + [gen[k][o] for o in orden], val)
    for s in (0, 1, 2):
        dataset(553 + s, f"R25{suf[s]}Sc46", val + subs[s] + carvemix(s, subs[s]), val)


if __name__ == "__main__":
    main()
