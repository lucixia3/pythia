from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import scipy.ndimage as ndi

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "cta_gen"))
import nnunet_util as U
import tejidos as T


def main():
    POOL = U.BASE / "pool"
    sp = json.loads((U.BASE / "split.json").read_text(encoding="utf-8"))
    val, r25 = sp["val"], sp["r25"]
    ids = sorted(p.name[:-7] for p in (U.RAW / "Dataset501_R100" / "labelsTr").glob("*.nii.gz"))
    sint = []
    carpeta = "casos_donantes" if DONANTES else "casos_aprendida_isles" if ISLES50 else "casos_aprendida"
    pref = "D" if DONANTES else "I" if ISLES50 else "A"
    for d in sorted((RAIZ / carpeta).glob("sint_*")):
        if not (d / "ncct.nii.gz").exists():
            continue
        nm = f"synth{pref}_{d.name}"
        if not (POOL / "img" / f"{nm}_0000.nii.gz").exists():
            n = nib.load(str(d / "ncct.nii.gz")); S = np.load(d / "S.npz")
            U.guarda(U.normaliza(np.asarray(n.dataobj, np.float32),
                                 ndi.binary_erosion(S["tis"] == T.ENCEFALO, iterations=2)),
                     S["les"] > 0, S["affine"], POOL / "img", POOL / "lab", nm)
        sint.append(nm)
    print("sinteticos:", len(sint))
    if DONANTES:
        orden = [sint[i] for i in np.random.default_rng(0).permutation(len(sint))]
        conj = {513: (f"R25Sd{len(sint)}", val + r25 + orden), 514: (f"R100Sd{len(sint)}", ids + orden)}
    elif ISLES50:
        orden = [sint[i] for i in np.random.default_rng(0).permutation(len(sint))]
        n = len(sint)
        assert n == 50, f"hay {n} casos en casos_aprendida_isles, no 50"
        conj = {531: (f"R25Si{n}", val + r25 + orden), 532: (f"R100Si{n}", ids + orden), 535: (f"Si{n}", val + orden)}
    elif LOTE50:
        orden = [sint[i] for i in np.random.default_rng(0).permutation(len(sint))]
        n = len(sint)
        conj = {521: (f"R25Sa{n}", val + r25 + orden), 522: (f"R100Sa{n}", ids + orden), 525: (f"Sa{n}", val + orden)}
    elif SOLO:
        orden = [sint[i] for i in np.random.default_rng(0).permutation(len(sint))]
        conj = {525: (f"Sa{len(sint)}", val + orden)}
    elif CURVA:
        orden = [sint[i] for i in np.random.default_rng(0).permutation(len(sint))]
        conj = {511: ("R25Sa46", val + r25 + orden), 512: ("R100Sa46", ids + orden)}
    else:
        conj = {508: ("R25Sa", val + r25 + sint), 509: ("R100Sa", ids + sint)}
    for k, (nom, casos) in conj.items():
        d = U.RAW / f"Dataset{k}_{nom}"
        otros = [x.name for x in U.RAW.glob(f"Dataset{k}_*") if x.name != d.name]
        assert not otros, f"el ID {k} ya lo usa {otros}"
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
        tr = [c for c in casos if c not in val]
        (d / "splits_final.json").write_text(json.dumps([{"train": sorted(tr), "val": val}], indent=1),
                                             encoding="utf-8")
        print(f"Dataset{k}_{nom}: {len(casos)} ({len(tr)} train / {len(val)} val)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--curva", action="store_true")
    ap.add_argument("--donantes", action="store_true")
    ap.add_argument("--lote50", action="store_true")
    ap.add_argument("--solo_generados", action="store_true")
    ap.add_argument("--isles50", action="store_true")
    _a = ap.parse_args()
    CURVA, DONANTES, LOTE50, SOLO, ISLES50 = _a.curva, _a.donantes, _a.lote50, _a.solo_generados, _a.isles50
    main()
