from __future__ import annotations

import argparse
import glob
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.ndimage as ndi

import maisi_baseline as MB
import valida_fidelidad as VF

RAIZ = Path(__file__).resolve().parents[1]
ZIP = MB.BUNDLE / "datasets" / "all_masks_flexible_size_and_spacing_3000.zip"
CAND = MB.BUNDLE / "configs" / "candidate_masks_flexible_size_and_spacing_3000.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default="validacion_v28/maisi_propias")
    a = ap.parse_args()
    out = RAIZ / a.out; out.mkdir(parents=True, exist_ok=True)
    cand = [c for c in json.loads(CAND.read_text(encoding="utf-8")) if 22 in c["label_list"]]
    grupos = defaultdict(list)
    for c in cand:
        grupos[(tuple(c["dim"]), tuple(round(s, 4) for s in c["spacing"]))].append(c)
    clave = max(grupos, key=lambda k: len(grupos[k]))
    sel = grupos[clave][:a.n]
    print(f"mascaras con encefalo: {len(cand)}; grupo {clave}: {len(grupos[clave])}, uso {len(sel)}", flush=True)
    MB.OUT_SIZE, MB.SPACING = clave[0], clave[1]
    z = zipfile.ZipFile(ZIP)
    nombres = {Path(n).name: n for n in z.namelist() if n.endswith(".nii.gz")}
    m = MB.carga_modelos()
    rng = np.random.default_rng(0)
    gen = []
    for i, c in enumerate(sel):
        nom = Path(c["pseudo_label_filename"]).name
        dst = out / nom.replace(".nii.gz", "")
        f = dst / "ncct.nii.gz"
        if not f.exists():
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "mask.nii.gz").write_bytes(z.read(nombres[nom]))
            lab = np.asarray(nib.load(dst / "mask.nii.gz").dataobj).astype(np.uint8)
            if lab.shape != tuple(MB.OUT_SIZE):
                lab = ndi.zoom(lab, [o / s for o, s in zip(MB.OUT_SIZE, lab.shape)], order=0)
                nib.save(nib.Nifti1Image(lab, nib.load(dst / "mask.nii.gz").affine), str(dst / "mask.nii.gz"))
            img = MB.genera(m, lab, seed=i)
            nib.save(nib.Nifti1Image(img.astype(np.float32), nib.load(dst / "mask.nii.gz").affine), str(f))
        lab = np.asarray(nib.load(dst / "mask.nii.gz").dataobj)
        img = np.asarray(nib.load(f).dataobj, np.float32)
        enc = ndi.binary_erosion(lab == 22, iterations=1)
        if enc.sum() > 1000:
            gen.append(VF.muestrea(img, enc, rng))
            print(f"{nom}: encefalo mediana {np.median(img[enc]):.1f} HU", flush=True)
    real = []
    for fr in sorted(glob.glob(str(VF.REAL_NCCT / "*.npz")))[:80]:
        hu, tis, _ = VF.carga_real_ncct(fr)
        real.append(VF.muestrea(hu, VF.erosiona(tis == VF.T.ENCEFALO), rng))
    lo, hi, w = VF.RANGOS["ncct"]["encefalo"]
    r, _ = VF.compara(np.concatenate(real), np.concatenate(gen), lo, hi, w)
    res = {"grupo": {"dim": list(clave[0]), "spacing": list(clave[1])}, "n_mascaras": len(gen),
           "encefalo": r, "por_mascara_mediana": [float(np.median(g)) for g in gen]}
    (out / "resumen.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
