"""Exports the masks in S.npz to NIfTI."""
import argparse
import glob
from pathlib import Path

import numpy as np


def exporta(caso, mapas=("les", "ves", "ves_intacto")):
    import nibabel as nib
    d = Path(caso)
    S = np.load(d / "S.npz")
    aff = S["affine"]
    hechos = []
    for k in mapas:
        if k not in S:
            continue
        v = S[k]
        if not v.any():
            continue
        nombre = {"les": "les", "ves": "ves", "ves_intacto": "ves_int"}[k]
        out = d / f"{nombre}.nii.gz"
        nib.save(nib.Nifti1Image(v.astype(np.uint8), aff), str(out))
        hechos.append((nombre, int((v > 0).sum())))
    return hechos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--caso", default=None)
    a = ap.parse_args()

    casos = [a.caso] if a.caso else sorted(
        str(Path(p).parent) for p in glob.glob(f"{a.dir}/*/S.npz"))
    for c in casos:
        h = exporta(c)
        print(f"{c}: " + ("  ".join(f"{n} ({v} vox)" for n, v in h) if h
                          else "sin mascaras (caso sano)"))


if __name__ == "__main__":
    main()
