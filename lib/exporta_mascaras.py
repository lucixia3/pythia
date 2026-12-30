r"""Saca las mascaras del S.npz a NIfTI, para cargarlas en el visor. Fase 5e.

    python lib/exporta_mascaras.py --dir lote_sp

`genera_caso.py` escribe `ncct_les.nii.gz`, pero `pinta.py` -- que es lo que usa el
lote -- no: deja la lesion dentro de `S.npz` y ahi no se puede abrir en Slicer ni
en ITK-SNAP.

Se exportan tres, con el MISMO affine que las imagenes para que se superpongan sin
registrar nada:

    les.nii.gz    la lesion, con su valor de fase (1 oculto ... 4 marcado)
    ves.nii.gz    el arbol ya editado -- variante y oclusion aplicadas
    ves_int.nii.gz  el arbol INTACTO, antes de ocluir

Los dos ultimos sirven para ver que se ha apagado: cargando los dos y restandolos
sale exactamente el territorio distal que la oclusion se ha llevado, que es el
hallazgo radiologico de una LVO.
"""
from __future__ import annotations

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
