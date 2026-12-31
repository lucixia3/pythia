from __future__ import annotations

import json
import os

import numpy as np

import nnunet_util as U


def main():
    POOL = U.BASE / "pool"
    sp = json.loads((U.BASE / "split.json").read_text(encoding="utf-8"))
    val, r25 = sp["val"], sp["r25"]
    tr, _ = U.isles()
    ids = [p[0] for p in tr]
    perm = np.random.default_rng(0).permutation(len(ids))
    assert sorted(ids[i] for i in perm[:20]) == val
    resto = [ids[i] for i in perm[20:]]
    n = int(round(0.25 * len(resto)))
    assert sorted(resto[:n]) == r25, "el subconjunto 0 no coincide con split.json"
    subs = {1: sorted(resto[n:2 * n]), 2: sorted(resto[2 * n:3 * n])}
    sint = sorted(p.name[:-7] for p in (U.RAW / "Dataset511_R25Sa46" / "labelsTr").glob("synthA_*.nii.gz"))
    assert len(sint) == 46
    orden = [sint[i] for i in np.random.default_rng(0).permutation(len(sint))]
    conj = {541: ("R25b", val + subs[1]), 542: ("R25bSa46", val + subs[1] + orden),
            543: ("R25c", val + subs[2]), 544: ("R25cSa46", val + subs[2] + orden)}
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
        trn = [c for c in casos if c not in val]
        (d / "splits_final.json").write_text(json.dumps([{"train": sorted(trn), "val": val}], indent=1), encoding="utf-8")
        print(f"Dataset{k}_{nom}: {len(casos)} ({len(trn)} train / {len(val)} val)")
    (U.BASE / "subconjuntos_r25.json").write_text(json.dumps({"0": r25, **{str(k): v for k, v in subs.items()}}, indent=1))


if __name__ == "__main__":
    main()
