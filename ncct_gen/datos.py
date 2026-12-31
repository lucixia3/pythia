import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R
import sys
import json
import argparse
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import nibabel as nib

sys.path.insert(0, str(Path(__file__).parent))
import common_ncct as N
from common_ncct import C, T

ISLES = Path(str(_R.DATOS / "ISLES_train_package"))
IMG2D = ISLES / "spade2d_native"
MASK3D = ISLES / "masks_native_3d"
OUT = N.ROOT / "datos"


def _a_nativo(vol, shape_xy, orden):
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(np.ascontiguousarray(vol).astype(np.float32))
    t = t.permute(2, 0, 1)[None]
    modo = "nearest" if orden == 0 else "bilinear"
    kw = {} if orden == 0 else {"align_corners": False}
    t = F.interpolate(t, size=tuple(shape_xy), mode=modo, **kw)
    return t[0].permute(1, 2, 0).numpy()


def _centro_encefalo(lab, affine):
    m = np.isin(lab, (0, 1, 2, 3, 7))
    if m.sum() < 1000:
        m = lab > 0
    idx = np.array(np.nonzero(m)).mean(axis=1)
    return affine[:3, :3] @ idx + affine[:3, 3]


def _uno(args):
    split, cid = args
    dst = OUT / split / f"{cid}.npz"
    if dst.exists():
        return cid, "skip", {}
    try:
        d = np.load(IMG2D / split / f"{cid}.npz")
        img2d, lab2d = d["img"].astype(np.float32), d["lab"].astype(np.uint8)
        m = nib.load(MASK3D / f"{cid}_mask.nii.gz")
        naff, nshape = m.affine, m.shape
        if nshape[2] != lab2d.shape[2]:
            return cid, f"FAIL: {nshape[2]} cortes en la mascara vs {lab2d.shape[2]}", {}

        hu = _a_nativo(img2d, nshape[:2], 1)
        hu = (hu + 1.0) / 2.0 * (N.HU_WINDOW[1] - N.HU_WINDOW[0]) + N.HU_WINDOW[0]
        lab = _a_nativo(lab2d, nshape[:2], 0).astype(np.uint8)

        taff = C.target_affine(_centro_encefalo(lab, naff))
        hu_s = C.resample(hu, naff, taff, order=1, cval=N.HU_WINDOW[0])
        lab_s = C.resample(lab, naff, taff, order=0, cval=6).astype(np.uint8)

        sem, tis, par, les = N.traducir(lab_s)
        img = N.to_unit(hu_s).astype(np.float16)

        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, img=img, sem=sem, tis=tis, par=par, les=les,
                            affine=taff.astype(np.float32), src="isles_ncct")
        enc = tis == T.ENCEFALO
        return cid, "ok", {
            "encefalo_%": round(100.0 * float(enc.mean()), 2),
            "lesion_vox": int(les.sum()),
            "hu_gris": round(float(np.median(N.to_hu(img.astype(np.float32))[par == T.GRIS])), 1)
            if (par == T.GRIS).any() else None,
            "hu_lesion": round(float(np.median(N.to_hu(img.astype(np.float32))[les > 0])), 1)
            if les.any() else None}
    except Exception:
        return cid, "FAIL: " + traceback.format_exc(limit=2).replace("\n", " | "), {}


def construir(workers, limite=0):
    jobs = [(s, f.stem) for s in ("train", "val")
            for f in sorted((IMG2D / s).glob("*.npz"))]
    if limite:
        jobs = jobs[:limite]
    print(f"{len(jobs)} casos, {workers} workers -> {OUT}", flush=True)

    rep, malos = {}, 0
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_uno, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            cid, estado, st = f.result()
            rep[cid] = st if estado == "ok" else {"error": estado}
            if estado.startswith("FAIL"):
                malos += 1
                print(f"[{i}/{len(jobs)}] {cid}: {estado}", flush=True)
            elif i % 20 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {cid}: {estado} {st}", flush=True)

    OUT.mkdir(exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    ok = [r for r in rep.values() if "error" not in r and r]
    if ok:
        for k in ("encefalo_%", "lesion_vox"):
            v = np.array([r[k] for r in ok])
            print(f"  {k:12s} mediana {np.median(v):8.1f}  rango [{v.min():.1f}, {v.max():.1f}]")
        gl = [(r["hu_gris"], r["hu_lesion"]) for r in ok
              if r.get("hu_gris") is not None and r.get("hu_lesion") is not None]
        if gl:
            g, l = np.array(gl).T
            print(f"  contraste gris-lesion mediana {np.median(g - l):+.1f} HU "
                  f"(gris {np.median(g):.1f}, lesion {np.median(l):.1f})")
    print(f"\n{len(ok)} ok, {malos} con error")


def fases():
    import qc_datos as Q
    rep = {}
    for f in sorted(OUT.glob("*/*.npz")):
        d = np.load(f)
        c = Q.contraste_espejo(N.to_hu(d["img"].astype(np.float32)), d["les"], d["tis"])
        rep[f.stem] = {"contraste": None if not np.isfinite(c) else round(float(c), 2),
                       "clase": int(N.fase_de(c)),
                       "lesion_vox": int(d["les"].sum())}
    (OUT / "conspicuidad.json").write_text(json.dumps(rep, indent=1))
    import collections
    c = collections.Counter(r["clase"] for r in rep.values())
    print(f"{len(rep)} casos -> {OUT / 'conspicuidad.json'}")
    for k in sorted(c):
        print(f"  {k} {N.LES_NAMES.get(k, 'sin lesion'):9s} {c[k]:4d} casos"
              f"   ({N.FASE_CLINICA.get(k, '-')})")


def stats():
    fs = sorted(OUT.glob("*/*.npz"))
    if not fs:
        raise SystemExit("no hay datos: corre primero `python datos.py`")
    s = n = ss = 0.0
    for f in fs:
        x = np.load(f)["img"].astype(np.float32).ravel()
        s += x.sum(); ss += (x * x).sum(); n += x.size
    mu = s / n
    print(f"{len(fs)} casos | NORM_MU, NORM_SD = {mu:.4f}, {np.sqrt(ss / n - mu * mu):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limite", type=int, default=0, help="solo N casos (prueba)")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--fases", action="store_true")
    a = ap.parse_args()
    if a.stats:
        stats()
    elif a.fases:
        fases()
    else:
        construir(a.workers, a.limite)
