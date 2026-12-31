from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ / "cta_gen"))
import tejidos as T

MOD = Path(str(_R.MODELOS))
ISLES = Path(str(_R.REPO / "ncct_gen/datos"))
DATOS = AQUI / "datos"
SHAPE = (128, 128, 96)
MM = 1.2
NC = 6
AIRE, EXTRA, HUESO, LCR, GRIS, BLANCA = range(6)
NOMBRES = ["aire", "extracraneal", "hueso", "lcr", "gris", "blanca"]
HU_AIRE, HU_HUESO = -300.0, 300.0


def clases_isles(d):
    y = np.zeros(d["tis"].shape, np.uint8)
    y[d["tis"] == T.EXTRA] = EXTRA
    y[d["sem"] == 2] = HUESO
    y[d["tis"] == T.LCR] = LCR
    e = d["tis"] == T.ENCEFALO
    y[e] = GRIS
    y[e & (d["par"] == T.BLANCA)] = BLANCA
    return y


def a_12mm(y06):
    oh = np.stack([(y06 == k) for k in range(NC)]).astype(np.float32)
    s = oh.reshape(NC, SHAPE[0], 2, SHAPE[1], 2, SHAPE[2], 2).mean((2, 4, 6))
    return s.argmax(0).astype(np.uint8)


def isles():
    DATOS.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        ys, ids = [], []
        for f in sorted(glob.glob(str(ISLES / split / "*.npz"))):
            ys.append(a_12mm(clases_isles(np.load(f)))); ids.append(Path(f).stem)
        np.savez_compressed(DATOS / f"isles_{split}.npz", y=np.stack(ys), ids=np.array(ids))
        print(f"isles {split}: {len(ys)}", flush=True)


def plantilla():
    y = np.load(DATOS / "isles_train.npz")["y"]
    intra = (y >= LCR).astype(np.float32).mean(0)
    np.save(DATOS / "plantilla_intra.npy", intra)
    print("plantilla intracraneal: volumen medio", float((intra > 0.5).sum() * MM ** 3 / 1000), "ml")


def _lee_ras(im):
    import SimpleITK as sitk
    sp_out = (MM, MM, MM)
    size = [int(round(s * p / MM)) for s, p in zip(im.GetSize(), im.GetSpacing())]
    r = sitk.ResampleImageFilter()
    r.SetOutputSpacing(sp_out); r.SetSize(size)
    r.SetOutputDirection(im.GetDirection()); r.SetOutputOrigin(im.GetOrigin())
    r.SetInterpolator(sitk.sitkLinear); r.SetDefaultPixelValue(-1024)
    im2 = r.Execute(im)
    im3 = sitk.DICOMOrient(im2, "LPS")
    a = sitk.GetArrayFromImage(im3).astype(np.float32)
    return a.transpose(2, 1, 0)[::-1, ::-1, :].copy()


def _segmenta(net, hu, dentro, dev):
    import torch
    sys.path.insert(0, str(_R.REPO / "segmentador_tejidos"))
    import prep_cq500 as Q
    cb = Q._caja(dentro, margen=2)
    p = np.zeros(hu.shape, np.uint8)
    if cb is None:
        return p
    vb = hu[cb]
    zb = [128 / s for s in vb.shape]
    xb = np.clip(ndi.zoom(vb, zb, order=1) / 80.0 * 2 - 1, -1.2, 1.2)
    with torch.no_grad():
        pb = net(torch.from_numpy(xb.astype(np.float32))[None, None].to(dev)).argmax(1)[0].cpu().numpy()
    pb = ndi.zoom(pb.astype(np.uint8), [s / 128 for s in vb.shape], order=0)
    sub = tuple(slice(0, min(a, b)) for a, b in zip(pb.shape, vb.shape))
    tmp = np.zeros(vb.shape, np.uint8); tmp[sub] = pb[sub]
    p[cb] = tmp
    return p


def clases_cq500(hu, dentro, p):
    LCR4, GRIS4, BLANCA4 = 1, 2, 3
    y = np.full(hu.shape, EXTRA, np.uint8)
    y[hu <= HU_AIRE] = AIRE
    y[hu >= HU_HUESO] = HUESO
    y[dentro] = GRIS
    y[dentro & (p == LCR4)] = LCR
    y[dentro & (p == BLANCA4)] = BLANCA
    cab = ndi.binary_fill_holes(ndi.binary_closing(y != AIRE, iterations=2))
    lab, n = ndi.label(cab)
    if n > 1:
        t = np.bincount(lab.ravel()); t[0] = 0
        y[lab != t.argmax()] = AIRE
    return y


def _mat(x):
    return Rotation.from_euler("xyz", x[:3], degrees=True).as_matrix(), np.asarray(x[3:6])


def _warp(vol, R, t, shape, order, cval):
    c_fix = (np.array(shape) - 1) / 2.0
    c_mov = (np.array(vol.shape) - 1) / 2.0
    off = c_mov + t - R @ c_fix
    return ndi.affine_transform(vol, R, offset=off, output_shape=shape, order=order, cval=cval)


def registra(intra_mov, tpl):
    tpl2 = ndi.zoom(tpl, 0.5, order=1) > 0.5
    mov2 = ndi.zoom(intra_mov.astype(np.float32), 0.5, order=1)
    sh2 = tpl2.shape

    def coste(x):
        R, t = _mat(x)
        w = _warp(mov2, R, t / 2.0, sh2, 1, 0.0) > 0.5
        return -2 * (w & tpl2).sum() / (w.sum() + tpl2.sum() + 1e-9)

    cm = np.array(ndi.center_of_mass(intra_mov)) - (np.array(intra_mov.shape) - 1) / 2.0
    ct = np.array(ndi.center_of_mass(tpl > 0.5)) - (np.array(tpl.shape) - 1) / 2.0
    base = cm - ct
    mejor = None
    for dz in np.arange(-30, 31, 6):
        x0 = np.r_[0, 0, 0, base + [0, 0, dz]]
        c = coste(x0)
        if mejor is None or c < mejor[0]:
            mejor = (c, x0)
    r = minimize(coste, mejor[1], method="Powell",
                 options={"xtol": 0.05, "ftol": 1e-4, "maxiter": 4000})
    return r.x, -r.fun


def _lee_uno(args):
    p, dirs, cache = args
    sys.path.insert(0, str(_R.REPO / "segmentador_tejidos"))
    import prep_cq500 as Q
    nombre = p.split()[0] if " " in p else p
    if (cache / f"{nombre}.npz").exists() or (cache / f"{nombre}.malo").exists():
        return nombre, "ya"
    try:
        m, _ = Q.mejor_serie([Path(d) for d in dirs])
        if m is None:
            (cache / f"{nombre}.malo").write_text("sin serie sin contraste"); return nombre, "malo"
        hu = _lee_ras(m[1])
        dentro = Q.intracraneal(hu.transpose(2, 1, 0)).transpose(2, 1, 0)
        if dentro.sum() * MM ** 3 / 1000 < 800:
            (cache / f"{nombre}.malo").write_text("intracraneal < 800 ml"); return nombre, "malo"
        np.savez_compressed(cache / f"{nombre}.npz", hu=hu.astype(np.float16), dentro=dentro, serie=m[0])
        return nombre, "ok"
    except Exception as e:
        (cache / f"{nombre}.malo").write_text(repr(e)); return nombre, f"FALLO {e!r}"


def cq500_lee(workers=10):
    from multiprocessing import Pool
    sys.path.insert(0, str(_R.REPO / "segmentador_tejidos"))
    import prep_cq500 as Q
    cache = DATOS / "cq500_hu"; cache.mkdir(parents=True, exist_ok=True)
    mapa = Q.estudios(Q.CQ500)
    tareas = [(p.parent.name, [str(d) for d in mapa[p]], cache) for p in sorted(mapa)]
    with Pool(workers) as pool:
        for i, (n, st) in enumerate(pool.imap_unordered(_lee_uno, tareas), 1):
            print(f"[{i}/{len(tareas)}] {n}: {st}", flush=True)


def cq500(n=None):
    import torch
    sys.path.insert(0, str(_R.REPO / "segmentador_tejidos")); sys.path.insert(0, str(_R.REPO / "segmentador_tejidos"))
    from train_seg import UNet3D, DEV
    tpl = np.load(DATOS / "plantilla_intra.npy")
    ck = torch.load(_R.REPO / "segmentador_tejidos" / "ckpt" / "seg_best.pt", map_location=DEV, weights_only=False)
    net = UNet3D(24).to(DEV); net.load_state_dict(ck["model"]); net.eval()
    cache = sorted((DATOS / "cq500_hu").glob("*.npz"))
    cache = cache[:n] if n else cache
    out = DATOS / "cq500_v2"; out.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(cache, 1):
        nombre = f.stem
        if (out / f"{nombre}.npz").exists() or (out / f"{nombre}.malo").exists():
            continue
        t0 = time.time()
        try:
            c = np.load(f)
            hu, dentro = c["hu"].astype(np.float32), c["dentro"]
            m = (str(c["serie"]),)
            y = clases_cq500(hu, dentro, _segmenta(net, hu, dentro, DEV))
            x, dice = registra(y >= LCR, tpl)
            R, tt = _mat(x)
            yc = _warp(y, R, tt, SHAPE, 0, AIRE).astype(np.uint8)
            np.savez_compressed(out / f"{nombre}.npz", y=yc, dice=dice, param=x, serie=m[0])
            print(f"[{i}/{len(cache)}] {nombre}: Dice registro {dice:.3f}  {time.time() - t0:.0f} s", flush=True)
        except Exception as e:
            (out / f"{nombre}.malo").write_text(repr(e))
            print(f"[{i}/{len(cache)}] {nombre}: FALLO {e!r}", flush=True)


def junta(dice_min=0.85):
    tr = np.load(DATOS / "isles_train.npz"); va = np.load(DATOS / "isles_val.npz")
    cq = sorted((DATOS / "cq500_v2").glob("*.npz"))
    cq_ok = [f for f in cq if float(np.load(f)["dice"]) >= dice_min]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(cq_ok)); nv = int(round(0.1 * len(cq_ok)))
    cq_val = {cq_ok[i].stem for i in perm[:nv]}
    ys, ids, split, fuente = [], [], [], []
    for y, i in zip(tr["y"], tr["ids"]):
        ys.append(y); ids.append(str(i)); split.append("train"); fuente.append("isles")
    for y, i in zip(va["y"], va["ids"]):
        ys.append(y); ids.append(str(i)); split.append("val"); fuente.append("isles")
    for f in cq_ok:
        ys.append(np.load(f)["y"]); ids.append(f.stem)
        split.append("val" if f.stem in cq_val else "train"); fuente.append("cq500")
    np.savez_compressed(DATOS / "aprendida_128.npz", y=np.stack(ys), ids=np.array(ids),
                        split=np.array(split), fuente=np.array(fuente))
    meta = {"shape": SHAPE, "mm": MM, "clases": NOMBRES, "dice_min_registro": dice_min,
            "n": {f"{s}/{q}": int(sum(1 for a, b in zip(split, fuente) if a == s and b == q))
                  for s in ("train", "val") for q in ("isles", "cq500")},
            "cq500_descartados_registro": len(cq) - len(cq_ok),
            "cq500_sin_serie": len(list((DATOS / "cq500_v2").glob("*.malo")))}
    (DATOS / "aprendida_128_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paso", choices=["isles", "plantilla", "cq500_lee", "cq500", "junta"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    {"isles": isles, "plantilla": plantilla, "cq500_lee": lambda: cq500_lee(a.workers),
     "cq500": lambda: cq500(a.n), "junta": junta}[a.paso]()
