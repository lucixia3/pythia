import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import SimpleITK as sitk
import torch

RAIZ = Path(__file__).resolve().parent
SEG = RAIZ
sys.path.insert(0, str(SEG))
from train_seg import UNet3D, DEV

sys.path.insert(0, str(RAIZ))
from prep import magnitudes

CQ500 = Path(str(_R.DATOS / "cq500"))
VENT = (0.0, 80.0)
MIN_CORTES, LADO = 20, 512


def estudios(raiz):
    series_dir = set()
    for f in raiz.rglob("*.dcm"):
        series_dir.add(f.parent)
    por_estudio = {}
    for d in sorted(series_dir):
        por_estudio.setdefault(d.parent, []).append(d)
    return por_estudio


def series(dirs):
    lector = sitk.ImageSeriesReader()
    out = []
    for d in dirs:
        for sid in lector.GetGDCMSeriesIDs(str(d)):
            fs = lector.GetGDCMSeriesFileNames(str(d), sid)
            if len(fs) >= MIN_CORTES:
                out.append((f"{d.name}|{sid[-12:]}", fs))
    return out


def _ruido_parenquima(v):
    m = (v > 20) & (v < 45)
    if m.sum() < 5000:
        return np.inf
    res = v - ndi.median_filter(v, size=3)
    return float(np.std(res[m]))


CONTRASTE = ("post contrast", "postcontrast", "cc sec", "angio", "cta",
             "perfusion", "perf")
SIN_CONTRASTE = ("pre contrast", "precontrast", "pre-contrast", "non contrast",
                 "noncontrast", "non-contrast", "plain", "sin contraste")


def _con_contraste(nombre, hu, dentro):
    n = nombre.lower()
    if any(t in n for t in SIN_CONTRASTE):
        return False, ""
    if any(t in n for t in CONTRASTE) or "contrast" in n:
        return True, "nombre"
    if dentro.sum() > 1000 and float((hu[dentro] > 150).mean()) > 0.010:
        return True, "medida"
    return False, ""


def mejor_serie(dirs):
    lector = sitk.ImageSeriesReader()
    mejor, mejor_k, motivos = None, None, []
    for sid, fs in series(dirs):
        try:
            lector.SetFileNames(fs)
            im = lector.Execute()
        except Exception:
            continue
        a = sitk.GetArrayFromImage(im).astype(np.float32)
        if a.shape[1] != LADO or a.shape[2] != LADO:
            continue
        centro = a[max(a.shape[0] // 2 - 2, 0):a.shape[0] // 2 + 3]
        aprox = (centro > 0) & (centro < 100)
        con, por = _con_contraste(sid, centro, aprox)
        if con:
            motivos.append(f"{sid.split('|')[0]} ({por})")
            continue
        k = _ruido_parenquima(centro)
        clave = (round(k, 2), -len(fs))
        if mejor_k is None or clave < mejor_k:
            mejor_k, mejor = clave, (sid, im, a, k)
    return mejor, motivos


def intracraneal(hu):
    dentro = np.zeros(hu.shape, bool)
    for k in range(hu.shape[0]):
        h = ndi.binary_closing(hu[k] > 300, np.ones((7, 7)))
        interior = ndi.binary_fill_holes(h) & ~h
        interior = ndi.binary_opening(interior, np.ones((5, 5)))
        lab, n = ndi.label(interior)
        if n:
            t = np.bincount(lab.ravel())
            t[0] = 0
            interior = lab == t.argmax()
        dentro[k] = interior & (hu[k] > -50) & (hu[k] < 100)
    lab, n = ndi.label(dentro)
    if n:
        t = np.bincount(lab.ravel())
        t[0] = 0
        dentro = lab == t.argmax()
    return dentro


def _caja(m, margen=3):
    ix = np.argwhere(m)
    if not len(ix):
        return None
    lo = np.maximum(ix.min(0) - margen, 0)
    hi = np.minimum(ix.max(0) + 1 + margen, m.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def segmenta(net, hu, dentro, res_seg=128, res_out=64):
    caja = _caja(dentro)
    if caja is None:
        return None
    v, d = hu[caja], dentro[caja]
    x = np.clip((v - VENT[0]) / (VENT[1] - VENT[0]) * 2 - 1, -1.2, 1.2)
    z = [res_seg / s for s in x.shape]
    xr = ndi.zoom(x.astype(np.float32), z, order=1)
    with torch.no_grad():
        o = net(torch.from_numpy(xr)[None, None].to(DEV)).argmax(1)[0].cpu().numpy()
    dr = ndi.zoom(d.astype(np.uint8), z, order=0) > 0
    o = np.where(dr, o, 0).astype(np.uint8)
    if res_out != res_seg:
        o = ndi.zoom(o, [res_out / res_seg] * 3, order=0).astype(np.uint8)
    return np.transpose(o, (2, 1, 0)).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--explora", action="store_true")
    ap.add_argument("--raiz", default=None)
    a = ap.parse_args()

    global CQ500
    if a.raiz:
        CQ500 = Path(a.raiz)
    if not CQ500.exists():
        raise SystemExit(f"no existe {CQ500} -- deja ahi la descarga descomprimida")
    print(f"explorando {CQ500} ...", flush=True)
    mapa = estudios(CQ500)
    raiz = sorted(mapa)
    print(f"{len(raiz)} estudios encontrados")
    if a.explora:
        for p in raiz[:5]:
            ss = series(mapa[p])
            print(f"  {p.parent.name}: {len(ss)} series de >={MIN_CORTES} cortes")
            for sid, fs in ss[:8]:
                print(f"     {len(fs):4d} cortes  {sid[:52]}")
        return

    ck = torch.load(SEG / "ckpt" / "seg_best.pt", map_location=DEV, weights_only=False)
    net = UNet3D(24).to(DEV)
    net.load_state_dict(ck["model"])
    net.eval()
    print(f"segmentador epoca {ck['epoch']+1}, dice {[round(x,3) for x in ck['dice']]}")

    objetivo = raiz[:a.n] if a.n else raiz
    ys, meta, malos = [], [], []
    for i, p in enumerate(objetivo, 1):
        try:
            m, descartadas = mejor_serie(mapa[p])
            if m is None:
                malos.append([p.parent.name, "sin serie utilizable"])
                continue
            sid, im, arr, ruido = m
            dentro = intracraneal(arr)
            if dentro.sum() < 20_000:
                malos.append([p.parent.name, "compartimento absurdo"])
                continue
            y = segmenta(net, arr, dentro, res_out=a.res)
            if y is None:
                malos.append([p.parent.name, "sin caja"])
                continue
            ys.append(y)
            meta.append({"i": len(ys) - 1, "src": p.parent.name, "serie": sid,
                         "cortes": int(arr.shape[0]), "ruido_kernel": round(ruido, 2),
                         "con_contraste_descartadas": descartadas,
                         "subset": "cq500"})
        except Exception as ex:
            malos.append([p.parent.name, repr(ex)[:120]])
        if i % 10 == 0:
            print(f"  {i}/{len(objetivo)}  ({len(malos)} descartados)", flush=True)

    if not ys:
        raise SystemExit(f"ningun estudio salio adelante. Primeros fallos: {malos[:5]}")
    Y = np.stack(ys)
    out = RAIZ / "datos" / f"cq500_{a.res}.npz"
    np.savez_compressed(out, y=Y)
    out.with_name(out.stem + "_meta.json").write_text(
        json.dumps({"parte": "parenquima", "fuente": "CQ500", "res": a.res,
                    "n": len(ys), "descartados": malos, "muestras": meta},
                   indent=1), encoding="utf-8")
    print(f"\n{Y.shape} -> {out}   ({len(malos)} descartados)")
    rep = [magnitudes(y) for y in Y]
    for k in rep[0]:
        v = [r[k] for r in rep]
        print(f"  {k:12s} mediana {np.median(v):8.3f}  rango [{np.min(v):.3f}, {np.max(v):.3f}]")
    print("\n  corpus de referencia:  f_lcr 0.197  f_vent 0.109  comp_blanca 95")


if __name__ == "__main__":
    main()
