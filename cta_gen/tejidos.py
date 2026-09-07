"""Splits SOFT into brain / extracranial / CSF and grey / white matter."""
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import common as C

_ROOT = Path(__file__).parent

NONE, ENCEFALO, EXTRA, LCR, AIRE = 0, 1, 2, 3, 4
N_TIS = 5

TIS_NAMES = {ENCEFALO: "encefalo", EXTRA: "extracraneal", LCR: "lcr", AIRE: "aire"}

NADA, GRIS, BLANCA, WMH, CALCIO = 0, 1, 2, 3, 4
N_PAR = 5
N_CLASSES_IN = C.N_CLASSES + (N_TIS - 1) + (N_PAR - 1)

PAR_NAMES = {GRIS: "gris", BLANCA: "blanca", WMH: "wmh", CALCIO: "calcio"}

LCR_HU = 18.0
LCR_MEDIANA = 5
LCR_MIN_VOX = 150
CIERRE = 3
APERTURA = 7


def _bola(r):
    z, y, x = np.ogrid[-r:r + 1, -r:r + 1, -r:r + 1]
    return (z * z + y * y + x * x) <= r * r


def _semilla_cow(sem):
    v = (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)
    core = np.isin(sem.astype(np.int16) - C.VESSEL0 + 1, C.COW_CORE) & v
    m = core if core.sum() > 50 else v
    if m.sum() == 0:
        return None
    return tuple(np.array(np.nonzero(m)).mean(axis=1).round().astype(int))


def intracraneal(sem, aire, semilla=None):
    hueso = sem == C.BONE
    cerrado = ndi.binary_closing(hueso, structure=_bola(CIERRE))
    dentro = ~cerrado & ~aire

    if semilla is None:
        semilla = _semilla_cow(sem)
    if semilla is None:
        return np.zeros_like(hueso)

    b = _bola(APERTURA)
    nucleo = ndi.binary_erosion(dentro, structure=b)
    lab, n = ndi.label(nucleo)
    if n == 0:
        return dentro
    l0 = lab[semilla]
    if l0 == 0:
        _, idx = ndi.distance_transform_edt(lab == 0, return_indices=True)
        l0 = lab[tuple(i[semilla] for i in idx)]
    if l0 == 0:
        return dentro
    return ndi.binary_dilation(lab == l0, structure=b) & dentro


def _lcr(hu, intra):
    suave = ndi.median_filter(hu, size=LCR_MEDIANA)
    m = intra & (suave < LCR_HU)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    cuenta = np.bincount(lab.ravel())
    cuenta[0] = 0
    return np.isin(lab, np.nonzero(cuenta >= LCR_MIN_VOX)[0])


def derivar(hu, sem, semilla=None):
    tis = np.zeros(sem.shape, np.uint8)
    soft = sem == C.SOFT
    aire = hu <= C.AIR_HU
    intra = intracraneal(sem, aire, semilla)
    tis[soft & intra] = ENCEFALO
    tis[soft & ~intra] = EXTRA
    tis[soft & _lcr(hu, intra)] = LCR
    tis[soft & aire] = AIRE
    return tis


def recorta_cuello(sem, tis, par=None, thr=0.20, anillo=12, min_vox=300):
    enc = tis == ENCEFALO
    if not enc.any():
        return (tis, par) if par is not None else tis
    z0 = None
    for z in range(enc.shape[2]):
        m = enc[:, :, z]
        if m.sum() < min_vox:
            continue
        ring = ndi.binary_dilation(m, iterations=anillo) & ~ndi.binary_dilation(m, iterations=2)
        if ring.sum() and float((sem[:, :, z][ring] == C.BONE).mean()) >= thr:
            z0 = z
            break
    if z0 is None or z0 == 0:
        return (tis, par) if par is not None else tis
    fuera = enc.copy()
    fuera[:, :, z0:] = False
    tis = tis.copy()
    tis[fuera] = EXTRA
    if par is None:
        return tis
    par = par.copy()
    par[fuera] = NADA
    return tis, par


def resumen(tis):
    n = tis.size
    return {v: round(100.0 * float((tis == k).sum()) / n, 2)
            for k, v in TIS_NAMES.items()}


PAR_SIGMA = 1.5
PAR_RANGO = (15.0, 55.0)
PAR_THR_DEF = 32.0
PAR_SEP_MIN = 6.0
PAR_FRAC = (0.30, 0.50)
PAR_FRAC_DEF = 0.40
PAR_MIN_VOX = 100
CAL_HU = 130.0
CAL_VOX = (3, 500)
WMH_DELTA = 6.0
WMH_DIST = 15
WMH_HONDO = 8
WMH_MIN_VOX = 50


def _otsu(v, lo, hi, bins=160):
    v = v[(v >= lo) & (v <= hi)]
    if v.size < 1000:
        return None
    h, bordes = np.histogram(v, bins=bins, range=(lo, hi))
    centros = (bordes[:-1] + bordes[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    s0 = np.cumsum(h * centros)
    with np.errstate(invalid="ignore", divide="ignore"):
        m0 = s0 / w0
        m1 = (s0[-1] - s0) / w1
        inter = w0 * w1 * (m0 - m1) ** 2
    inter[~np.isfinite(inter)] = 0
    return float(centros[int(np.argmax(inter))])


def _quita_pequenas(m, min_vox):
    lab, n = ndi.label(m)
    if n == 0:
        return m
    cuenta = np.bincount(lab.ravel())
    cuenta[0] = 0
    return np.isin(lab, np.nonzero(cuenta >= min_vox)[0])


def derivar_par(hu, sem, tis):
    par = np.zeros(sem.shape, np.uint8)
    enc = tis == ENCEFALO
    if enc.sum() < 5000:
        return par

    med = float(np.median(hu[enc]))
    suave = ndi.gaussian_filter(np.where(enc, hu, med).astype(np.float32), PAR_SIGMA)

    v = suave[enc]
    thr = _otsu(v, *PAR_RANGO)
    if thr is None or not (PAR_FRAC[0] <= float((v < thr).mean()) <= PAR_FRAC[1]):
        thr = float(np.quantile(v, PAR_FRAC_DEF))
    blanca = enc & (suave < thr)
    gris = enc & ~blanca
    if (blanca.sum() < 1000 or gris.sum() < 1000 or
            abs(np.median(suave[gris]) - np.median(suave[blanca])) < PAR_SEP_MIN):
        blanca = enc & (suave < PAR_THR_DEF)
        gris = enc & ~blanca

    blanca = ndi.median_filter(blanca, size=3) & enc
    blanca = _quita_pequenas(blanca, PAR_MIN_VOX)
    gris = _quita_pequenas(enc & ~blanca, PAR_MIN_VOX)
    blanca = enc & ~gris

    par[gris] = GRIS
    par[blanca] = BLANCA

    if (tis == LCR).any():
        d_lcr = ndi.distance_transform_edt(tis != LCR)
        d_borde = ndi.distance_transform_edt(enc)
        wmh = (blanca & (suave < np.median(suave[blanca]) - WMH_DELTA)
               & (d_lcr < WMH_DIST) & (d_borde > WMH_HONDO))
        par[_quita_pequenas(wmh, WMH_MIN_VOX)] = WMH

    ves = (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)
    lejos = ~ndi.binary_dilation(ves | (sem == C.BONE), iterations=2)
    lab, n = ndi.label(enc & lejos & (hu > CAL_HU))
    if n:
        cuenta = np.bincount(lab.ravel())
        cuenta[0] = 0
        ok = np.nonzero((cuenta >= CAL_VOX[0]) & (cuenta <= CAL_VOX[1]))[0]
        par[np.isin(lab, ok)] = CALCIO
    return par


def resumen_par(hu, par):
    r = {}
    for k, v in PAR_NAMES.items():
        m = par == k
        r[v] = round(100.0 * float(m.sum()) / par.size, 3)
        r[f"hu_{v}"] = round(float(np.median(hu[m])), 1) if m.sum() > 100 else None
    if r["hu_gris"] is not None and r["hu_blanca"] is not None:
        r["contraste"] = round(r["hu_gris"] - r["hu_blanca"], 1)
    return r


def _procesar(args):
    import os
    ds, f = args
    root = _ROOT
    try:
        d = np.load(f)
        hu = C.to_hu(np.load(root / "prep" / ds / f.name)["img"].astype(np.float32))
        sem = d["sem"].copy()
        sem[sem == C.AIR] = C.SOFT
        tis = derivar(hu, sem)
        par = derivar_par(hu, sem, tis)
        tmp = f.parent / (f.stem + ".tmp.npz")
        np.savez_compressed(tmp, sem=sem, ves=d["ves"], tis=tis, par=par,
                            affine=d["affine"], src=d["src"])
        d.close()
        os.replace(tmp, f)
        return f.stem, {"aire": round(100.0 * float((sem == C.AIR).mean()), 2),
                        **resumen(tis), **resumen_par(hu, par)}
    except Exception as e:
        return f.stem, {"error": f"{type(e).__name__}: {e}"}


def _main():
    import json
    import argparse
    from pathlib import Path
    from concurrent.futures import ProcessPoolExecutor

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ds", nargs="*", default=["topaneu", "topcow", "isles"])
    a = ap.parse_args()

    tareas = [(ds, f) for ds in a.ds
              for f in sorted((_ROOT / "sem" / ds).glob("*.npz"))]
    print(f"{len(tareas)} mapas, {a.workers} workers", flush=True)

    rep, malos = {}, 0
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (name, r) in enumerate(ex.map(_procesar, tareas), 1):
            rep[name] = r
            if "error" in r:
                malos += 1
                print(f"  [{k}/{len(tareas)}] {name}  {r['error']}", flush=True)
            elif k % 20 == 0 or k == len(tareas):
                print(f"  [{k}/{len(tareas)}] {name}  {r}", flush=True)

    (_ROOT / "sem" / "tejidos.json").write_text(json.dumps(rep, indent=1))
    ok = [r for r in rep.values() if "error" not in r]
    if ok:
        for c in ("aire", "encefalo", "extracraneal", "lcr",
                  "gris", "blanca", "wmh", "calcio"):
            v = np.array([r[c] for r in ok])
            print(f"  {c:14s} mediana {np.median(v):5.2f}%  "
                  f"rango [{v.min():.2f}, {v.max():.2f}]")
        v = np.array([r["contraste"] for r in ok if r.get("contraste") is not None])
        print(f"  {'contraste g-b':14s} mediana {np.median(v):5.1f} HU "
              f"rango [{v.min():.1f}, {v.max():.1f}]  "
              f"({int((v < PAR_SEP_MIN).sum())} casos por debajo de {PAR_SEP_MIN})")
    print(f"\n{len(ok)} ok, {malos} con error -> sem/tejidos.json")


if __name__ == "__main__":
    _main()
