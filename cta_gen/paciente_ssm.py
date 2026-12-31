import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

import common as C
import tejidos as T

ROOT = Path(__file__).parent
MODELO = ROOT / "ckpt" / "paciente_ssm.npz"
COARSE = (48, 48, 36)
SIGMA = 3.0


def _dens_cabeza(tis):
    cab = ((tis > 0) & (tis != T.AIRE)).astype(np.float32)
    return ndi.gaussian_filter(cab, SIGMA)


def _registrar(args):
    import SimpleITK as sitk
    f_sub, tpl_dens = args
    try:
        d = np.load(f_sub)
        if "tis" not in d:
            return f_sub.stem, None
        sub = _dens_cabeza(d["tis"])
        fixed = sitk.GetImageFromArray(sub)
        moving = sitk.GetImageFromArray(tpl_dens)
        dem = sitk.DemonsRegistrationFilter()
        dem.SetNumberOfIterations(60); dem.SetStandardDeviations(2.0)
        disp = sitk.GetArrayFromImage(dem.Execute(fixed, moving))
        z = [COARSE[i] / disp.shape[i] for i in range(3)] + [1]
        return f_sub.stem, ndi.zoom(disp, z, order=1).astype(np.float32)
    except Exception:
        return f_sub.stem, None


def fit(workers, modos):
    files = sorted((ROOT / "sem" / "topaneu").glob("*.npz"))
    lcr = {}
    for f in files:
        d = np.load(f)
        lcr[f.stem] = int((d["tis"] == T.LCR).sum()) if "tis" in d else 0
    tpl_f = max(files, key=lambda f: lcr[f.stem])
    dt = np.load(tpl_f)
    tpl_dens = _dens_cabeza(dt["tis"])
    print(f"plantilla: {tpl_f.stem} ({lcr[tpl_f.stem]} vox de LCR)", flush=True)

    campos = []
    with ProcessPoolExecutor(workers) as ex:
        for k, (stem, campo) in enumerate(ex.map(_registrar,
                                          [(f, tpl_dens) for f in files]), 1):
            if campo is None:
                print(f"  [{k}/{len(files)}] {stem} FALLO", flush=True); continue
            campos.append(campo.ravel())
            if k % 10 == 0 or k == len(files):
                print(f"  [{k}/{len(files)}] {stem}", flush=True)

    X = np.stack(campos)
    media = X.mean(0)
    U, S, Vt = np.linalg.svd(X - media, full_matrices=False)
    modos = min(modos, Vt.shape[0])
    var = (S[:modos] ** 2) / (len(X) - 1)
    print(f"\nPCA: {len(X)} pacientes, {modos} modos = "
          f"{100*var.sum()/((S**2/(len(X)-1)).sum()):.0f}% varianza", flush=True)

    (ROOT / "ckpt").mkdir(exist_ok=True)
    np.savez_compressed(MODELO, media=media, comp=Vt[:modos], var=var,
                        coarse=np.array(COARSE), tpl_sem=dt["sem"], tpl_tis=dt["tis"],
                        tpl_par=dt["par"], tpl_stem=tpl_f.stem)
    print(f"modelo -> {MODELO}", flush=True)


def muestrear(rng, n_modos=None, escala=1.4, base_aleatoria=True, ventriculo=True,
              escala_cabeza=True):
    d = np.load(MODELO)
    media, comp, var, coarse = d["media"], d["comp"], d["var"], tuple(d["coarse"])
    if base_aleatoria:
        files = sorted((ROOT / "sem" / "topaneu").glob("*.npz"))
        bd = np.load(files[rng.integers(len(files))])
        sem, tis, par = bd["sem"].copy(), bd["tis"].copy(), bd["par"].copy()
    else:
        sem, tis = d["tpl_sem"].copy(), d["tpl_tis"].copy()
        par = (d["tpl_par"] if "tpl_par" in d else
               np.load(ROOT / "sem" / "topaneu" / f"{d['tpl_stem']}.npz")["par"]).copy()

    K = comp.shape[0] if n_modos is None else min(n_modos, comp.shape[0])
    alpha = rng.normal(0, 1, K).clip(-2.5, 2.5) * escala
    campo = (media + ((alpha * np.sqrt(var[:K]))[:, None] * comp[:K]).sum(0)
             ).reshape(*coarse, 3)
    z = [sem.shape[i] / coarse[i] for i in range(3)] + [1]
    disp = ndi.zoom(campo, z, order=1)
    el = [ndi.gaussian_filter(rng.normal(0, 1, coarse), 2.5) for _ in range(3)]
    disp = disp + np.stack([ndi.zoom(el[i], z[:3], order=1) for i in range(3)],
                           -1) * (2.5 * escala)
    idx = np.indices(sem.shape, dtype=np.float32)
    if escala_cabeza:
        c = [(s - 1) / 2 for s in sem.shape]
        fac = rng.uniform(0.82, 1.20, 3)
        co = [c[i] + (idx[i] + disp[..., i] - c[i]) / fac[i] for i in range(3)]
    else:
        co = [idx[i] + disp[..., i] for i in range(3)]
    sem = ndi.map_coordinates(sem, co, order=0, mode="nearest").astype(sem.dtype)
    tis = ndi.map_coordinates(tis, co, order=0, mode="nearest").astype(tis.dtype)
    par = ndi.map_coordinates(par, co, order=0, mode="nearest").astype(par.dtype)

    if ventriculo:
        k = int(rng.integers(-3, 6))
        lcr = tis == T.LCR
        if k > 0:
            crece = ndi.binary_dilation(lcr, iterations=k) & (tis == T.ENCEFALO)
            tis[crece] = T.LCR
            par[crece] = T.NADA
        elif k < 0:
            queda = ndi.binary_erosion(lcr, iterations=-k)
            recupera = lcr & ~queda
            tis[recupera] = T.ENCEFALO
            par[recupera] = T.BLANCA

    kb = int(rng.integers(-1, 3))
    if kb > 0:
        crece = ndi.binary_dilation(sem == C.BONE, iterations=kb) & (sem == C.SOFT)
        sem[crece] = C.BONE
    elif kb < 0:
        queda = ndi.binary_erosion(sem == C.BONE, iterations=-kb)
        sem[(sem == C.BONE) & ~queda] = C.SOFT

    if rng.random() < 0.5:
        sem, tis, par = sem[::-1].copy(), tis[::-1].copy(), par[::-1].copy()
        v = (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)
        sem[v] = C.VESSEL0 + C.LR_SWAP[sem[v] - C.VESSEL0 + 1] - 1
    return sem, tis, par


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pf = sub.add_parser("fit"); pf.add_argument("--workers", type=int, default=4)
    pf.add_argument("--modos", type=int, default=20)
    a = ap.parse_args()
    if a.cmd == "fit":
        fit(a.workers, a.modos)


if __name__ == "__main__":
    main()
