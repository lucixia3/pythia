"""Paints the NCCT of the same patient from the label map."""
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import common_ncct as N
import model_ncct as M
import infarto as I
from common_ncct import C, T

DEV = "cuda"

HU_HUESO, HU_HUESO_SD = 950.0, 180.0
HU_BLANDO, HU_BLANDO_SD = 42.0, 12.0
HU_AIRE = -1000.0


def _guardar(path, arr, aff, ventana):
    im = nib.Nifti1Image(np.asarray(arr), aff)
    im.header["cal_min"], im.header["cal_max"] = ventana
    nib.save(im, str(path))


def cargar_paciente(cta=None, caso=None):
    if cta:
        p = Path(cta)
        def _m(suf):
            f = Path(str(p).replace(".nii.gz", suf))
            if not f.exists():
                raise SystemExit(f"falta {f.name}: regenera la CTA con la version "
                                 f"de generate.py que guarda los mapas")
            return nib.load(f).get_fdata().astype(np.uint8)
        im = nib.load(p)
        return (_m("_sem.nii.gz"), _m("_tis.nii.gz"), _m("_par.nii.gz"),
                im.affine, im.get_fdata().astype(np.float32))
    d = np.load(caso)
    return d["sem"], d["tis"], d["par"], d["affine"], None


def rellena_tejido(sem, tis, par):
    hueco = (sem == C.SOFT) & (tis == T.NONE)
    if not hueco.any():
        return tis, par
    _, ind = ndi.distance_transform_edt(tis == T.NONE, return_indices=True)
    ix = tuple(i[hueco] for i in ind)
    tis, par = tis.copy(), par.copy()
    tis[hueco], par[hueco] = tis[ix], par[ix]
    return tis, par


def intracraneal(sem, tis):
    dentro = ndi.binary_fill_holes(
        ndi.binary_closing((tis == T.ENCEFALO) | (tis == T.LCR), iterations=2,
                           border_value=1))
    ves = ((sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)) | \
        (sem == C.ANEURYSM) | (sem == C.THROMBUS)
    return dentro | (ves & ndi.binary_dilation(dentro, iterations=3))


def aplana_z(hu, tis, par, sigma=6.0):
    enc = tis == T.ENCEFALO
    g, b = par == T.GRIS, par == T.BLANCA
    if g.sum() < 500 or b.sum() < 500:
        return hu
    mg, mb = np.median(hu[g]), np.median(hu[b])

    obs = np.full(hu.shape[2], np.nan)
    esp = np.full(hu.shape[2], np.nan)
    for z in range(hu.shape[2]):
        m = enc[:, :, z]
        if m.sum() < 500:
            continue
        gz, bz = g[:, :, z].sum(), b[:, :, z].sum()
        if gz + bz < 200:
            continue
        obs[z] = np.median(hu[:, :, z][m])
        esp[z] = (gz * mg + bz * mb) / (gz + bz)
    ok = np.isfinite(obs)
    if ok.sum() < 10:
        return hu
    d = np.zeros(hu.shape[2], np.float32)
    d[ok] = obs[ok] - esp[ok]
    d[ok] -= np.median(d[ok])
    idx = np.arange(hu.shape[2])
    d = np.interp(idx, idx[ok], d[ok])
    d = ndi.gaussian_filter1d(d, sigma)
    return hu - d[None, None, :] * enc


GRANO_MU, GRANO_SD, GRANO_LIM = 1.00, 0.15, (0.7, 1.35)


def grano(hu, tis, rng, sigma=None):
    s = float(np.clip(rng.normal(GRANO_MU, GRANO_SD), *GRANO_LIM)) if sigma is None         else float(sigma)
    if s <= 0.05:
        return hu, 0.0
    enc = (tis == T.ENCEFALO) | (tis == T.LCR)
    return np.where(enc, ndi.gaussian_filter(hu, s), hu), round(s, 2)


SURCOS_OBJ, SURCOS_BANDA, SURCOS_THR = 0.13, 10, (20.0, 34.0)


def realza_surcos(cta, tis, par, objetivo=SURCOS_OBJ, banda=SURCOS_BANDA):
    dentro = (tis == T.ENCEFALO) | (tis == T.LCR)
    n = int(dentro.sum())
    if n < 1000 or float((tis == T.LCR).sum()) / n >= objetivo:
        return tis, par, 0.0
    cortical = dentro & (ndi.distance_transform_edt(dentro) < banda)
    suave = ndi.median_filter(np.clip(cta, -50, 200), size=3)
    lo, hi = SURCOS_THR
    mejor = None
    for _ in range(12):
        t = 0.5 * (lo + hi)
        m = cortical & (tis == T.ENCEFALO) & (suave < t)
        f = float(((tis == T.LCR) | m).sum()) / n
        mejor = (t, m)
        if f < objetivo:
            lo = t
        else:
            hi = t
    t, m = mejor
    m = ndi.binary_opening(m, iterations=1)
    tis, par = tis.copy(), par.copy()
    tis[m] = T.LCR
    par[m] = 0
    return tis, par, round(float(t), 1)


def componer(hu, sem, tis, cabeza, rng):
    dentro = intracraneal(sem, tis)
    if cabeza is not None:
        out = cabeza.copy()
        ves = ((sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)) | \
            (sem == C.ANEURYSM) | (sem == C.THROMBUS)
        cerca_hueso = ndi.binary_dilation(sem == C.BONE, iterations=2)
        apagar = (~dentro & (sem != C.BONE) & ~cerca_hueso
                  & (ves | ((out > 150) & (out < 400))))
        if apagar.any():
            out[apagar] = HU_BLANDO + rng.normal(0, HU_BLANDO_SD, int(apagar.sum()))
    else:
        out = np.full(hu.shape, HU_AIRE, np.float32)
        hueso = sem == C.BONE
        out[hueso] = HU_HUESO + rng.normal(0, HU_HUESO_SD, int(hueso.sum()))
        blando = (tis == T.EXTRA)
        out[blando] = HU_BLANDO + rng.normal(0, HU_BLANDO_SD, int(blando.sum()))
    out[dentro] = hu[dentro]
    return out


def generar(cta=None, caso=None, variant="CoW completo", artery=None, frac=0.5,
            fase=N.EVIDENTE, seed=0, steps=50, ckpt="ncct_best.pt", out=None,
            net=None, guidance=1.6):
    rng = np.random.default_rng(seed)
    sem, tis, par, aff, cabeza = cargar_paciente(cta, caso)

    les, det = I.mascara(sem, tis, aff, variant, artery, frac, fase, seed=seed)

    if net is None:
        ck = torch.load(N.ROOT / "ckpt" / ckpt, map_location=DEV, weights_only=False)
        net = M.build().to(DEV)
        net.load_state_dict(ck["model"])
        net.eval()
        print(f"pintor de NCCT: {ckpt}, epoca {ck['epoch']+1}, val {ck.get('val', float('nan')):.4f}")

    sem_ncct = M.sin_vasos(sem)
    tis_p, par_p = rellena_tejido(sem_ncct, tis, par)
    tis_p, par_p = T.recorta_cuello(sem_ncct, tis_p, par_p)
    thr_s = 0.0
    if cabeza is not None:
        tis_p, par_p, thr_s = realza_surcos(cabeza, tis_p, par_p)
    x = M.sample(net, M.sampler(), sem_ncct, DEV, tis=tis_p, par=par_p, les=les,
                 steps=steps, seed=seed, guidance=guidance, overlap=(0.5, 0.5, 0.75),
                 progress=lambda i, n: print(f"  paso {i}/{n}", flush=True))
    hu = aplana_z(N.to_hu(x), tis_p, par_p)
    hu, s_grano = grano(hu, tis_p, rng)
    hu = componer(hu, sem, tis_p, cabeza, rng)

    out = Path(out or N.ROOT / "out" / f"ncct_{artery or 'sin-oclusion'}.nii.gz")
    out.parent.mkdir(parents=True, exist_ok=True)
    _guardar(out, hu.astype(np.float32), aff, ventana=(0.0, 80.0))
    _guardar(str(out).replace(".nii.gz", "_les.nii.gz"), les.astype(np.int16), aff,
             ventana=(0.0, 4.0))
    det["guidance"] = guidance
    det["grano"] = s_grano
    det["umbral_surcos"] = thr_s
    det["salida"] = str(out)
    det["paciente"] = cta or caso
    print(json.dumps(det, indent=1, ensure_ascii=False))
    return hu, les, det


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cta", help="volumen de cta_gen (usa sus mapas y su cabeza)")
    g.add_argument("--caso", help="npz con sem/tis/par/affine")
    ap.add_argument("--variant", default="CoW completo")
    ap.add_argument("--artery", default=None)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--fase", type=int, default=N.EVIDENTE,
                    help="1 oculto | 2 sutil | 3 evidente | 4 marcado")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--ckpt", default="ncct_best.pt")
    ap.add_argument("--guidance", type=float, default=1.6,
                    help="amplifica la condicion de LESION en el muestreo. Ver la "
                         "tabla medida en el docstring del modulo. 1.6 = centro del "
                         "rango real de la clase 'marcado'")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    generar(a.cta, a.caso, a.variant, a.artery, a.frac, a.fase, a.seed, a.steps,
            a.ckpt, a.out, guidance=a.guidance)


if __name__ == "__main__":
    main()
