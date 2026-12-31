import os
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import common_ncct as N
from common_ncct import C, T

sys.path.insert(0, str(N.CTA_GEN))
import cow_edit as E
import territorios as TE

ATLAS = Path(TE.ATLAS_DIR)
SIGMA_REG = 3.0


def _mascara_cerebro(tis):
    return ((tis == T.ENCEFALO) | (tis == T.LCR)).astype(np.float32)


def _registrar(fijo, movil):
    import SimpleITK as sitk
    f = sitk.GetImageFromArray(ndi.gaussian_filter(fijo, SIGMA_REG))
    m = sitk.GetImageFromArray(ndi.gaussian_filter(movil, SIGMA_REG))
    ini = sitk.CenteredTransformInitializer(
        f, m, sitk.Similarity3DTransform(),
        sitk.CenteredTransformInitializerFilter.MOMENTS)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMeanSquares()
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.2, seed=42)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=200,
                                    convergenceMinimumValue=1e-6,
                                    convergenceWindowSize=10)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([4, 2, 1])
    R.SetSmoothingSigmasPerLevel([2, 1, 0])
    R.SetInitialTransform(ini, inPlace=False)
    return R.Execute(f, m)


def _cerebro_atlas():
    im = nib.load(ATLAS / "atlas_territories.nii.gz")
    return np.asanyarray(im.dataobj).squeeze() > 0, im.affine


def _slab_del_atlas(aff_atlas):
    cerebro, _ = _cerebro_atlas()
    idx = np.array(np.nonzero(cerebro)).mean(axis=1)
    centro = aff_atlas[:3, :3] @ idx + aff_atlas[:3, 3]
    return C.target_affine(centro), cerebro


def atlas_a_paciente(vol_atlas, aff_atlas, tis_pac, aff_pac, orden=0, T_cache=None):
    import SimpleITK as sitk
    aff_slab, cerebro = _slab_del_atlas(aff_atlas)
    v = C.resample(vol_atlas.astype(np.float32), aff_atlas, aff_slab,
                   order=1 if orden else 0, cval=0)
    if T_cache is None:
        cerebro_atlas = C.resample(cerebro.astype(np.float32), aff_atlas, aff_slab,
                                   order=1, cval=0)
        T_cache = _registrar(_mascara_cerebro(tis_pac), cerebro_atlas)
    img = sitk.GetImageFromArray(v)
    ref = sitk.GetImageFromArray(_mascara_cerebro(tis_pac))
    interp = sitk.sitkLinear if orden else sitk.sitkNearestNeighbor
    out = sitk.GetArrayFromImage(sitk.Resample(img, ref, T_cache, interp, 0.0))
    return out, T_cache


ML_A_VOX = 1000.0 / (0.6 ** 3)


def _blob_en_paciente(ids, ml, terr_pac, prior, enc, rng, forma="banco"):
    allowed = np.isin(terr_pac, list(ids)) & enc
    if allowed.sum() < 200:
        return np.zeros(enc.shape, bool)
    p = (prior * allowed).astype(np.float64)
    if p.sum() <= 0:
        p = allowed.astype(np.float64)
    p /= p.sum()
    semilla = np.unravel_index(rng.choice(p.size, p=p.ravel()), p.shape)
    objetivo = int(np.clip(ml * ML_A_VOX, 1, allowed.sum()))

    banco = TE.R2._load_bank() if forma == "banco" else []
    if banco:
        elegida = banco[int(rng.integers(len(banco)))]
        m = TE.R2._place_shape(elegida, semilla, allowed, rng, objetivo)
        if m is not None and m.sum() >= 200:
            return ndi.binary_closing(m, iterations=1) & allowed

    sm = np.zeros(enc.shape, bool); sm[semilla] = True
    edt = ndi.distance_transform_edt(~sm).astype(np.float32)
    campo = ndi.gaussian_filter(rng.standard_normal(enc.shape).astype(np.float32), 5.0)
    campo = (campo - campo.mean()) / (campo.std() + 1e-6)
    eff = edt * np.clip(1.0 + 0.6 * campo, 0.15, None)
    vals = np.sort(eff[allowed])
    R = vals[min(objetivo, len(vals) - 1)]
    cand = allowed & (eff <= R)
    lab, _ = ndi.label(cand)
    m = (lab == lab[semilla]) if lab[semilla] > 0 else cand
    return ndi.binary_closing(m, iterations=1) & allowed


def _linea_media(sem, tis):
    izq, der = [], []
    for n, c in C.VID.items():
        m = sem == (C.VESSEL0 + c - 1)
        if not m.any():
            continue
        (der if n.startswith("R-") else izq if n.startswith("L-") else []).append(
            float(np.nonzero(m)[0].mean()))
    if izq and der:
        cd, ci = float(np.mean(der)), float(np.mean(izq))
        return (cd + ci) / 2.0, (1 if cd > ci else -1)
    m = (tis == T.ENCEFALO) | (tis == T.LCR)
    return float(np.nonzero(m)[0].mean()), 1


def _por_hemisferio(terr_pac, sem, tis):
    x0, signo = _linea_media(sem, tis)
    xs = np.arange(terr_pac.shape[0])[:, None, None]
    derecha = (xs - x0) * signo > 0
    par = (terr_pac % 2 == 0) & (terr_pac > 0)
    fuera = (par & ~derecha) | (~par & (terr_pac > 0) & derecha)
    out = terr_pac.copy()
    out[fuera] = 0
    return out


def apagados_de(sem, variant, artery, frac, seed=0):
    ves = np.zeros(sem.shape, np.uint8)
    m = (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)
    ves[m] = sem[m] - C.VESSEL0 + 1
    ves2, _ = E.apply_variant(ves, variant)
    if not artery:
        return [], {}
    rng = np.random.default_rng(seed)
    try:
        _, _, info = E.occlude(ves2, artery, frac=frac, rng=rng, variante=variant)
    except ValueError as e:
        return [], {"omitida": str(e)}
    return list(info.get("apagados", [])), info


def mascara(sem, tis, aff, variant="CoW completo", artery=None, frac=0.5,
            fase=N.EVIDENTE, cow_id=0, seed=0, forma="banco", prior=None):
    apagados, info = apagados_de(sem, variant, artery, frac, seed)
    vol = TE.territorios(apagados, artery, frac,
                         distal_muerto=not info.get("distal_retrogrado", False))
    les = np.zeros(sem.shape, np.uint8)
    detalle = {"variante": variant, "arteria": artery, "frac": frac,
               "apagados": apagados,
               "territorios": {TE.NOMBRE.get(k, k): v for k, v in vol.items()},
               "ml_pedidos": round(sum(vol.values()), 1)}
    if not vol:
        detalle["nota"] = "no cae ningun territorio: NCCT sin infarto"
        return les, detalle

    at_img = nib.load(ATLAS / "atlas_territories.nii.gz")
    terr = np.asanyarray(at_img.dataobj).squeeze().astype(np.int16)
    terr_pac, Tc = atlas_a_paciente(terr.astype(np.float32), at_img.affine, tis, aff)
    terr_pac = _por_hemisferio(np.rint(terr_pac).astype(np.int16), sem, tis)
    detalle["ml_territorio"] = {TE.NOMBRE.get(k, k): round(float((terr_pac == k).sum())
                                                           / ML_A_VOX, 1)
                                for k in vol}

    lf = ATLAS / (f"{prior}.nii.gz" if prior else f"lesionfreq_COW{cow_id}.nii.gz")
    if prior and not lf.exists():
        raise FileNotFoundError(lf)
    detalle["prior"] = lf.stem.replace(".nii", "") if lf.exists() else "uniforme"
    if lf.exists():
        prior, _ = atlas_a_paciente(
            np.asanyarray(nib.load(lf).dataobj).squeeze().astype(np.float32),
            at_img.affine, tis, aff, orden=1, T_cache=Tc)
    else:
        prior = np.ones(sem.shape, np.float32)

    rng = np.random.default_rng(seed)
    jit = float(np.clip(rng.lognormal(0.0, 0.3), 0.4, 2.5))
    enc = tis == T.ENCEFALO
    m_pac = np.zeros(sem.shape, bool)
    for par in (1, 0):
        lado = {t: v for t, v in vol.items() if t % 2 == par}
        if lado:
            m_pac |= _blob_en_paciente(list(lado), min(sum(lado.values()) * jit, 250.0),
                                       terr_pac, prior, enc, rng, forma)
    if m_pac.sum() < 100:
        detalle["nota"] = "el territorio no cayo dentro del encefalo del paciente"
        return les, detalle

    les[m_pac] = np.uint8(fase)
    detalle["ml_paciente"] = round(float(m_pac.sum()) / ML_A_VOX, 1)
    detalle["fase"] = N.LES_NAMES[fase]
    return les, detalle


if __name__ == "__main__":
    import json
    import argparse
    ap = argparse.ArgumentParser(description="oclusion -> mascara de infarto")
    ap.add_argument("--caso", required=True, help="npz con sem/tis/affine (sem/<ds>/*.npz)")
    ap.add_argument("--variant", default="CoW completo")
    ap.add_argument("--artery", default=None)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--fase", type=int, default=N.EVIDENTE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    d = np.load(a.caso)
    les, det = mascara(d["sem"], d["tis"], d["affine"], a.variant, a.artery, a.frac,
                       a.fase, seed=a.seed)
    print(json.dumps(det, indent=1, ensure_ascii=False))
    if a.out:
        C.save_nifti(a.out, les.astype(np.int16), d["affine"])
        print(f"-> {a.out}")
