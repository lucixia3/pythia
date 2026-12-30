"""De la oclusion al infarto, en el slab del paciente.

La cadena entera ya existia repartida; esto es el ultimo tramo que faltaba:

    variante + sitio de oclusion
        -> cow_edit.occlude ....... que segmentos se quedan sin flujo (grafo)
        -> territorios.territorios  que territorios y cuantos ml
        -> territorios.synth_mask . forma realista dentro del territorio (grid MNI)
        -> [AQUI] ................. esa mascara al slab del paciente
        -> clase de lesion ........ cuanto se ve (oculto/sutil/evidente/marcado)

Lo importante de la primera mitad, que viene de `cta_gen/territorios.py`: el
territorio SALE DEL GRAFO. Una ICA ocluida con Acom permeable rescata la ACA y no la
infarta; sin Acom caen MCA + ACA. Una M1 se lleva las perforantes (ganglios
basales), una M2 no. Y una ICA cervical con el CoW completo no infarta nada: la
oclusion asintomatica clasica, NCCT normal.

## Como se lleva la mascara del atlas al paciente

El atlas esta en MNI (182x218x182, 1 mm) y el paciente en su propio slab de 0.6 mm,
en la postura en que lo escanearon. Dos pasos, en este orden, para que no haya
manera de que el infarto salga en el lado equivocado:

1. `common.resample` lleva el atlas al grid del paciente USANDO LOS AFFINES. Eso
   resuelve la orientacion (RAS) por construccion: aqui es donde se decidiria un
   volteo izquierda-derecha, y no lo hay porque lo dicta la cabecera.
2. Solo entonces se registra (afin, sobre las mascaras de cerebro suavizadas), ya
   con los dos volumenes en el MISMO grid y la misma orientacion. El registro solo
   tiene que arreglar traslacion, rotacion y escala -- no puede reflejar.
"""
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
import cow_edit as E            # noqa: E402
import territorios as TE        # noqa: E402

ATLAS = Path(TE.ATLAS_DIR)
SIGMA_REG = 3.0


def _mascara_cerebro(tis):
    return ((tis == T.ENCEFALO) | (tis == T.LCR)).astype(np.float32)


def _registrar(fijo, movil):
    """Afin entre dos volumenes YA en el mismo grid. Devuelve la transformada."""
    import SimpleITK as sitk
    f = sitk.GetImageFromArray(ndi.gaussian_filter(fijo, SIGMA_REG))
    m = sitk.GetImageFromArray(ndi.gaussian_filter(movil, SIGMA_REG))
    # Similarity3D (rotacion + traslacion + escala isotropa), NO afin completo.
    # Con los 12 grados del afin el registro colapsaba en algunos pacientes: en uno
    # medido, "MCA der" acabo con 661 ml cruzando la linea media y "MCA izq" con 4.9
    # en el borde del volumen. Los territorios no necesitan cizalla ni escalas por
    # eje; quitarle esos grados de libertad le quita tambien la forma de fallar.
    ini = sitk.CenteredTransformInitializer(
        f, m, sitk.Similarity3DTransform(),
        sitk.CenteredTransformInitializerFilter.MOMENTS)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMeanSquares()               # son mascaras, no intensidades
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
    """Mascara de cerebro del atlas = TODO lo que tiene territorio.

    Aqui estaba la fuga de la fosa posterior. `tissue.nii.gz` etiqueta el cerebelo
    como clase 5 (con las clases 1 y 2, que es lo que usa `territorios._un_blob`,
    de los 251 ml de fosa posterior solo quedaban 28.7). Registrar ESA mascara --
    cerebro sin cerebelo -- contra el encefalo completo del paciente hacia que el
    afin escalara para cuadrar dos cosas distintas y empujara la fosa fuera: de 87
    ml quedaban 17.7. El mapa de territorios si cubre el encefalo entero, cerebelo
    y tronco incluidos, que es justo lo que el paciente tiene enfrente.
    """
    im = nib.load(ATLAS / "atlas_territories.nii.gz")
    return np.asanyarray(im.dataobj).squeeze() > 0, im.affine


def _slab_del_atlas(aff_atlas):
    """Affine de un slab de 0.6 mm centrado en el cerebro del atlas.

    No se puede llevar el atlas al slab del paciente por cabecera: MNI vive alrededor
    del origen y el slab del paciente esta donde lo puso el escaner (z ~ -307 mm en
    el caso medido), asi que el remuestreo salia VACIO. Se centra cada uno en su
    propio cerebro -- que es lo mismo que hace `cta_gen` al anclar su slab en el
    poligono de Willis -- y ya luego el registro afina.
    """
    cerebro, _ = _cerebro_atlas()
    idx = np.array(np.nonzero(cerebro)).mean(axis=1)
    centro = aff_atlas[:3, :3] @ idx + aff_atlas[:3, 3]
    return C.target_affine(centro), cerebro


def atlas_a_paciente(vol_atlas, aff_atlas, tis_pac, aff_pac, orden=0, T_cache=None):
    """Un volumen del atlas (MNI) -> el slab del paciente. Devuelve (vol, transformada)."""
    import SimpleITK as sitk
    aff_slab, cerebro = _slab_del_atlas(aff_atlas)
    # 1. al grid de 0.6 mm centrado en el cerebro del atlas: aqui se resuelve la
    #    orientacion (RAS) por cabecera, que es donde podria colarse un volteo L-R
    v = C.resample(vol_atlas.astype(np.float32), aff_atlas, aff_slab,
                   order=1 if orden else 0, cval=0)
    if T_cache is None:
        cerebro_atlas = C.resample(cerebro.astype(np.float32), aff_atlas, aff_slab,
                                   order=1, cval=0)
        # 2. ya con los dos en el MISMO grid y orientacion, el registro solo tiene
        #    que arreglar traslacion, rotacion y escala; reflejar no puede
        T_cache = _registrar(_mascara_cerebro(tis_pac), cerebro_atlas)
    img = sitk.GetImageFromArray(v)
    ref = sitk.GetImageFromArray(_mascara_cerebro(tis_pac))
    interp = sitk.sitkLinear if orden else sitk.sitkNearestNeighbor
    out = sitk.GetArrayFromImage(sitk.Resample(img, ref, T_cache, interp, 0.0))
    return out, T_cache


ML_A_VOX = 1000.0 / (0.6 ** 3)          # 1 ml = 4630 voxeles de 0.6 mm


def _blob_en_paciente(ids, ml, terr_pac, prior, enc, rng, forma="banco"):
    """Una lesion conexa dentro de `ids`, YA en el parenquima del paciente.

    Colocar la forma en el atlas y recortarla despues contra el cerebro del paciente
    tiraba la mayor parte del volumen: de 27.6 ml de fosa posterior pedidos llegaban
    3.2. El territorio se lleva al paciente PRIMERO y la lesion se hace crecer dentro
    de lo que de verdad es parenquima suyo, asi que el volumen que se pide es el que
    sale.

    La forma sale del BANCO DE FORMAS del bundle (pre-generadas con un LDM 3D), no
    de una bola: `run_case._place_shape` busca por biseccion el factor de escala que
    hace que el volumen DENTRO del territorio alcance el objetivo, asi que funciona
    igual en la rejilla de 0.6 mm que en la de 1 mm del atlas para la que se hizo.
    Si el banco no esta o la forma no cuaja, se cae al crecimiento radial ruidoso.

    `forma="parametrico"` salta el banco y usa directamente ese crecimiento radial.
    Lo necesita `synthetic_anatomy`: el banco es un conjunto FINITO de formas
    concretas pre-generadas, asi que un caso que lo use no es trazable solo a
    (semilla, parametros). El valor por defecto no cambia.
    """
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
    eff = edt * np.clip(1.0 + 0.6 * campo, 0.15, None)      # borde irregular
    vals = np.sort(eff[allowed])
    R = vals[min(objetivo, len(vals) - 1)]
    cand = allowed & (eff <= R)
    lab, _ = ndi.label(cand)
    m = (lab == lab[semilla]) if lab[semilla] > 0 else cand
    return ndi.binary_closing(m, iterations=1) & allowed


def _linea_media(sem, tis):
    """(x de la linea media, +1 si la derecha del paciente esta a x alto).

    No se fia del registro para saber que lado es cual: el paciente trae sus propias
    arterias etiquetadas por lado, que es verdad de terreno. Si no las trae, se usa
    la convencion RAS (+x = derecha del paciente).
    """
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
    """Recorta cada territorio a SU hemisferio, usando la anatomia del paciente.

    Los ids del atlas son todos lateralizados (impar = izquierda, par = derecha).
    Que un infarto de la ACM derecha cruce la linea media no es un detalle estetico:
    invalida el caso. Asi que en vez de confiar en que el registro haya quedado bien,
    se impone.
    """
    x0, signo = _linea_media(sem, tis)
    xs = np.arange(terr_pac.shape[0])[:, None, None]
    derecha = (xs - x0) * signo > 0
    par = (terr_pac % 2 == 0) & (terr_pac > 0)
    fuera = (par & ~derecha) | (~par & (terr_pac > 0) & derecha)
    out = terr_pac.copy()
    out[fuera] = 0
    return out


def apagados_de(sem, variant, artery, frac, seed=0):
    """Que segmentos deja sin flujo esta combinacion (el grafo de `cow_edit`)."""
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
    """Mapa `les` (0..4) para el paciente: donde esta el infarto y cuanto se ve.

    `fase` es la CLASE de lesion, no un tiempo: lo que cambia es la conspicuidad
    (ver common_ncct). `cow_id` solo modula donde cae la lesion DENTRO del
    territorio (prior `lesionfreq_COW*` del atlas), no que territorio es.
    `prior` es el nombre de otro mapa de frecuencia del atlas (sin .nii.gz), p. ej.
    `lesionfreq_ISLES` (`mapa_infarto_isles.py`); None deja `lesionfreq_COW{cow_id}`.
    """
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

    # territorio y prior al espacio del paciente (una sola registracion, cacheada)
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

    # jitter de volumen por caso (mismo criterio que territorios.synth_mask: sigma
    # 0.3, no 0.5, para que un M2 de 25 ml no acabe en 69 y el ml deje de ser verdad)
    rng = np.random.default_rng(seed)
    jit = float(np.clip(rng.lognormal(0.0, 0.3), 0.4, 2.5))
    enc = tis == T.ENCEFALO
    m_pac = np.zeros(sem.shape, bool)
    for par in (1, 0):                       # una lesion por hemisferio (ids impares/pares)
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
