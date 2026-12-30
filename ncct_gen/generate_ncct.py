r"""El NCCT del mismo paciente, con el infarto que deja su oclusion.

    # a partir de un caso ya generado con cta_gen (lo normal)
    python generate_ncct.py --cta ..\cta_gen\out\pac_0.nii.gz --artery R-M1 --frac 0.4

    # o a partir del mapa de un donante
    python generate_ncct.py --caso ..\cta_gen\sem\topaneu\topaneu_center4_ct_005.npz \
                            --artery BA --fase 3

El paciente NO se vuelve a sortear: entra el mismo `sem`/`tis`/`par` con el que se
pinto la CTA, asi que el craneo, los ventriculos y la sustancia gris/blanca son los
mismos voxeles. Lo unico que se anade es la lesion.

## La conspicuidad se fija al muestrear (`guidance`)

Mismo fenomeno que con los vasos en `cta_gen`: la difusion regresa a la media en lo
sutil, y un infarto de 3-8 HU es sutil. Se arregla igual, amplificando la condicion
en el muestreo -- aqui el incondicional es el MISMO mapa con la lesion borrada.
Medido sobre pac_0, oclusion de R-M1, clase "marcado" (real: -4.0 a -8.3 HU):

| guidance | contraste vs espejo | sd del parenquima sano |
|---:|---:|---:|
| 1.0 | -2.9 HU | 8.8 |
| **1.6** | **-5.3 HU** | 8.7 |
| 2.2 | -7.8 HU | 8.7 |

Lineal (~-4 HU por unidad) y, a diferencia del guidance de vasos, **sin ensuciar el
fondo**: el parenquima sano no se mueve. 1.6 cae en el centro del rango real de la
clase; con 2.2 se llega al extremo mas visible que hay en ISLES.

## Dos cosas que se componen, y por que

1. **Los vasos se apagan.** En el mapa vienen etiquetados (viene de la CTA) pero un
   NCCT no los ve: no hay contraste. Se pasan a SOFT antes de pintar. Sin eso el
   modelo veria 36 canales que en su entrenamiento siempre estuvieron a cero.
2. **El craneo y el cuero cabelludo se componen.** El dataset de ISLES viene
   recortado a ventana de cerebro (0-80 HU): el modelo no ha visto nunca un hueso,
   asi que no puede pintarlo. Si se da `--cta`, se toma la cabeza de ESE volumen (es
   el mismo paciente, y fuera del cerebro no hay contraste que estorbe); si no, se
   sintetiza del mapa.
"""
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

# HU de lo que el modelo no puede pintar (no esta en la ventana del dataset).
HU_HUESO, HU_HUESO_SD = 950.0, 180.0
HU_BLANDO, HU_BLANDO_SD = 42.0, 12.0
HU_AIRE = -1000.0


def _guardar(path, arr, aff, ventana):
    """Guarda con `cal_min/cal_max` puestos: el visor lo abre YA en ventana de
    cerebro (nivel 40, ancho 80) en vez de estirar el rango entero y ensenar un
    cerebro plano entre el hueso a 900 y el aire a -1000."""
    im = nib.Nifti1Image(np.asarray(arr), aff)
    im.header["cal_min"], im.header["cal_max"] = ventana
    nib.save(im, str(path))


def cargar_paciente(cta=None, caso=None):
    """(sem, tis, par, affine, cabeza) donde `cabeza` es el volumen del que copiar
    craneo y partes blandas, o None si hay que sintetizarlas."""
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
    """Los voxeles que eran vaso pasan a ser parenquima: dales tejido y anatomia.

    `tis` y `par` solo etiquetan lo que era SOFT, asi que en los voxeles de vaso
    valen NONE. Si se dejan asi, el pintor recibe "sin informacion" justo donde tiene
    que pintar parenquima -- y ademas nunca vio eso al entrenar, porque en ISLES no
    hay vasos etiquetados. Se rellenan con la etiqueta del vecino mas cercano.
    """
    hueco = (sem == C.SOFT) & (tis == T.NONE)
    if not hueco.any():
        return tis, par
    _, ind = ndi.distance_transform_edt(tis == T.NONE, return_indices=True)
    ix = tuple(i[hueco] for i in ind)
    tis, par = tis.copy(), par.copy()
    tis[hueco], par[hueco] = tis[ix], par[ix]
    return tis, par


def intracraneal(sem, tis):
    """Todo lo que hay dentro del craneo, VASOS INCLUIDOS.

    Aqui estaba la fuga: los voxeles de vaso son NONE en `tis`, asi que quedaban
    fuera de la region pintada y se rellenaban con la CTA -- el NCCT salia con los
    vasos a 132 HU, contrastados, que es justo lo que un NCCT no tiene. Se cierran
    los huecos del compartimento y se anaden los vasos que tocan el cerebro.
    """
    # border_value=1 en el cierre: si no, erosiona los cortes pegados a la cara del
    # volumen y los dos ultimos se quedaban FUERA de la region pintada -- se
    # rellenaban con la CTA y saltaban de nivel.
    dentro = ndi.binary_fill_holes(
        ndi.binary_closing((tis == T.ENCEFALO) | (tis == T.LCR), iterations=2,
                           border_value=1))
    ves = ((sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)) | \
        (sem == C.ANEURYSM) | (sem == C.THROMBUS)
    return dentro | (ves & ndi.binary_dilation(dentro, iterations=3))


def aplana_z(hu, tis, par, sigma=6.0):
    """Quita la deriva de nivel entre cortes que deja la ventana deslizante.

    Con parche 128 y solape 0.5 solo caben DOS ventanas en z (arrancan en 0 y en 64),
    asi que la mitad inferior del volumen la pinta una y la superior la otra, y cada
    una se asienta en un nivel ligeramente distinto: medido, la mediana del
    parenquima pasaba de 41.7 HU en el centro a 33.8 en los cortes altos, un salto
    del tamano del propio contraste gris-blanca.

    No se aplana la mediana a secas -- eso borraria variacion legitima, porque un
    corte de fosa posterior no tiene la misma proporcion de gris y blanca que uno del
    centro semioval. Se aplana solo lo que NO explica la composicion de tejido de
    cada corte: se predice el HU esperado con las fracciones de gris/blanca del corte
    y se corrige el residuo, suavizado en z.
    """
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
    d[ok] -= np.median(d[ok])                     # deriva, no nivel global
    idx = np.arange(hu.shape[2])
    d = np.interp(idx, idx[ok], d[ok])            # tapa los cortes sin cerebro
    d = ndi.gaussian_filter1d(d, sigma)
    return hu - d[None, None, :] * enc


# Grano del parenquima. Medido sobre 8 reales de ISLES y 5 generados, con la misma
# ventana y erosionando 4 voxeles el borde (sin erosionar, el craneo compuesto a 900 HU
# contamina el filtro y da un ruido falso de 29 HU):
#
#                sd    ruido af   estructura   gris-blanca
#     real      4.24     0.51        3.26          2.82
#     generado  4.22     1.29        2.63          4.13
#
# La varianza TOTAL ya cuadra; lo que esta mal es como se reparte entre escalas: sobra
# grano fino (x2.5) y falta estructura grande. El corpus de ISLES es tan liso porque
# viene remuestreado de cortes de 2 mm a 0.6, asi que igualarlo es reproducir el
# proceso de adquisicion, no maquillar. Barrido: sigma 0.9 -> ruido 0.60, sigma 1.2 ->
# 0.46; se sortea por caso alrededor de 1.0.
GRANO_MU, GRANO_SD, GRANO_LIM = 1.00, 0.15, (0.7, 1.35)


def grano(hu, tis, rng, sigma=None):
    """Iguala el grano del parenquima al del corpus. Solo dentro del encefalo: el
    craneo viene compuesto de la CTA y no hay que tocarlo."""
    s = float(np.clip(rng.normal(GRANO_MU, GRANO_SD), *GRANO_LIM)) if sigma is None         else float(sigma)
    if s <= 0.05:
        return hu, 0.0
    enc = (tis == T.ENCEFALO) | (tis == T.LCR)
    return np.where(enc, ndi.gaussian_filter(hu, s), hu), round(s, 2)


# --- surcos ------------------------------------------------------------------
# La `tis` derivada de la CTA detecta ~6% del compartimento como LCR (surcos 4.1%,
# ventriculos 2.0%). El corpus con el que se entreno el pintor tiene ~20% (10.7 y
# 9.5). El modelo aprendio a pintar un cerebro con un quinto de su volumen en
# liquido y al generar recibe 6%: rellena de parenquima donde deberia haber surcos,
# y de ahi el deficit de estructura de baja frecuencia (2.63 frente a 3.26 del real).
#
# Ninguna de las dos cifras es la anatomica: lo real ronda el 10%, el corpus
# sobre-segmenta (un 9.5% de LCR profundo seria hidrocefalia en todos los casos) y
# la CTA infra-segmenta (con contraste, el surco fino se pierde por volumen parcial;
# para llegar al 20% por umbral habria que cortar en ~35 HU, la mediana del propio
# parenquima). Lo que se corrige aqui no es la anatomia sino la DISTRIBUCION del
# condicionamiento, y solo en la banda cortical: en el centro semioval un umbral
# bajo pintaria bandas oscuras dentro de la sustancia blanca.
#
# Solo en la rama del NCCT: el pintor de CTA se entreno con estas mismas etiquetas
# escasas, asi que para el ya estan en distribucion.
SURCOS_OBJ, SURCOS_BANDA, SURCOS_THR = 0.13, 10, (20.0, 34.0)


def realza_surcos(cta, tis, par, objetivo=SURCOS_OBJ, banda=SURCOS_BANDA):
    """Sube el LCR cortical hasta `objetivo` buscando el umbral, sin tocar el fondo."""
    dentro = (tis == T.ENCEFALO) | (tis == T.LCR)
    n = int(dentro.sum())
    if n < 1000 or float((tis == T.LCR).sum()) / n >= objetivo:
        return tis, par, 0.0
    cortical = dentro & (ndi.distance_transform_edt(dentro) < banda)
    suave = ndi.median_filter(np.clip(cta, -50, 200), size=3)
    lo, hi = SURCOS_THR
    mejor = None
    for _ in range(12):                       # biseccion sobre el umbral
        t = 0.5 * (lo + hi)
        m = cortical & (tis == T.ENCEFALO) & (suave < t)
        f = float(((tis == T.LCR) | m).sum()) / n
        mejor = (t, m)
        if f < objetivo:
            lo = t
        else:
            hi = t
    t, m = mejor
    m = ndi.binary_opening(m, iterations=1)   # fuera el moteado suelto
    tis, par = tis.copy(), par.copy()
    tis[m] = T.LCR
    par[m] = 0
    return tis, par, round(float(t), 1)


def componer(hu, sem, tis, cabeza, rng):
    """Mete el cerebro pintado en una cabeza completa.

    El modelo solo sabe 0-80 HU. Fuera del craneo se usa la cabeza de la CTA del
    mismo paciente (si se dio) o se sintetiza del mapa: hueso, blando y aire con su
    HU y su ruido, que es tosco pero honesto -- y esta a un `datos.py` de distancia
    de arreglarse si aparecen los NCCT crudos de ISLES.
    """
    dentro = intracraneal(sem, tis)
    if cabeza is not None:
        out = cabeza.copy()
        # La CTA lleva contraste FUERA del craneo tambien -- carotidas cervicales,
        # yugulares, musculo realzado: medido, el 5.6% del tejido extracraneal pasa
        # de 120 HU. Un NCCT no tiene nada de eso, y al componer se colaba y dejaba
        # el cuello moteado. Se apaga a HU de musculo. Por encima de 400 se respeta:
        # eso es calcio, y el calcio SI se ve en un NCCT.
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

    sem_ncct = M.sin_vasos(sem)          # un NCCT no ve los vasos
    tis_p, par_p = rellena_tejido(sem_ncct, tis, par)   # y donde habia vaso, parenquima
    tis_p, par_p = T.recorta_cuello(sem_ncct, tis_p, par_p)   # el cuello no es encefalo
    thr_s = 0.0
    if cabeza is not None:                    # hace falta la CTA para ver los surcos
        tis_p, par_p, thr_s = realza_surcos(cabeza, tis_p, par_p)
    x = M.sample(net, M.sampler(), sem_ncct, DEV, tis=tis_p, par=par_p, les=les,
                 steps=steps, seed=seed, guidance=guidance, overlap=(0.5, 0.5, 0.75),
                 progress=lambda i, n: print(f"  paso {i}/{n}", flush=True))
    hu = aplana_z(N.to_hu(x), tis_p, par_p)      # residuo de deriva entre ventanas
    hu, s_grano = grano(hu, tis_p, rng)          # y el grano, al del corpus
    hu = componer(hu, sem, tis_p, cabeza, rng)   # tis_p: sin el cuello mal etiquetado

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
