"""Vocabulario y ventana del NCCT. Reutiliza el de `cta_gen` a proposito.

El mapa de etiquetas TIENE que ser el mismo que el del generador de CTA: es lo que
hace que el NCCT y la CTA sean el mismo paciente sin registrar nada. Por eso aqui no
se redefine ninguna clase, se importan de `cta_gen` y solo se anade la lesion.

Lo que SI cambia es la ventana de HU. `cta_gen` usa (-100, 900) porque tiene que
llegar al hueso y al contraste; el NCCT de ISLES viene recortado a (0, 80) -- la
ventana de cerebro -- asi que normalizar con la de la CTA dejaria toda la senal
apretada en una franja del 8% del rango y la difusion no la veria.
"""
import sys
from pathlib import Path

import numpy as np

CTA_GEN = Path(__file__).resolve().parent.parent / "cta_gen"
if str(CTA_GEN) not in sys.path:
    sys.path.insert(0, str(CTA_GEN))

import common as C          # noqa: E402  SHAPE, SPACING, resample, save_nifti, clases
import tejidos as T         # noqa: E402  ENCEFALO/EXTRA/LCR/AIRE + GRIS/BLANCA/WMH/CALCIO

ROOT = Path(__file__).parent

# --- ventana del NCCT ---------------------------------------------------------
HU_WINDOW = (0.0, 80.0)     # la del dataset de ISLES; ver el README

# Estadisticas en [-1,1] del dataset (las rellena `datos.py --stats`). La difusion
# asume x0 ~ N(0,1): sin renormalizar, con la senal comprimida el modelo aprende la
# solucion trivial eps ~= x_t a t alto (el mismo escollo que en cta_gen).
NORM_MU, NORM_SD = -0.2223, 0.6916      # medido sobre los 148 (datos.py --stats)


def to_unit(hu):
    lo, hi = HU_WINDOW
    return (np.clip(hu, lo, hi) - lo) / (hi - lo) * 2.0 - 1.0


def to_hu(x):
    lo, hi = HU_WINDOW
    return (np.asarray(x) + 1.0) / 2.0 * (hi - lo) + lo


def normalize(x):
    return (x - NORM_MU) / NORM_SD


def denormalize(x):
    return x * NORM_SD + NORM_MU


# --- la clase nueva: la lesion ------------------------------------------------
# Va en un mapa APARTE (`les`), no dentro de `par`, por la misma razon por la que
# `tis` no se metio dentro de `sem`: el tensor de SPADE es multi-hot, asi que un
# voxel infartado sigue encendiendo su canal de sustancia blanca (el modelo sabe
# que tejido era) y ademas enciende el de lesion.
# La lesion no es una clase, son CUATRO: lo que cambia con el tiempo no es donde
# esta el infarto sino cuanto se ve. En ISLES el basal casi no lo ensena (mediana
# -1.6 HU contra el espejo contralateral, solo 32 de 144 casos por debajo de -3),
# y con razon: las mascaras vienen del seguimiento y el sentido del TC precoz es
# justo que todavia no es visible. Entrenar sin distinguirlo daria un pintor que
# siempre pinta un infarto invisible.
#
# OJO con el nombre: la clase se asigna por COMO SE VE, no por el tiempo real desde
# el inicio (que ISLES no da). La correspondencia con la fase clinica es orientativa.
NADA, OCULTO, SUTIL, EVIDENTE, MARCADO = 0, 1, 2, 3, 4
N_LES = 5
N_CLASSES_IN = T.N_CLASSES_IN + N_LES - 1        # 49 + 4 = 53

LES_NAMES = {OCULTO: "oculto", SUTIL: "sutil", EVIDENTE: "evidente", MARCADO: "marcado"}
# Contraste lesion - espejo contralateral, en HU (negativo = hipodenso). Los cortes
# salen de la distribucion real, no de la clinica: el rango entero de ISLES va de
# +4.0 a -8.3 HU, asi que reparten 50/47/32/15 casos. TECHO IMPORTANTE: no hay un
# solo caso por debajo de -8.3 HU, o sea que el modelo puede aprender el infarto
# agudo pero NO el subagudo/cronico (-15/-25 HU). Eso hay que ponerlo por
# post-proceso con la tabla de fases de `cta_gen/territorios.py`.
LES_CORTES = (-1.0, -2.5, -4.0)
FASE_CLINICA = {OCULTO: "hiperagudo (<6 h, TC normal)", SUTIL: "agudo precoz",
                EVIDENTE: "agudo", MARCADO: "agudo establecido (lo mas visible que hay)"}


def fase_de(contraste):
    """Contraste lesion-espejo (HU) -> clase de lesion."""
    if not np.isfinite(contraste):
        return OCULTO
    if contraste > LES_CORTES[0]:
        return OCULTO
    if contraste > LES_CORTES[1]:
        return SUTIL
    if contraste > LES_CORTES[2]:
        return EVIDENTE
    return MARCADO

# CTseg de ISLES -> vocabulario de cta_gen
CTSEG = {0: "lcr", 1: "gris", 2: "gris_cortical", 3: "blanca",
         4: "craneo", 5: "blando", 6: "aire", 7: "lesion"}


def traducir(lab):
    """Mascara CTseg (8 clases) -> (sem, tis, par, les) de `cta_gen`.

    La lesion pisa la clase de tejido en CTseg, asi que en `par` se rellena con la
    del vecino mas cercano: el modelo tiene que saber si lo infartado era gris o
    blanca (un infarto cortical y uno de centro semioval no se ven igual).
    """
    from scipy import ndimage as ndi

    sem = np.full(lab.shape, C.SOFT, np.uint8)
    tis = np.zeros(lab.shape, np.uint8)
    par = np.zeros(lab.shape, np.uint8)

    sem[lab == 4] = C.BONE
    tis[lab == 0] = T.LCR
    tis[np.isin(lab, (1, 2, 3, 7))] = T.ENCEFALO
    tis[lab == 5] = T.EXTRA
    tis[lab == 6] = T.AIRE
    par[np.isin(lab, (1, 2))] = T.GRIS
    par[lab == 3] = T.BLANCA

    les = (lab == 7).astype(np.uint8)
    if les.any():
        _, ind = ndi.distance_transform_edt(par == 0, return_indices=True)
        m = les.astype(bool) & (par == 0)
        par[m] = par[tuple(i[m] for i in ind)]
    return sem, tis, par, les
