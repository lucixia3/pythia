"""NCCT label vocabulary and window; extends the CTA one."""
import sys
from pathlib import Path

import numpy as np

CTA_GEN = Path(__file__).resolve().parent.parent / "cta_gen"
if str(CTA_GEN) not in sys.path:
    sys.path.insert(0, str(CTA_GEN))

import common as C
import tejidos as T

ROOT = Path(__file__).parent

HU_WINDOW = (0.0, 80.0)

NORM_MU, NORM_SD = -0.2223, 0.6916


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


NADA, OCULTO, SUTIL, EVIDENTE, MARCADO = 0, 1, 2, 3, 4
N_LES = 5
N_CLASSES_IN = T.N_CLASSES_IN + N_LES - 1

LES_NAMES = {OCULTO: "oculto", SUTIL: "sutil", EVIDENTE: "evidente", MARCADO: "marcado"}
LES_CORTES = (-1.0, -2.5, -4.0)
FASE_CLINICA = {OCULTO: "hiperagudo (<6 h, TC normal)", SUTIL: "agudo precoz",
                EVIDENTE: "agudo", MARCADO: "agudo establecido (lo mas visible que hay)"}


def fase_de(contraste):
    if not np.isfinite(contraste):
        return OCULTO
    if contraste > LES_CORTES[0]:
        return OCULTO
    if contraste > LES_CORTES[1]:
        return SUTIL
    if contraste > LES_CORTES[2]:
        return EVIDENTE
    return MARCADO

CTSEG = {0: "lcr", 1: "gris", 2: "gris_cortical", 3: "blanca",
         4: "craneo", 5: "blando", 6: "aire", 7: "lesion"}


def traducir(lab):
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
