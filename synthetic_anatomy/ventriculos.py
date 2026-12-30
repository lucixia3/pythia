r"""Ventriculos generados por el modelo 02, para sustituir a los elipsoides.

    from ventriculos import genera
    vent = genera(seed, shape, intra, objetivo_vox)

## El problema que resuelve

`cabeza.py:249-272` construye los ventriculos como union de elipsoides y ajusta su
tamano por biseccion hasta alcanzar `obj_vent`. Su propio codigo documenta que eso
SATURA: por encima de un factor ~3.8 las piezas crecen fuera del encefalo y se las
come el recorte, con techo practico f_vent ~ 0.03 cuando los donantes llegan a
0.098. Medido sobre un caso real del generador: **0.7 %**.

La razon es de forma, no de ajuste: un elipsoide no puede hacer la C con astas
frontal, occipital y temporal de un ventriculo lateral, y menos aun el asta
temporal, que se curva hacia abajo y adelante.

El modelo `02_parenquima` no tiene esa limitacion -- aprende la forma que hay en
los datos. Medido sobre 40 muestras: f_vent 0.058 frente a 0.109 del corpus real,
z -1.6, o sea dentro de distribucion y **ocho veces** lo que daban los elipsoides.

## Lo que se toma del modelo, y lo que no

Se toma SOLO el LCR profundo, que es lo que falla. La corteza, los surcos y el
grosor de gris de `cabeza.py` ya miden bien -- 19 de 24 magnitudes dentro de
distribucion en la etapa 6 -- y sustituirlos seria cambiar lo que funciona.

"Profundo" se define igual que en toda la medicion del proyecto: LCR a mas de 12
voxeles de la superficie del encefalo, escalado a la rejilla de trabajo. Lo que
queda cerca de la superficie es surco, y de eso ya se encarga `cabeza.py`.

## El volumen se reajusta al objetivo del caso

El modelo se queda sistematicamente corto (z -1.6). Pero el objetivo por caso lo
sigue fijando `cabeza.py` con su `k_vent` sorteado, asi que la forma sale del
modelo y el TAMANO se ajusta despues, engordando o adelgazando la mascara por
umbral sobre su transformada de distancia con signo. Eso preserva la forma -- un
ventriculo mas grande sigue teniendo astas -- mientras que la biseccion sobre
elipsoides solo podia hacerlos mas gordos.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

MODELOS = Path(os.environ.get(
    "PYTHIA_MODELOS", Path(__file__).resolve().parent.parent / "modelos"))
MODELO = MODELOS / "02_parenquima"
# Backend nuevo (26/08): VAE + difusion latente, entrenado con la mezcla del
# corpus CTseg y CQ500. Mismo contrato -- 64^3 en 4 clases -- y mejor medida:
#
#     02_parenquima (el de antes)        f_vent 0.058
#     LDM2 (este)                        f_vent 0.098
#     corpus NCCT etiquetado con CTseg   f_vent 0.106
#
# Ver `pythia_modelos/10_anatomia/ELEGIDO2.md`. Si no esta disponible se cae al
# backend anterior, que sigue funcionando: esto no debe romper el ensamblaje.
MODELO_LDM = MODELOS / "10_anatomia"
LCR4 = 1                      # la clase LCR del mapa de 4 clases
PROF_VOX_64 = 12.0 * 64 / 256   # "profundo" a la rejilla del modelo

_red = None


def _carga():
    """La red, una sola vez. Import perezoso: `cabeza.py` no debe exigir torch."""
    global _red
    if _red is not None:
        return _red
    import torch
    try:
        sys.path.insert(0, str(MODELO_LDM))
        import ventriculos_ldm as VL
        _red = (None, VL, VL.epoca(), "ldm2")
        return _red
    except Exception as ex:                                    # noqa: BLE001
        print(f"  ventriculos: LDM2 no disponible ({ex!r:.80}), "
              f"se usa 02_parenquima", flush=True)
    sys.path.insert(0, str(MODELO))
    import train_par as TP
    ck = torch.load(MODELO / "ckpt" / "par_last.pt", map_location=TP.DEV,
                    weights_only=False)
    net = TP.red().to(TP.DEV)
    net.load_state_dict(ck["model"])
    net.eval()
    _red = (net, TP, int(ck["epoch"]) + 1, "02")
    return _red


def _profundo(y):
    """El LCR profundo de un mapa de 4 clases: ventriculos, no surcos."""
    dentro = y > 0
    if dentro.sum() < 1000:
        return np.zeros_like(dentro)
    dist = ndi.distance_transform_edt(dentro)
    return (y == LCR4) & (dist >= PROF_VOX_64)


def _a_compartimento(m64, intra):
    """La mascara 64^3 del modelo, estirada a la caja del `intra` de este caso."""
    ix = np.argwhere(intra)
    lo, hi = ix.min(0), ix.max(0) + 1
    caja = tuple(slice(a, b) for a, b in zip(lo, hi))
    forma = tuple(b - a for a, b in zip(lo, hi))
    z = [f / s for f, s in zip(forma, m64.shape)]
    g = ndi.zoom(m64.astype(np.uint8), z, order=0, mode="nearest") > 0
    rec = tuple(slice(0, min(a, b)) for a, b in zip(g.shape, forma))
    out = np.zeros(intra.shape, bool)
    sub = np.zeros(forma, bool)
    sub[rec] = g[rec]
    out[caja] = sub
    return out & intra


def _ajusta_volumen(m, intra, objetivo, tol=0.02):
    """Engorda o adelgaza `m` hasta `objetivo` voxeles, preservando la forma.

    Por umbral sobre la distancia con signo: negativa dentro, positiva fuera.
    Umbral > 0 engorda, < 0 adelgaza, y en ambos casos el resultado sigue la
    forma original en vez de tender a una bola, que es lo que pasa al escalar un
    elipsoide.
    """
    if not m.any() or objetivo <= 0:
        return m
    fuera = ndi.distance_transform_edt(~m)
    dentro_d = ndi.distance_transform_edt(m)
    sd = fuera - dentro_d
    lo, hi = -12.0, 24.0
    mejor = m
    for _ in range(24):
        t = 0.5 * (lo + hi)
        cand = (sd <= t) & intra
        v = float(cand.sum())
        mejor = cand
        if abs(v - objetivo) <= tol * objetivo:
            break
        if v < objetivo:
            lo = t
        else:
            hi = t
    return mejor


def genera(seed, shape, intra, objetivo=None, pasos=100):
    """Mascara booleana de ventriculos para este caso.

    `objetivo` en voxeles; si es None se deja el volumen que salga del modelo.
    """
    import torch
    net, TP, epoca, backend = _carga()
    with torch.no_grad():
        if backend == "ldm2":            # firma sin `net`: las dos redes van dentro
            y = TP.muestrea(1, pasos=pasos, semilla=int(seed))[0]
        else:
            y = TP.muestrea(net, 1, pasos=pasos, semilla=int(seed))[0]
    m = _profundo(y)
    if not m.any():
        return np.zeros(shape, bool), {"epoca": epoca, "backend": backend,
                                       "vacio": True}
    v = _a_compartimento(m, intra)
    info = {"epoca_modelo": epoca, "backend": backend, "vox_modelo": int(v.sum())}

    # PRIMERO las componentes y DESPUES el volumen. Al reves -- que es como estaba
    # -- se ajusta la masa y luego el filtro tira parte de ella, con lo que el
    # resultado queda por debajo del objetivo: medido, 97.503 voxeles cuando se
    # pedian 163.940, un 59 %.
    lab, n = ndi.label(v)
    if n > 2:
        tam = np.bincount(lab.ravel())
        tam[0] = 0
        guardar = np.argsort(tam)[-2:]
        v = np.isin(lab, guardar[tam[guardar] > 0])
        info["componentes_descartadas"] = int(n - 2)

    if objetivo:
        v = _ajusta_volumen(v, intra, objetivo)
        info["vox_ajustado"] = int(v.sum())
        info["objetivo"] = int(objetivo)
        info["alcanzado"] = round(v.sum() / max(objetivo, 1), 3)
    return v, info
