"""Parte la clase SOFT en encefalo / extracraneal / LCR.

El mapa semantico de `common.semantic_map` tiene un problema de fondo: **el 92.6%
del volumen es una unica clase** (`SOFT`), que mezcla cuero cabelludo, musculo
temporal, encefalo, surcos y ventriculos. El generador tiene que adivinar de
memoria que pinta en cada sitio, y de ahi sale el parenquima granulado.

Aqui se derivan tres clases mas, **sin anotar nada a mano**, de la propia imagen:

    ENCEFALO      dentro del craneo
    EXTRACRANEAL  fuera del craneo (cuero cabelludo, musculo, orbita, globo ocular)
    LCR           dentro del craneo y por debajo de LCR_HU (ventriculos, cisternas)

(El aire NO se trata aqui: es la clase `AIR` de `sem`, que estaba muerta por el
umbral de -300 y se arregla en `common.semantic_map`. Ver `reparar_aire`.)

Se entregan en un mapa APARTE (`tis`), no sustituyendo a `sem`. Es deliberado: el
tensor que entra por SPADE es **multi-hot**, no one-hot — un voxel de ventriculo
es a la vez `SOFT` (canal 1, el que el modelo ya tiene aprendido) y `LCR` (canal
nuevo, inicializado a cero). Asi el warm-start desde la epoca 107 es EXACTO: con
los canales nuevos a cero el modelo se comporta bit a bit como antes, y aprende a
usarlos encima de lo que ya sabia en vez de tener que reaprenderlo.

## Como se separa dentro de fuera

Tres cosas que la version ingenua hacia mal, todas vistas en el QC:

- **El craneo no es un anillo cerrado en todos los cortes** (base craneal, orbitas,
  agujero magno), asi que rellenar corte a corte no vale. Se cierra el hueso en 3D
  para tapar forámenes, suturas y hueso trabeculado poroso.
- **Aun cerrado, la componente conexa se escapa a las orbitas** por el canal optico
  y la hendidura esfenoidal: los globos oculares salian etiquetados como encefalo.
  Se corta con una APERTURA (erosion -> componente conexa -> dilatacion): el cuello
  de esas comunicaciones es de 1-2 mm y se rompe, mientras que el encefalo, que es
  macizo, sobrevive a la erosion.
- **El umbral de LCR sobre la imagen cruda captura ruido**, no liquido: en los casos
  de TopCoW, mas ruidosos, salia moteado verde por todo el parenquima. Se filtra la
  mediana antes de umbralizar y se descartan las componentes menores de LCR_MIN_VOX.
"""
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import common as C

_ROOT = Path(__file__).parent

# ids nuevos, DETRAS de los 41 existentes: asi los canales 0..40 conservan su
# significado y el checkpoint viejo se copia tal cual (ver model.warm_start).
NONE, ENCEFALO, EXTRA, LCR, AIRE = 0, 1, 2, 3, 4
N_TIS = 5                                  # 4 canales utiles + el 0 (nada)

TIS_NAMES = {ENCEFALO: "encefalo", EXTRA: "extracraneal", LCR: "lcr", AIRE: "aire"}

# Segundo mapa, `par`: parte ENCEFALO en la anatomia que el pintor no podia ver.
# Mismo truco multi-hot que `tis` sobre `sem`: canales DETRAS de los 45 actuales,
# a cero en el warm-start -> el checkpoint viejo se comporta bit a bit igual.
NADA, GRIS, BLANCA, WMH, CALCIO = 0, 1, 2, 3, 4
N_PAR = 5
N_CLASSES_IN = C.N_CLASSES + (N_TIS - 1) + (N_PAR - 1)   # 41 + 4 + 4 = 49

PAR_NAMES = {GRIS: "gris", BLANCA: "blanca", WMH: "wmh", CALCIO: "calcio"}

LCR_HU = 18.0        # parenquima ~30-40 HU en CTA; ventriculo y cisternas <20
LCR_MEDIANA = 5      # filtro previo al umbral (ver barrido abajo)
LCR_MIN_VOX = 150    # componentes menores = ruido, no liquido
CIERRE = 3           # cierre del craneo, en voxeles de 0.6 mm (~1.8 mm)
APERTURA = 7         # corta el canal optico, la hendidura esfenoidal y el agujero magno

# Barrido medido sobre topaneu_center4_ct_002 (fuga orbitaria) y topcow_ct_001
# (moteado), % del volumen:
#
#   apertura  mediana  min_vox | encefalo  extracraneal   lcr   coste
#      3         3        40   |   49.30       5.08      6.32    3.4 s
#      5         3        40   |   47.70       8.19      4.81    4.6 s
#      5         5       150   |   48.10       8.19      4.41   10.2 s
#      7         5       150   |   42.35      17.15      1.19   15.3 s   <- elegido
#
# Los 6 puntos que apertura=7 mueve de encefalo a extracraneal NO son cerebro
# perdido: son el musculo temporal, la fosa infratemporal y el tejido del cuello,
# que con apertura menor entraban por el agujero magno y salian etiquetados como
# encefalo. Se ve en el corte coronal: con 7 la mitad inferior pasa a naranja, que
# es lo correcto. El cerebelo y la corteza sobreviven a la erosion (son macizos) y
# la dilatacion posterior los recupera enteros.
#
# El filtro de mediana 5 + min_vox 150 es lo que convierte el LCR de moteado a
# estructura: en TopCoW, mas ruidoso, el umbral crudo sembraba verde por todo el
# parenquima; con el filtro quedan los ventriculos y las cisternas como blobs
# coherentes. Cuesta 5 s por caso y merece la pena.


def _bola(r):
    z, y, x = np.ogrid[-r:r + 1, -r:r + 1, -r:r + 1]
    return (z * z + y * y + x * x) <= r * r


def _semilla_cow(sem):
    """Centroide del poligono de Willis: intracraneal por construccion del slab."""
    v = (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)
    core = np.isin(sem.astype(np.int16) - C.VESSEL0 + 1, C.COW_CORE) & v
    m = core if core.sum() > 50 else v
    if m.sum() == 0:
        return None
    return tuple(np.array(np.nonzero(m)).mean(axis=1).round().astype(int))


def intracraneal(sem, aire, semilla=None):
    """Mascara del espacio intracraneal (hueso y aire excluidos)."""
    hueso = sem == C.BONE
    cerrado = ndi.binary_closing(hueso, structure=_bola(CIERRE))
    dentro = ~cerrado & ~aire

    if semilla is None:
        semilla = _semilla_cow(sem)
    if semilla is None:
        return np.zeros_like(hueso)

    # apertura: erosionar rompe los cuellos finos (canal optico, hendidura
    # esfenoidal) antes de elegir la componente, y luego se recupera el volumen.
    b = _bola(APERTURA)
    nucleo = ndi.binary_erosion(dentro, structure=b)
    lab, n = ndi.label(nucleo)
    if n == 0:
        return dentro
    l0 = lab[semilla]
    if l0 == 0:                       # la semilla cayo en un voxel erosionado
        _, idx = ndi.distance_transform_edt(lab == 0, return_indices=True)
        l0 = lab[tuple(i[semilla] for i in idx)]
    if l0 == 0:
        return dentro
    return ndi.binary_dilation(lab == l0, structure=b) & dentro


def _lcr(hu, intra):
    """LCR: umbral sobre la imagen filtrada + limpieza de componentes minusculas."""
    suave = ndi.median_filter(hu, size=LCR_MEDIANA)
    m = intra & (suave < LCR_HU)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    cuenta = np.bincount(lab.ravel())
    cuenta[0] = 0
    return np.isin(lab, np.nonzero(cuenta >= LCR_MIN_VOX)[0])


def derivar(hu, sem, semilla=None):
    """(HU, mapa semantico) -> mapa de tejido `tis` (uint8, 0..4).

    Solo se etiquetan los voxeles que hoy son SOFT: hueso, vasos y trombo
    conservan su clase en `sem` y aqui van a NONE. El AIRE va aqui y NO en `sem`
    (ver el umbral muerto en `common.AIR_HU`): asi el canal 1 sigue encendido
    donde el modelo espera y la informacion nueva entra por un canal a cero.
    """
    tis = np.zeros(sem.shape, np.uint8)
    soft = sem == C.SOFT
    aire = hu <= C.AIR_HU
    intra = intracraneal(sem, aire, semilla)
    tis[soft & intra] = ENCEFALO
    tis[soft & ~intra] = EXTRA
    tis[soft & _lcr(hu, intra)] = LCR
    tis[soft & aire] = AIRE               # ultimo: manda sobre EXTRA
    return tis


def recorta_cuello(sem, tis, par=None, thr=0.20, anillo=12, min_vox=300):
    """Quita del ENCEFALO lo que en realidad es cuello.

    `intracraneal` se escapa por el agujero magno en algunos casos: la apertura de 7
    rompe el canal optico y la hendidura esfenoidal, pero no un agujero magno de 3 cm.
    El resultado es musculo cervical, parotidas y tejido perivertebral etiquetados
    como encefalo -- y el pintor hace lo que le dicen: les pone textura de parenquima.
    Se ve como un cambio de parenquima en los cortes de la base.

    El criterio no necesita atlas ni registro, sale de la propia anatomia: **dentro
    del craneo el cerebro esta rodeado de hueso, en el cuello no**. Medido en un caso,
    la fraccion de hueso en un anillo de 12 voxeles alrededor del "encefalo" pasa de
    8-15% en el cuello a 25-41% en cuanto se entra en el craneo, con la transicion
    entre z=36 y z=40. Se sube desde abajo hasta el primer corte encerrado y todo lo
    de debajo pasa a EXTRA (que es lo que es: partes blandas).

    No reescribe los npz: se aplica al generar, porque el mapa guardado es el que vio
    el modelo al entrenar y cambiarlo ahi descuadraria el entrenamiento.
    """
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


# --- parenquima detallado: gris / blanca / WMH / calcio ------------------------
#
# Por que hacia falta: dentro del craneo el pintor solo veia UNA clase (ENCEFALO),
# asi que su mejor apuesta era la textura media y todos los casos salian planos y
# parecidos. Medido sobre 6 generados vs 5 reales: sd dentro del encefalo 18-22 HU
# frente a 37-46 HU, y sd del mapa suavizado (la "anatomia") 10-13 vs 15-18 HU.
#
# Las etiquetas se sacan del HU del PROPIO donante, no de un atlas registrado:
# etiqueta e imagen coinciden por construccion, que es lo que SPADE necesita, y no
# hay riesgo de desalineacion. Valores de referencia ya medidos en estos datos
# (territorios.py): blanca ~23.6 HU, gris ~40.5 HU.

PAR_SIGMA = 1.5          # suavizado previo al umbral: la etiqueta es anatomia, no ruido
PAR_RANGO = (15.0, 55.0) # ventana donde vive la frontera gris-blanca en CTA
PAR_THR_DEF = 32.0       # umbral de respaldo si el caso no separa
PAR_SEP_MIN = 6.0        # separacion minima de medianas para fiarse del umbral
PAR_FRAC = (0.30, 0.50)  # fraccion de blanca admisible; fuera de ahi, Otsu ha fallado
PAR_FRAC_DEF = 0.40      # cuantil de respaldo (proporcion gris:blanca ~60:40)
PAR_MIN_VOX = 100        # componentes menores = ruido umbralizado
CAL_HU = 130.0           # calcio: plexos, ganglios basales, ateroma
CAL_VOX = (3, 500)
WMH_DELTA = 6.0          # blanca hipodensa: por debajo de la mediana de blanca
WMH_DIST = 15            # y periventricular (voxeles hasta el LCR)
WMH_HONDO = 8            # y honda (voxeles hasta el borde del encefalo)
WMH_MIN_VOX = 50


def _otsu(v, lo, hi, bins=160):
    """Umbral de Otsu dentro de una ventana. El nivel global varia entre donantes
    (y entre TopAneu y TopCoW), asi que un umbral fijo no vale."""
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
    """(HU, sem, tis) -> mapa `par` (uint8, 0..4) con la anatomia del parenquima.

    Solo dentro de ENCEFALO; el resto queda a NADA. WMH y CALCIO son CLASES, no
    post-proceso: igual que la oclusion es una edicion del mapa, una vez el modelo
    las ha visto en los donantes reales se pueden sembrar o agrandar al generar
    para dar leucoaraiosis o calcificaciones a demanda.
    """
    par = np.zeros(sem.shape, np.uint8)
    enc = tis == ENCEFALO
    if enc.sum() < 5000:
        return par

    # Rellenar todo lo que NO es encefalo con la mediana del encefalo antes de
    # suavizar: si no, el vaso (230-400 HU con contraste) y el hueso se derraman
    # sobre la corteza vecina y la etiquetan como gris de mentira.
    med = float(np.median(hu[enc]))
    suave = ndi.gaussian_filter(np.where(enc, hu, med).astype(np.float32), PAR_SIGMA)

    v = suave[enc]
    thr = _otsu(v, *PAR_RANGO)
    # Otsu solo no basta: en los casos con el parenquima mas denso el umbral se va
    # arriba y deja el 20% de blanca (deberia rondar el 40%). Si la fraccion se sale
    # de la banda, se ancla al cuantil -- lo que no puede pasar es que un caso salga
    # casi todo corteza.
    if thr is None or not (PAR_FRAC[0] <= float((v < thr).mean()) <= PAR_FRAC[1]):
        thr = float(np.quantile(v, PAR_FRAC_DEF))
    blanca = enc & (suave < thr)
    gris = enc & ~blanca
    if (blanca.sum() < 1000 or gris.sum() < 1000 or
            abs(np.median(suave[gris]) - np.median(suave[blanca])) < PAR_SEP_MIN):
        blanca = enc & (suave < PAR_THR_DEF)      # el caso no separa: respaldo
        gris = enc & ~blanca

    # limpieza: mayoria 3^3 y fuera las componentes minusculas de cada clase (una
    # queda absorbida por la otra, no se pierde encefalo)
    blanca = ndi.median_filter(blanca, size=3) & enc
    blanca = _quita_pequenas(blanca, PAR_MIN_VOX)
    gris = _quita_pequenas(enc & ~blanca, PAR_MIN_VOX)
    blanca = enc & ~gris

    par[gris] = GRIS
    par[blanca] = BLANCA

    # WMH: blanca hipodensa, periventricular y honda (no la corteza)
    if (tis == LCR).any():
        d_lcr = ndi.distance_transform_edt(tis != LCR)
        d_borde = ndi.distance_transform_edt(enc)
        wmh = (blanca & (suave < np.median(suave[blanca]) - WMH_DELTA)
               & (d_lcr < WMH_DIST) & (d_borde > WMH_HONDO))
        par[_quita_pequenas(wmh, WMH_MIN_VOX)] = WMH

    # calcio: denso, pequeno y lejos de vaso/hueso (el borde del vaso con contraste
    # pasa de 130 HU por volumen parcial y no es calcio)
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
    """Medianas por clase: el QC de este paso (objetivo gris ~40, blanca ~24)."""
    r = {}
    for k, v in PAR_NAMES.items():
        m = par == k
        r[v] = round(100.0 * float(m.sum()) / par.size, 3)
        r[f"hu_{v}"] = round(float(np.median(hu[m])), 1) if m.sum() > 100 else None
    if r["hu_gris"] is not None and r["hu_blanca"] is not None:
        r["contraste"] = round(r["hu_gris"] - r["hu_blanca"], 1)
    return r


# --- CLI: derivar el tejido de los 209 mapas ----------------------------------
#   python tejidos.py --workers 6
# Anade la clave `tis` a cada sem/*/*.npz y de paso repara la clase AIR. Escribe
# a un temporal y renombra: si se interrumpe no deja un npz a medias (regenerarlos
# costaria volver a pasar el segmentador en GPU).

def _procesar(args):
    import os
    ds, f = args
    root = _ROOT
    try:
        d = np.load(f)
        hu = C.to_hu(np.load(root / "prep" / ds / f.name)["img"].astype(np.float32))
        # `sem` tiene que quedar EXACTAMENTE como lo dejo pseudolabel.py: si una
        # pasada anterior escribio la clase AIR, se revierte a SOFT (la reparacion
        # solo hacia SOFT->AIR, asi que es reversible). El aire vive en `tis`.
        sem = d["sem"].copy()
        sem[sem == C.AIR] = C.SOFT
        tis = derivar(hu, sem)
        par = derivar_par(hu, sem, tis)
        # OJO: el temporal TIENE que acabar en .npz. `np.savez_compressed` anade
        # ".npz" a cualquier ruta que no lo lleve ya, asi que un ".npz.tmp" acaba
        # escrito como ".npz.tmp.npz" y el renombrado falla.
        tmp = f.parent / (f.stem + ".tmp.npz")
        np.savez_compressed(tmp, sem=sem, ves=d["ves"], tis=tis, par=par,
                            affine=d["affine"], src=d["src"])
        d.close()
        os.replace(tmp, f)
        return f.stem, {"aire": round(100.0 * float((sem == C.AIR).mean()), 2),
                        **resumen(tis), **resumen_par(hu, par)}
    except Exception as e:                      # noqa: BLE001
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
        # el QC de verdad de `par`: si el contraste gris-blanca se va a cero, la
        # etiqueta no esta separando nada y el fine-tune no tendria que aprender
        v = np.array([r["contraste"] for r in ok if r.get("contraste") is not None])
        print(f"  {'contraste g-b':14s} mediana {np.median(v):5.1f} HU "
              f"rango [{v.min():.1f}, {v.max():.1f}]  "
              f"({int((v < PAR_SEP_MIN).sum())} casos por debajo de {PAR_SEP_MIN})")
    print(f"\n{len(ok)} ok, {malos} con error -> sem/tejidos.json")


if __name__ == "__main__":
    _main()
