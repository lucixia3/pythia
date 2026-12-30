r"""Arbol arterial 100 % sintetico: semilla + parametros -> (DiGraph, ves uint8).

Ningun voxel viene de un sujeto. Lo unico que entra es `configs/anatomia.json`,
que son medias, desviaciones y modos PCA sobre 209 donantes (`stats/ajusta.py`),
mas `configs/cow_variants.yaml`. El resultado es trazable a (semilla, parametros).

El arbol que sale es SIEMPRE el completo. La variante la aplica despues
`cta_gen/cow_edit.apply_variant`, que sigue siendo la unica fuente de verdad para
las 12; aqui solo se elige cual se va a pedir. Asi no hay dos implementaciones de
lo mismo que puedan divergir.

## Lo unico que de verdad importa aqui

`cow_edit` es 99 % nominal, pero el 1 % geometrico decide la hemodinamica y falla
SIN LANZAR EXCEPCION (ADR 001 §5). Este modulo esta construido para que ese 1 %
sea cierto por construccion, no por suerte:

  §5.1  6-conectividad   El barrido avanza en pasos de 0.25 voxeles y estampa
                         esferas de radio >= 1.05 vox. Dos esferas consecutivas
                         solapan siempre, asi que el tubo es 6-conexo.
  §5.2  1 componente     Consecuencia de lo anterior: la polilinea es continua.
  §5.3  hijo en el padre `_engancha` mueve el punto 0 del hijo ENCIMA del padre,
                         y ese punto es el mas cercano al padre por construccion,
                         que es justo lo que `cow_edit._seed_of` va a buscar.
  §5.4  contacto real    Como el punto 0 del hijo esta dentro del padre, hay
                         contacto de sobra para la 26-vecindad de `occlude`.
  §5.5  las 4 fuentes    Van en OBLIGATORIOS: nunca se sortean.
  §5.6  hypo muerde      `radio.min_vox_hypo` da suelo a los A1A2, que si no
                         serian un no-op silencioso.

Los seis se comprueban en `tests/test_arbol.py`. Si alguno falla, esto esta mal.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.ndimage as ndi
import yaml
from scipy.interpolate import splev, splprep

RAIZ = Path(__file__).resolve().parent
for _p in (str(RAIZ), str(RAIZ.parent / "cta_gen")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as C          # noqa: E402
import cow_edit as CE       # noqa: E402

ANATOMIA = RAIZ / "configs" / "anatomia.json"
VARIANTES = RAIZ / "configs" / "cow_variants.yaml"

PASO = 0.25          # voxeles entre esferas consecutivas del barrido
N_SIGMA = 2.5        # truncado de los coeficientes de los modos PCA

# Los que nunca se sortean: sin ellos el grafo de `cow_edit` deja de significar
# nada. Las 4 fuentes (ADR 5.5), las 15 ocluibles y las 3 comunicantes, que son
# las que hacen falta para que `available_variants` devuelva las 12.
OBLIGATORIOS = set(CE.SOURCES) | set(C.OCCLUDABLE) | {"R-Pcom", "L-Pcom", "Acom"}

# Segmentos que UNEN dos vasos y hay que anclar por los DOS extremos.
#
# Anclar solo el proximal (que es lo que basta para un vaso terminal) los rompe:
# el Pcom sale del P1P2 y se va adonde apunte la forma media, que es correr A LO
# LARGO del P1P2 en vez de cruzar hacia la ICA. Medido antes de arreglarlo:
# contacto Pcom-ICA = 0 voxeles (o sea, cero relleno retrogrado nunca, ADR 5.4) y
# de paso el P1P2 partido en 9 trozos.
DOS_EXTREMOS = {
    "Acom":   ("R-A1A2", "L-A1A2"),
    "R-Pcom": ("R-ICA-C6-C7", "R-P1P2"),
    "L-Pcom": ("L-ICA-C6-C7", "L-P1P2"),
}

# Uniones obligatorias que NO son padre-hijo en `CE.PARENT` y por tanto nadie
# garantiza. `BA` cuelga solo de `R-VA` (`cow_edit.PARENT`), asi que la vertebral
# izquierda podria quedarse sin tocar la basilar y su oclusion no afectaria a nada.
UNIONES_EXTRA = [("L-VA", "BA")]

# Las dos vertebrales confluyen en la basilar, pero el arbol de `PARENT` solo
# puede tener un padre por nodo. La izquierda se pega por su extremo DISTAL a la
# basilar; su extremo proximal (la entrada cervical) queda libre, que es lo que
# `cow_edit._seed_of` necesita para las fuentes (`idx[:, argmin(idx[2])]`).
PEGA_DISTAL = {"L-VA": "BA"}


# --------------------------------------------------------------------------------
# configuracion
# --------------------------------------------------------------------------------
_cache = {}


def carga(anatomia=None, variantes=None):
    """Lee los dos ficheros de configuracion (y los cachea)."""
    a, v = str(anatomia or ANATOMIA), str(variantes or VARIANTES)
    if (a, v) not in _cache:
        with open(a, encoding="utf-8") as f:
            est = json.load(f)
        with open(v, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        _cache[(a, v)] = (est, cfg)
    return _cache[(a, v)]


# --------------------------------------------------------------------------------
# muestreo de la forma
# --------------------------------------------------------------------------------
def _similitud(rng, cfg, shape):
    """Escala + rotacion + traslacion comunes a todo el caso.

    Se devuelve para que la etapa 4 pueda aplicar LA MISMA al craneo: si el arbol
    se agranda un 5 % y la cabeza no, los vasos acaban fuera del hueso.
    """
    j = cfg["jitter"]
    s = rng.normal(j["escala_mu"], j["escala_sd"])
    s = np.array([s, s, s]) * (1.0 + rng.normal(0, j["escala_anisotropia"], 3))
    ang = np.deg2rad(rng.normal(0, j["rotacion_grados_sd"], 3))
    cz, sz = np.cos(ang), np.sin(ang)
    Rx = np.array([[1, 0, 0], [0, cz[0], -sz[0]], [0, sz[0], cz[0]]])
    Ry = np.array([[cz[1], 0, sz[1]], [0, 1, 0], [-sz[1], 0, cz[1]]])
    Rz = np.array([[cz[2], -sz[2], 0], [sz[2], cz[2], 0], [0, 0, 1]])
    M = (Rz @ Ry @ Rx) * s
    t = rng.normal(0, j["traslacion_vox_sd"], 3)
    return {"M": M, "t": t, "centro": (np.array(shape) - 1) / 2.0}


def _aplica(sim, pts):
    c = sim["centro"]
    return (np.asarray(pts, float) - c) @ sim["M"].T + c + sim["t"]


def _forma(est, nombre, rng, n_sigma=N_SIGMA):
    """Puntos de control del segmento: media + suma de modos PCA (ADR: agregado)."""
    e = est["segmentos"][nombre]
    pts = np.array(e["centro"], float)
    modos = np.array(e["modos"], float)
    if modos.size:
        sd = np.array(e["modo_sd"], float)
        b = np.clip(rng.normal(size=len(modos)), -n_sigma, n_sigma)
        pts = pts + ((b * sd) @ modos).reshape(pts.shape)
    return pts


SOLAPE = 0.8      # fraccion de (r_padre + r_hijo) que se exige de solape


def _engancha(pts, padre_pts, terminal, r_hijo=0.0, r_padre=None):
    """Acerca el hijo al padre lo JUSTO para que se solapen (ADR 5.3/5.4).

    `terminal=True` -> hacia la punta distal del padre (M1 y A1A2 salen del
    terminus carotideo, no de media ICA). `terminal=False` -> colateral: hacia el
    punto del padre mas cercano a donde la estadistica situa el arranque.

    Es una TRASLACION, no un estirado: la forma muestreada no se deforma, que es
    lo que lo separa de `arbol_ssm.py` (prohibido).

    ## Por que no se estampa el punto 0 sobre el padre

    Las medias ya estan en un marco comun, asi que el hijo NACE donde toca: el
    hueco medido entre la punta de la ICA cervical y el arranque del sifon es de
    8.4 voxeles, y con radios de 4.2 y 3.5 eso ya es contacto. Forzar el punto 0
    hasta la punta del padre movia el sifon 8 voxeles de mas y le metia el tercio
    proximal DENTRO de la cervical: `_seed_of` empataba a distancia 1.0 en 170
    voxeles, la semilla caia a media altura y la geodesica se quedaba en dmax=20
    en vez de los 30-45 que dan los donantes reales. O sea `frac` dejaba de
    significar nada justo en la ICA izquierda, que es una de las 15 ocluibles.

    Con el tope, el hijo se acerca solo hasta solapar `SOLAPE * (r_p + r_h)`.
    """
    if padre_pts is None or len(padre_pts) == 0:
        return pts
    j = (len(padre_pts) - 1 if terminal
         else int(np.argmin(np.linalg.norm(padre_pts - pts[0], axis=1))))
    ancla = padre_pts[j]
    # El radio del padre que importa es el LOCAL en el punto de union, no su media:
    # `radio_perfil` afila el extremo distal, asi que en la punta de la basilar el
    # radio es bastante menor que su media. Usando la media, el L-P1P2 se quedaba a
    # 3.3 voxeles de la basilar (el test exige <= 2) porque el solape calculado no
    # existia de verdad.
    rp = float(r_padre[j]) if r_padre is not None and len(r_padre) == len(padre_pts) \
        else (float(np.mean(r_padre)) if r_padre is not None else 0.0)
    d = ancla - pts[0]
    nd = float(np.linalg.norm(d))
    if nd < 1e-6:
        return pts
    mueve = max(0.0, nd - SOLAPE * (r_hijo + rp))   # 0 si ya se solapan de sobra
    return pts + d * (mueve / nd)


def _entre(pts, a, b):
    """Similitud que lleva el extremo 0 a `a` y el extremo -1 a `b`.

    Rotacion minima (Rodrigues) + escala uniforme + traslacion: la curva conserva
    su curvatura, solo se recoloca. Es lo que hace que un Pcom cruce de verdad de
    la ICA a la PCA en vez de correr pegado a una de las dos.
    """
    p0, p1 = pts[0], pts[-1]
    v, w = p1 - p0, np.asarray(b, float) - np.asarray(a, float)
    nv, nw = np.linalg.norm(v), np.linalg.norm(w)
    if nv < 1e-6 or nw < 1e-6:
        return pts + (np.asarray(a, float) - p0)
    u, t = v / nv, w / nw
    c = float(np.dot(u, t))
    k = np.cross(u, t)
    sk = np.linalg.norm(k)
    if sk < 1e-9:                                   # ya alineados (o al reves)
        R = np.eye(3) if c > 0 else -np.eye(3)
    else:
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]) / sk
        R = np.eye(3) + np.sin(np.arccos(np.clip(c, -1, 1))) * K + (1 - c) * (K @ K)
    return a + (pts - p0) @ (R.T * (nw / nv))


def _mas_cerca(linea, p):
    return linea[int(np.argmin(np.linalg.norm(linea - p, axis=1)))]


def _spline(pts, paso=PASO):
    """Puntos de control -> polilinea densa por B-spline cubico (ADR 5.1)."""
    pts = np.asarray(pts, float)
    largo = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    n = max(int(largo / paso) + 2, len(pts))
    k = min(3, len(pts) - 1)
    if k < 1:
        return pts
    try:
        tck, _ = splprep(pts.T, s=0.0, k=k)
        return np.array(splev(np.linspace(0, 1, n), tck)).T
    except (ValueError, TypeError):
        # puntos de control repetidos: la interpolacion lineal es suficiente
        u = np.linspace(0, 1, len(pts))
        return np.stack([np.interp(np.linspace(0, 1, n), u, pts[:, d])
                         for d in range(3)], 1)


# --------------------------------------------------------------------------------
# rasterizado
# --------------------------------------------------------------------------------
def _esfera(vol, centro, r, etiqueta):
    """Estampa una bola llena. `cow_gen/raster.py:_stamp`, pero en voxeles.

    No se reutiliza el de `cow_gen` porque lleva CANON_SPACING=0.5 mm dentro del
    cuerpo de la funcion y aqui la rejilla es de 0.6: los radios saldrian x1.2.
    """
    ci = np.round(centro).astype(int)
    rc = int(np.ceil(r))
    lo = np.maximum(ci - rc, 0)
    hi = np.minimum(ci + rc + 1, vol.shape)
    if np.any(hi <= lo):
        return
    ejes = np.ogrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    d2 = sum((e - c) ** 2 for e, c in zip(ejes, centro))
    vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]][d2 <= r * r] = etiqueta


def _pinta(vol, linea, radios, etiqueta):
    for p, r in zip(linea, radios):
        _esfera(vol, p, float(r), etiqueta)


# --------------------------------------------------------------------------------
# el arbol
# --------------------------------------------------------------------------------
def _dependencias(n):
    """De quien tiene que estar construido antes que `n`."""
    d = set(DOS_EXTREMOS.get(n, ()))
    if n in PEGA_DISTAL:
        d.add(PEGA_DISTAL[n])
    p = CE.PARENT.get(n)
    if p is not None:
        d.add(p)
    return d


def _orden_topologico(nombres):
    """Primero los que sirven de ancla: `_engancha` y `_entre` los necesitan ya hechos."""
    fuera, pendientes = [], list(nombres)
    while pendientes:
        avance = False
        for n in list(pendientes):
            if not (_dependencias(n) & set(pendientes)):
                fuera.append(n)
                pendientes.remove(n)
                avance = True
        if not avance:                      # ciclo: no deberia pasar, pero no colgamos
            fuera += pendientes
            break
    return fuera


def _limpia_migajas(vol):
    """Deja UNA componente 6-conexa por id (ADR 5.2), sin abrir agujeros.

    Al pintar de grueso a fino, un hijo se come un par de voxeles del padre y deja
    sueltas 1-3 migajas del padre en el cruce. Son irrelevantes en volumen pero
    hacen que `ndi.label` cuente 4 componentes, y sobre todo pueden dejar `dmax`
    calculado sobre la componente equivocada. Cada migaja se cede a la etiqueta
    que la rodea (no se borra: eso si dejaria un hueco en el arbol).
    """
    st = ndi.generate_binary_structure(3, 1)
    cedidas = 0
    for vid in [int(v) for v in np.unique(vol) if v]:
        m = vol == vid
        lab, k = ndi.label(m, structure=st)
        if k <= 1:
            continue
        tam = np.bincount(lab.ravel())
        tam[0] = 0
        mayor = int(tam.argmax())
        for i in range(1, k + 1):
            if i == mayor:
                continue
            trozo = lab == i
            vecinos = vol[ndi.binary_dilation(trozo, st) & ~trozo]
            vecinos = vecinos[vecinos > 0]
            vol[trozo] = np.bincount(vecinos).argmax() if vecinos.size else 0
            cedidas += 1
    return cedidas


def _asegura_contacto(vol, lineas, radios, pares):
    """Ultima red: si un par obligatorio no se toca, se puentea (ADR 5.4).

    Con `DOS_EXTREMOS` las comunicantes ya nacen pegadas, asi que esto no deberia
    saltar nunca; existe porque un fallo de contacto es SILENCIOSO (`origin=inf`
    -> `side="dist"` -> `dist_ok` siempre False) y prefiero un puente registrado
    en el grafo a un caso mudo que no rellena.
    """
    st = ndi.generate_binary_structure(3, 3)        # la de `CE.occlude`
    puentes = []
    for a, b in pares:
        if a not in lineas or b not in lineas:
            continue
        ma_f, mb_f = vol == C.VID[a], vol == C.VID[b]
        if not ma_f.any() or not mb_f.any():
            continue
        # recorte a la caja de los dos: sin el, 30 pares x dilatacion sobre 256^3
        idx = np.array(np.nonzero(ma_f | mb_f))
        sl = tuple(slice(max(int(lo) - 2, 0), int(hi) + 3)
                   for lo, hi in zip(idx.min(1), idx.max(1)))
        off = np.array([s.start for s in sl])
        ma, mb = ma_f[sl], mb_f[sl]
        if (ndi.binary_dilation(ma, st) & mb).any():
            continue
        # EDT y no distancias por pares: dos segmentos de 7000 voxeles darian una
        # matriz de 150 MB, y hay pares mucho mayores.
        dt, idx2 = ndi.distance_transform_edt(~mb, return_indices=True)
        ia = np.array(np.nonzero(ma)).T
        k = int(np.argmin(dt[ma]))
        pa = ia[k]
        pb = idx2[(slice(None), *pa)]
        pa, pb = pa + off, pb + off
        fino = a if np.mean(radios[a]) <= np.mean(radios[b]) else b
        r = float(np.mean(radios[fino]))
        largo = float(np.linalg.norm(pb - pa))
        recta = np.linspace(pa, pb, max(int(largo / PASO) + 2, 2))
        _pinta(vol, recta, np.full(len(recta), r), C.VID[fino])
        puentes.append(f"{a}-{b}")
    return puentes


def _presentes(est, rng, obliga=()):
    """Que segmentos lleva este caso. Los obligatorios siempre; el resto, sorteo.

    `obliga` fuerza segmentos opcionales. Lo usan los tests para no depender de la
    loteria: la AChA sale en el 8 % de los casos, asi que un test que se salte
    cuando no esta seria verde sin haber comprobado nada.
    """
    fijos = (OBLIGATORIOS | set(obliga)) & set(est["segmentos"])
    hay = set()
    for n in C.VESSEL_NAMES:
        e = est["segmentos"].get(n)
        if e is None:
            continue
        if n in fijos or rng.random() < e.get("presencia", 0.5):
            hay.add(n)
    hay |= fijos
    # un hijo sin padre presente rompe la alcanzabilidad: se cae con el padre
    for n in _orden_topologico(sorted(hay)):
        p = CE.PARENT.get(n)
        if p is not None and p not in hay and n not in fijos:
            hay.discard(n)
    return hay


def arbol(seed=0, variante=None, shape=None, anatomia=None, variantes=None,
          obliga=(), escala_extra=1.0, sim_fija=None, deforma=None):
    """Semilla -> (networkx.DiGraph, ves uint8). Cero voxeles de donante.

    `ves` lleva los ids `vid` de `common.VID` (1..36), NO las clases de `sem`:
    es lo que consumen `cow_edit` y `territorios`. La conversion a `sem` es
    `C.VESSEL0 + vid - 1` y la hace la etapa 4.

    `escala_extra` multiplica la escala de la similitud. La usa `ensambla` para
    acoplar el tamano del arbol al de la cabeza: compartir la similitud no basta,
    porque el tamano de cada uno sale ademas de su PROPIO PCA y son independientes.
    Es lo anatomicamente cierto -- una cabeza grande lleva un poligono grande -- y
    reduce el trozo de arbol que se sale de la cabeza y hay que recortar
    (`ensambla._recorta_al_cuerpo`). Medido sobre 6 semillas, voxeles recortados
    con k=1 frente a k acoplada: 2840->2481, 252->204, 68->0, y 0->0 en el resto.

    Es un efecto pequeno. Lo aclaro porque la primera version de este comentario
    lo justificaba con otra cosa -- que evitaba que el arbol quedara aplastado
    contra la calota -- y era FALSO: aquello lo causaba que `cabeza.py` genera una
    cascara de hueso cerrada, sin canal carotideo ni agujero magno, y se arregla
    en `ensambla._abre_forameness`, no aqui.
    """
    est, cfg = carga(anatomia, variantes)
    shape = tuple(shape or C.SHAPE)
    rng = np.random.default_rng(seed)

    # variante pedida (el arbol se construye completo; la aplica `cow_edit`)
    frec = cfg["frecuencias"]
    if variante is None:
        nombres = list(frec)
        pesos = np.array([frec[n] for n in nombres], float)
        variante = nombres[int(rng.choice(len(nombres), p=pesos / pesos.sum()))]

    sim = _similitud(rng, cfg, shape)             # se sortea igual aunque luego se fije: mismo flujo de rng
    if sim_fija is not None:
        # `ensambla` la ajusta para colocar el arbol en la cabeza aprendida (`atlas_arbol.json`)
        sim = dict(sim, M=np.asarray(sim_fija["M"], float), t=np.asarray(sim_fija["t"], float))
    elif escala_extra != 1.0:
        sim = dict(sim, M=sim["M"] * float(escala_extra))
    hay = _presentes(est, rng, obliga)
    rcfg = cfg["radio"]

    vol = np.zeros(shape, np.uint8)
    G = nx.DiGraph(seed=int(seed), variante=variante, shape=shape,
                   similitud={"M": sim["M"].tolist(), "t": sim["t"].tolist()})
    lineas, radios = {}, {}

    for n in _orden_topologico(sorted(hay)):
        e = est["segmentos"][n]
        # el radio va PRIMERO: `_engancha` necesita saber cuanto solapan padre e
        # hijo para decidir cuanto tiene que acercarlos
        r = float(np.exp(rng.normal(e["radio_mu"], e["radio_sd"])))
        suelo = (rcfg["min_vox_hypo"] if n in rcfg["segmentos_hypo"]
                 else rcfg["min_vox"])
        r = float(np.clip(r, suelo, rcfg["max_vox"]))

        pts = _aplica(sim, _forma(est, n, rng))
        if deforma is not None:                   # colocacion aprendida (vasos_aprendidos/coloca.py)
            pts = deforma(n, pts)
        extremos = DOS_EXTREMOS.get(n)
        padre = CE.PARENT.get(n)
        if extremos and all(x in lineas for x in extremos):
            a, b = extremos
            pts = _entre(pts, _mas_cerca(lineas[a], pts[0]),
                         _mas_cerca(lineas[b], pts[-1]))
        elif n in PEGA_DISTAL and PEGA_DISTAL[n] in lineas:
            otro = PEGA_DISTAL[n]
            d = lineas[otro][0] - pts[-1]
            nd = float(np.linalg.norm(d))
            tope = SOLAPE * (r + float(np.mean(radios[otro])))
            pts = pts + d * (max(0.0, nd - tope) / nd) if nd > 1e-6 else pts
        else:
            pts = _engancha(pts, lineas.get(padre),
                            terminal=n in CE.TERMINAL_CHILDREN.get(padre, []),
                            r_hijo=r, r_padre=radios.get(padre))
        linea = _spline(pts)

        perfil = np.array(e["radio_perfil"], float)
        rr = np.clip(r * np.interp(np.linspace(0, 1, len(linea)),
                                   np.linspace(0, 1, len(perfil)), perfil),
                     suelo, rcfg["max_vox"])

        lineas[n], radios[n] = linea, rr
        G.add_node(n, vid=C.VID[n], radio=round(r, 3),
                   largo_vox=round(float(np.linalg.norm(np.diff(linea, axis=0),
                                                        axis=1).sum()), 2))

    # Se pinta de mas GRUESO a mas FINO: asi las comunicantes y las colaterales
    # finas quedan por encima en los cruces y el contacto de `occlude` (26-vecindad)
    # esta garantizado (ADR 5.4). Es el "connectors last" de `cow_gen/raster.py:67`.
    for n in sorted(lineas, key=lambda k: -float(np.mean(radios[k]))):
        _pinta(vol, lineas[n], radios[n], C.VID[n])

    # TODO par padre-hijo tiene que tocarse, no solo las comunicantes: `_seed_of`
    # busca el voxel del hijo mas cercano al CONJUNTO del padre, y si estan
    # separados la semilla cae donde le parece. Medido antes de generalizarlo:
    # el L-P1P2 se quedaba a 2.4 voxeles de la basilar.
    obligatorias = [(a, b) for a, b in UNIONES_EXTRA]
    obligatorias += [(n, x) for n, ex in DOS_EXTREMOS.items() for x in ex]
    obligatorias += [(h, p) for h, p in CE.PARENT.items()
                     if h in lineas and p in lineas]
    # Los dos pasos se pisan y hay que iterarlos:
    #   - limpiar despues de puentear cede al padre justo el trocito del hijo que
    #     lo tocaba y deshace el contacto (pasaba con L-P1P2 y la basilar: la
    #     semilla acababa a 2.4 voxeles del padre);
    #   - puentear despues de limpiar deja el puente como componente suelta.
    # Alternando convergen en dos o tres vueltas, y si no, es un fallo de verdad.
    migajas, puentes = 0, []
    for vuelta in range(4):
        migajas += _limpia_migajas(vol)
        puentes = _asegura_contacto(vol, lineas, radios, obligatorias)
        if not puentes:
            break
    else:
        raise RuntimeError(f"contacto y conectividad no convergen: {puentes}")
    G.graph["migajas_cedidas"] = migajas
    G.graph["puentes_vueltas"] = vuelta
    G.graph["puentes"] = puentes

    for a, b in CE.FLOW:
        if a in G and b in G:
            G.add_edge(a, b, tipo="flujo")
    for a, b in CE.COMM:
        if a in G and b in G:
            G.add_edge(a, b, tipo="comunicante")
            G.add_edge(b, a, tipo="comunicante")

    for n in G:
        G.nodes[n]["n_vox"] = int((vol == C.VID[n]).sum())
    G.graph["lineas"] = {n: np.asarray(l, float) for n, l in lineas.items()}
    return G, vol


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variante", default=None)
    a = ap.parse_args()
    G, ves = arbol(a.seed, a.variante)
    print(f"semilla {a.seed}  variante pedida: {G.graph['variante']}")
    print(f"{G.number_of_nodes()}/36 segmentos, {int((ves > 0).sum())} voxeles")
    print(f"variantes disponibles: {len(CE.available_variants(ves))}/12")
    print(f"ocluibles: {len(CE.occludable(ves))}/15")
