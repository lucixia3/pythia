r"""Craneo y parenquima 100 % sinteticos: semilla -> (sem, tis, par).

Ningun voxel viene de un sujeto. Entra `configs/cabeza.json` (medias, modos PCA y
fracciones medidas en agregado sobre 209 donantes) y `configs/cabeza.yaml` (los
mandos). Sale un S parcial que cumple el ADR 001: `sem` con SOFT y BONE, `tis` con
ENCEFALO / EXTRA / LCR / AIRE, `par` con GRIS y BLANCA. Los vasos los pone la
etapa 4; WMH y calcio los siembra `cta_gen/generate.py`, que ya existe.

## Como esta parametrizada

Tres funciones radiales desde el centro de la rejilla, en armonicos esfericos
reales de grado 6:

    r_cerebro(t,f)   frontera del compartimento intracraneal
    + grosor          calota, hacia fuera
    r_piel(t,f)       superficie externa (mirando hacia abajo, el cuello)

Con eso salen las cuatro regiones de un tiron, y el cuello sale gratis: hacia
abajo el rayo atraviesa la base del craneo y sigue por tejido blando.

## La cabeza esta truncada y eso NO es un bug

La rejilla canonica (154x154x115 mm) no cabe una cabeza: el encefalo llega al
corte z=191 en los 209 donantes. Por eso `ajusta_cabeza.py` solo mide las
direcciones que no tocan el borde del FOV (79 % para el cerebro, 61 % para la
piel) y los armonicos de orden bajo extrapolan el resto. Aqui se genera la cabeza
ENTERA en el espacio continuo y se recorta la rejilla, que es como se truncaron
los donantes; asi la distribucion que ve el pintor es la misma.

## Que se calibra y contra que

Contra la distribucion con la que se entreno cada pintor, NO contra la verdad
anatomica (ADR 6.2). El grosor del manto de gris y el umbral de los surcos se
resuelven por biseccion hasta alcanzar `f_gris` y `f_surco` medidas. Si el valor
que sale se aparta mucho de lo anatomico, se dice, no se esconde:
`resumen()` devuelve las dos cifras.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import yaml
from scipy.special import sph_harm_y      # `sph_harm` ya NO existe en scipy 1.17

RAIZ = Path(__file__).resolve().parent
for _p in (str(RAIZ), str(RAIZ.parent / "cta_gen")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as C          # noqa: E402
import tejidos as T         # noqa: E402

CABEZA_JSON = RAIZ / "configs" / "cabeza.json"
CABEZA_YAML = RAIZ / "configs" / "cabeza.yaml"

N_TETA, N_PHI = 512, 1024      # tabla angular; a grado 6 sobra de resolucion
_cache = {}


def carga(json_=None, yaml_=None):
    import json as _json
    a, b = str(json_ or CABEZA_JSON), str(yaml_ or CABEZA_YAML)
    if (a, b) not in _cache:
        with open(a, encoding="utf-8") as f:
            est = _json.load(f)
        with open(b, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        _cache[(a, b)] = (est, cfg)
    return _cache[(a, b)]


# --------------------------------------------------------------------------------
# armonicos esfericos
# --------------------------------------------------------------------------------
def base_sh(t, f, grado):
    """Base real, (N, (grado+1)^2). Mismo orden que `stats/ajusta_cabeza.py`."""
    cols = []
    for l in range(grado + 1):
        for m in range(-l, l + 1):
            y = sph_harm_y(l, abs(m), t, f)
            if m == 0:
                cols.append(y.real)
            elif m > 0:
                cols.append(np.sqrt(2) * (-1) ** m * y.real)
            else:
                cols.append(np.sqrt(2) * (-1) ** m * y.imag)
    return np.stack(cols, 1)


_tabla_base = {}


def _tabla(coef, grado):
    """Coeficientes -> tabla r(teta, phi) de N_TETA x N_PHI.

    Se tabula en vez de evaluar los armonicos en los 12.6 M de voxeles: la base
    de grado 6 son 49 columnas, y 49 x 12.6 M en float64 son 4.9 GB.
    """
    if grado not in _tabla_base:
        t = np.linspace(0, np.pi, N_TETA)
        f = np.linspace(-np.pi, np.pi, N_PHI)
        tt, ff = np.meshgrid(t, f, indexing="ij")
        _tabla_base[grado] = base_sh(tt.ravel(), ff.ravel(), grado)
    return (_tabla_base[grado] @ np.asarray(coef)).reshape(N_TETA, N_PHI)


def _interp(tabla, teta, phi):
    """Bilineal sobre la tabla angular. Con vecino mas proximo el borde del
    craneo sale escalonado a radio grande (0.7 deg x 100 vox = 1.2 voxeles)."""
    u = np.clip(teta / np.pi, 0, 1) * (N_TETA - 1)
    v = np.mod(phi + np.pi, 2 * np.pi) / (2 * np.pi) * (N_PHI - 1)
    i0 = np.floor(u).astype(np.int32)
    j0 = np.floor(v).astype(np.int32)
    i1 = np.minimum(i0 + 1, N_TETA - 1)
    j1 = np.minimum(j0 + 1, N_PHI - 1)
    du, dv = (u - i0).astype(np.float32), (v - j0).astype(np.float32)
    return ((tabla[i0, j0] * (1 - du) + tabla[i1, j0] * du) * (1 - dv) +
            (tabla[i0, j1] * (1 - du) + tabla[i1, j1] * du) * dv)


def _muestrea(bloque, rng, n_sigma):
    """mu + suma de modos PCA truncados. La estadistica agregada, sin individuos."""
    mu = np.array(bloque["mu"], float)
    modos = np.array(bloque["modos"], float)
    if modos.size == 0:
        return mu
    sd = np.array(bloque["modo_sd"], float)
    b = np.clip(rng.normal(size=len(modos)), -n_sigma, n_sigma)
    return mu + (b * sd) @ modos


# --------------------------------------------------------------------------------
# piezas parametricas
# --------------------------------------------------------------------------------
def _elipsoide(rel, centro, p, escala=1.0):
    """[dx,dy,dz,rx,ry,rz] -> mascara. `rel` son las coordenadas ya centradas."""
    d = np.array(p[:3], float) * escala + centro
    r = np.maximum(np.array(p[3:], float) * escala, 0.8)
    return (((rel[0] - d[0]) / r[0]) ** 2 + ((rel[1] - d[1]) / r[1]) ** 2 +
            ((rel[2] - d[2]) / r[2]) ** 2) <= 1.0


SUB = 2      # paso de submuestreo para las bisecciones


def _biseccion(f, lo, hi, objetivo, n=18):
    """Busca x en [lo,hi] con f(x) ~ objetivo. f tiene que ser monotona creciente.

    Las tres bisecciones (ventriculo, surco, manto) se resuelven sobre una rejilla
    de paso SUB: son FRACCIONES de volumen, asi que el submuestreo no las sesga, y
    baja el coste de 55 s a unos pocos. El parametro que sale se aplica luego a
    resolucion completa.
    """
    mejor = None
    for _ in range(n):
        x = 0.5 * (lo + hi)
        v = f(x)
        mejor = x
        if v < objetivo:
            lo = x
        else:
            hi = x
    return mejor


def _sub(a, s=SUB):
    return a[::s, ::s, ::s]


# --------------------------------------------------------------------------------
# el generador
# --------------------------------------------------------------------------------
# Ventriculos del modelo 02 en vez de elipsoides. Se apaga con
# PYTHIA_VENT_ELIPSOIDES=1, que es lo que hace la suite para medir el camino viejo.
import os as _os
USAR_MODELO_VENT = _os.environ.get("PYTHIA_VENT_ELIPSOIDES", "") != "1"

# Fraccion de LCR PROFUNDO del corpus de NCCT (n=15, mediana), que es con lo que se
# entreno el pintor. Los mapas de donante de CTA dan 0.1-3.3 % porque 
# apenas ve el ventriculo con contraste; usar aquella cifra dejaba el objetivo corto
# por construccion.
F_VENT_CORPUS = 0.093


def cabeza(seed=0, shape=None, sim=None, json_=None, yaml_=None):
    """Semilla -> (sem, tis, par, info). Cero voxeles de donante.

    `sim` es la similitud de `arbol.arbol` (`G.graph["similitud"]`). Hay que
    pasarle LA MISMA o el arbol acaba fuera del hueso: si los vasos se agrandan un
    5 % y la cabeza no, la ICA cervical se sale por el lado.
    """
    est, cfg = carga(json_, yaml_)
    shape = tuple(shape or C.SHAPE)
    rng = np.random.default_rng(seed)
    grado = int(est["grado"])
    centro = (np.array(shape) - 1) / 2.0

    # --- coordenadas, con la similitud del caso aplicada al reves --------------
    ejes = [np.arange(s, dtype=np.float32) - c for s, c in zip(shape, centro)]
    X, Y, Z = np.meshgrid(*ejes, indexing="ij")
    if sim is not None:
        M = np.asarray(sim["M"], float)
        t = np.asarray(sim["t"], float)
        Mi = np.linalg.inv(M).astype(np.float32)
        P = np.stack([X - t[0], Y - t[1], Z - t[2]], -1) @ Mi.T
        X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
        del P
    rel = (X, Y, Z)

    r = np.sqrt(X * X + Y * Y + Z * Z)
    teta = np.arccos(np.clip(np.divide(Z, r, out=np.zeros_like(r), where=r > 0), -1, 1))
    phi = np.arctan2(Y, X)

    # --- las tres superficies --------------------------------------------------
    ns = float(cfg["forma"]["n_sigma"])
    r_cer = _interp(_tabla(_muestrea(est["cerebro"], rng, ns), grado), teta, phi)
    r_pie = _interp(_tabla(_muestrea(est["piel"], rng, ns), grado), teta, phi)
    g = est["grosor_calota_vox"]
    grosor = float(np.clip(g["mu"] * rng.normal(cfg["forma"]["grosor_mu"],
                                                cfg["forma"]["grosor_sd"]),
                           g["min"], g["max"]))
    r_pie = np.maximum(r_pie, r_cer + grosor + 2.0)      # la piel va siempre fuera
    del teta, phi

    intra = r < r_cer
    hueso = (r >= r_cer) & (r < r_cer + grosor)

    # El espesor del tejido blando se resuelve por biseccion hasta el volumen
    # extracraneal medido (ver cabeza.yaml:forma.extra_ml): la extrapolacion de
    # `r_piel` sobre el 38 % de direcciones que no se pudieron medir daba una
    # cabeza demasiado gruesa.
    fuera_hueso = r_cer + grosor
    obj_extra = float(np.clip(rng.normal(cfg["forma"]["extra_ml"],
                                         cfg["forma"]["extra_ml_sd"]), 120.0, 620.0))
    obj_vox = obj_extra * 1000.0 / C.SPACING ** 3
    r_s, fh_s, rp_s = _sub(r), _sub(fuera_hueso), _sub(r_pie)
    k_sub0 = SUB ** 3
    kk = _biseccion(
        lambda x: float(((r_s >= fh_s) &
                         (r_s < fh_s + (rp_s - fh_s) * x)).sum()) * k_sub0,
        0.02, 1.60, obj_vox)
    r_pie = fuera_hueso + (r_pie - fuera_hueso) * kk
    del r_s, fh_s, rp_s
    blando = (r >= fuera_hueso) & (r < r_pie)

    sem = np.full(shape, C.SOFT, np.uint8)
    sem[hueso] = C.BONE
    tis = np.full(shape, T.NONE, np.uint8)
    tis[intra] = T.ENCEFALO
    tis[blando] = T.EXTRA
    tis[r >= r_pie] = T.AIRE
    del r, r_cer, r_pie, blando

    n_intra = int(intra.sum())
    if n_intra < 50_000:
        raise RuntimeError(f"compartimento intracraneal absurdo: {n_intra} voxeles")

    # --- ventriculos -----------------------------------------------------------
    p = cfg["paciente"]
    k_vent = float(np.clip(np.exp(rng.normal(p["vent_log_mu"], p["vent_log_sd"])),
                           *p["vent_lim"]))
    obj_vent = est["f_vent"]["mu"] * k_vent * n_intra
    vc = np.array(est["vent_centro"], float)
    piezas = [np.array(q, float) for q in cfg["ventriculo"]["lateral"]]
    piezas += [np.array([-q[0], q[1], q[2], q[3], q[4], q[5]]) for q in piezas]
    piezas.append(np.array(cfg["ventriculo"]["tercero"], float))

    rel_s = tuple(_sub(a) for a in rel)
    intra_s = _sub(intra)
    k_sub = SUB ** 3

    def _vol_vent(s):
        m = np.zeros(intra_s.shape, bool)
        for q in piezas:
            m |= _elipsoide(rel_s, vc, q, s)
        return float((m & intra_s).sum()) * k_sub

    # el tope alto tiene que dar margen a `vent_lim[1]` (3.2x): con 2.60 la
    # biseccion saturaba en los casos de ventriculomegalia y se quedaba corta
    s = _biseccion(_vol_vent, 0.28, 3.80, obj_vent)
    vent = np.zeros(shape, bool)
    for q in piezas:
        vent |= _elipsoide(rel, vc, q, s)
    vent &= intra
    info_vent = {"elipsoides": True}

    # --- ventriculos del modelo 02, si esta disponible --------------------------
    # Los elipsoides SATURAN (ver la nota de `vent_saturado` mas abajo): techo
    # practico f_vent ~ 0.03 y, medido sobre un caso real, 0.007. El modelo
    # `02_parenquima` da 0.058 con la forma en C y las astas, dentro de la
    # distribucion real (z -1.6). El objetivo de volumen lo sigue fijando ESTE
    # fichero con su `k_vent` sorteado; del modelo sale solo la FORMA.
    #
    # Detras de un interruptor y con `except` ancho a proposito: `cabeza.py` no
    # puede depender de que haya torch ni checkpoint. Sin ellos se sigue con los
    # elipsoides y los 189 tests de las etapas 1-6 pasan igual.
    if USAR_MODELO_VENT:
        try:
            import ventriculos as V
            # El objetivo NO es `obj_vent`. Ese sale de `est["f_vent"]["mu"]`,
            # medido sobre los mapas de donante de CTA -- y esos tienen 0.1-3.3 %
            # de ventriculos porque `tejidos.py` apenas los encuentra con contraste.
            # El pintor de NCCT se entreno con el corpus, que tiene 10.9 %, y este
            # fichero se calibra contra la distribucion del PINTOR, no contra la
            # anatomia (ver el docstring del modulo). Asi que el objetivo es el del
            # corpus, escalado por el mismo `k_vent` sorteado del caso.
            obj_corpus = F_VENT_CORPUS * k_vent * n_intra
            v2, iv = V.genera(seed, shape, intra, objetivo=obj_corpus)
            iv["obj_donante"] = int(obj_vent)
            iv["obj_corpus"] = int(obj_corpus)
            if v2.any():
                vent = v2
                info_vent = {"elipsoides": False, **iv}
        except Exception as ex:                                   # noqa: BLE001
            info_vent = {"elipsoides": True, "modelo_fallo": repr(ex)[:120]}

    # --- surcos: conjunto de nivel de un campo aleatorio suave -----------------
    sc = cfg["surcos"]
    dt = ndi.distance_transform_edt(intra).astype(np.float32)
    banda = intra & (dt > sc["min_prof"]) & (dt < sc["banda"]) & ~vent
    campo = ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32),
                                sc["sigma"])
    campo /= max(float(campo.std()), 1e-6)
    k_atr = float(np.clip(rng.normal(p["atrofia_mu"], p["atrofia_sd"]), *p["atrofia_lim"]))
    obj_surco = est["f_surco"]["mu"] * k_atr * n_intra
    banda_s, campo_s = _sub(banda), np.abs(_sub(campo))
    eps = _biseccion(lambda e: float((banda_s & (campo_s < e)).sum()) * k_sub,
                     0.0, 2.5, obj_surco)
    del banda_s, campo_s
    surco = banda & (np.abs(campo) < eps)
    del campo, banda

    tis[vent | surco] = T.LCR

    # --- gris y blanca ---------------------------------------------------------
    encefalo = tis == T.ENCEFALO
    n_enc = int(encefalo.sum())
    dt_lcr = ndi.distance_transform_edt(~(tis == T.LCR) & ~(tis == T.EXTRA) &
                                        (sem != C.BONE)).astype(np.float32)
    # El manto cortical se mide desde la superficie EXTERNA y desde los surcos --
    # es el plegamiento lo que hace que el 61 % del encefalo sea gris -- pero NO
    # desde los ventriculos: la corteza no rodea al ventriculo, y el tejido
    # periventricular es sustancia BLANCA.
    #
    # Contandolos, el anillo periventricular salia GRIS, y con el `sembrar_leuco`
    # de `generate.py` no encontraba nada que convertir en WMH porque solo toca
    # voxeles BLANCA: f_wmh = 0.0000 exacto en los 6 casos del lote de prueba,
    # frente a 0.0084 en los donantes.
    dprof = ndi.distance_transform_edt(encefalo | vent).astype(np.float32)
    nucleos = np.zeros(shape, bool)
    for q in cfg["nucleos"]["lista"]:
        nucleos |= _elipsoide(rel, np.zeros(3), np.array(q, float))
    nucleos &= encefalo

    obj_gris = est["f_gris"]["mu"] * n_enc
    dprof = np.where(encefalo, dprof, 0.0).astype(np.float32)
    dprof_s, nuc_s, enc_s = _sub(dprof), _sub(nucleos), _sub(encefalo)
    manto = _biseccion(
        lambda x: float(((dprof_s <= x) | nuc_s)[enc_s].sum()) * k_sub,
        0.5, 30.0, obj_gris)
    del dprof_s, nuc_s, enc_s
    gris = encefalo & ((dprof <= manto) | nucleos)

    par = np.zeros(shape, np.uint8)
    par[encefalo] = T.BLANCA
    par[gris] = T.GRIS

    # Orla de CALCIO en el borde intracraneal: no es calcio, es como `derivar_par`
    # etiqueta la interfaz cerebro/craneo en los donantes (ver cabeza.yaml:calcio).
    # Es DISPERSO, no una orla continua: una capa de un solo voxel sobre una
    # superficie tan plegada ya es el 17 % del encefalo, muy por encima del 0.23 %
    # que se busca. Se toma la banda del borde y dentro se eligen parches con el
    # mismo truco que los surcos (umbral sobre un campo aleatorio suave).
    cc = cfg["calcio"]
    obj_ca = float(np.clip(rng.normal(cc["borde_frac"], cc["borde_frac_sd"]),
                           0.0005, 0.006)) * n_enc
    # La banda se mide desde el borde INTRACRANEAL, no desde la superficie plegada
    # del encefalo: con `dprof` la pared de un surco cuenta como borde y el calcio
    # salia a profundidad mediana 9-11 voxeles, cuando en los donantes esta a 2-5.
    d_intra = ndi.distance_transform_edt((tis == T.ENCEFALO) | (tis == T.LCR))
    banda_ca = encefalo & (d_intra <= cc["borde_prof_max"])
    campo_ca = ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), 2.0)
    campo_ca /= max(float(campo_ca.std()), 1e-6)
    bs, cs = _sub(banda_ca), _sub(campo_ca)
    eps_ca = _biseccion(lambda e: float((bs & (cs < e)).sum()) * k_sub, -4.0, 4.0, obj_ca)
    par[banda_ca & (campo_ca < eps_ca)] = T.CALCIO
    del campo_ca, banda_ca, bs, cs

    # OJO: `manto` es el UMBRAL de la biseccion, no un espesor comparable con el
    # de los donantes. Lo que `ajusta_cabeza.py` mide sobre ellos es
    # 2*mediana(EDT dentro de GRIS); comparar una cosa con la otra es el mismo
    # error de "medir distinto en cada lado" que ya me costo un diagnostico falso
    # antes en este proyecto. Aqui se recalcula con la formula IDENTICA.
    grosor_gris = (float(np.median(ndi.distance_transform_edt(gris)[gris])) * 2
                   if int(gris.sum()) > 1000 else float("nan"))

    info = {
        "seed": int(seed),
        "grosor_calota_vox": round(grosor, 2),
        "grosor_gris_vox": round(grosor_gris, 2),
        "manto_umbral_vox": round(float(manto), 2),
        "grosor_gris_donante": est["grosor_gris_vox"]["mu"],
        "eps_surco": round(float(eps), 3),
        "escala_vent": round(float(s), 3),
        "k_vent": round(k_vent, 3),
        # El modelo de elipsoides SATURA: por encima de un factor ~3.8 las piezas
        # crecen fuera del encefalo y se las come el recorte `& intra`. Techo
        # practico f_vent ~ 0.03, cuando los donantes llegan a 0.098. O sea la
        # hidrocefalia severa NO es representable con esta parametrizacion. Se
        # marca para que se vea en el informe de la etapa 6 en vez de aparecer
        # como un objetivo incumplido sin explicacion.
        "vent_saturado": bool(s > 3.7),
        "ventriculos": info_vent,
        "k_atrofia": round(k_atr, 3),
        "intra_ml": round(n_intra * C.SPACING ** 3 / 1000, 1),
        "f_vent": round(float(vent.sum()) / n_intra, 4),
        "f_surco": round(float(surco.sum()) / n_intra, 4),
        "f_gris": round(float(gris.sum()) / max(n_enc, 1), 4),
    }
    del dt, dt_lcr, dprof
    return sem, tis, par, info


def resumen(info):
    return (f"intra {info['intra_ml']:.0f} ml | calota {info['grosor_calota_vox']} vox | "
            f"gris {info['grosor_gris_vox']} vox (donante {info['grosor_gris_donante']}) | "
            f"vent {info['f_vent']:.3f} surco {info['f_surco']:.3f} f_gris {info['f_gris']:.3f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sem, tis, par, info = cabeza(a.seed)
    print(resumen(info))
