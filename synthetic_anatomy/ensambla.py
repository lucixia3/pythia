r"""Arbol + cabeza + lesion -> el S completo. Etapa 4.

    python -m ensambla --seed 0 --out DIR

Junta lo de las etapas 2 y 3 y aplica, EN EL ORDEN DOCUMENTADO EN EL ADR 001 §4,
las mismas ediciones que hace `cta_gen/generate.py` sobre un donante. Sale un S de
49 canales para la CTA y de 53 para el NCCT, trazable a (semilla, parametros).

## El orden importa y es el del ADR

    1. arbol(seed)                    -> ves con los 36 ids, y la SIMILITUD del caso
    2. cabeza(seed, sim=la misma)     -> sem(SOFT/BONE), tis, par
    3. cow_edit.apply_variant(ves)    -> la variante de CoW
    4. cow_edit.occlude(ves)          -> el trombo y lo que se apaga
    5. componer sem: vaso > BONE > SOFT, y tis/par a NONE bajo el vaso (ADR 2.2)
    6. tejidos.recorta_cuello          -> el cuello no es encefalo
    7. generate.sembrar_leuco/calcio   -> WMH y calcio
    8. infarto.mascara(forma="parametrico") -> les

Los pasos 6, 7 y 8 son codigo de `cta_gen`/`ncct_gen` SIN TOCAR (salvo el flag
`forma`, que es la unica excepcion pactada y no cambia el comportamiento por
defecto).

## Lo que NO se aplica, y por que

`generate.atrofia_cortical` NO se llama. `cabeza.py` ya talla los surcos hasta
alcanzar la `f_surco` medida, con su propio multiplicador de atrofia; encadenar
las dos cosas contaria la atrofia dos veces y sacaria el LCR de distribucion.
La atrofia del caso sintetico se pide por `cabeza.yaml:paciente.atrofia_*`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

RAIZ = Path(__file__).resolve().parent
for _p in (str(RAIZ), str(RAIZ.parent / "cta_gen"), str(RAIZ.parent / "ncct_gen")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as C            # noqa: E402
import tejidos as T           # noqa: E402
import cow_edit as CE         # noqa: E402
import generate as GEN        # noqa: E402  sembrar_leuco / sembrar_calcio
import common_ncct as N       # noqa: E402
import infarto as INF         # noqa: E402

import arbol as A             # noqa: E402
import cabeza as H            # noqa: E402


def _pinta_vasos(sem, tis, par, ves):
    """`ves` (ids 1..36) sobre `sem`, y `tis`/`par` a NONE debajo (ADR 2.2 y 4).

    Precedencia del ADR §4: VASO > BONE > SOFT. Un voxel de hueso marcado como
    vaso pasa a vaso, que es lo que hace `common.semantic_map:151-162` con los
    donantes -- y es lo correcto: la ICA cervical y las vertebrales atraviesan el
    canal carotideo y los agujeros transversos.
    """
    hay = ves > 0
    sem = sem.copy()
    sem[hay] = (C.VESSEL0 + ves[hay].astype(np.int16) - 1).astype(np.uint8)
    tis, par = tis.copy(), par.copy()
    tis[hay] = T.NONE
    par[hay] = T.NADA
    return sem, tis, par


def _recorta_al_cuerpo(ves, tis):
    """Un vaso fuera de la cabeza no existe: el FOV no lo cogio.

    La media de la cabeza sale de los 209 donantes y la del arbol de los que
    tenian cada segmento; no son el mismo subconjunto. Medido: la mayoria de los
    donantes NO tiene tejido por debajo de z~15 (el FOV empieza mas arriba), pero
    la vertebral media llega a z=3 porque se promedio sobre los casos en los que
    si estaba. Resultado: el 26 % de la superficie de la R-VA daba al aire, o sea
    contraste flotando fuera de la cabeza.

    En un donante eso no pasa nunca: si el FOV no cogio el cuello, tampoco cogio
    la arteria. Se recorta igual, y se vuelve a limpiar por si el corte dejo
    trozos sueltos (ADR 5.2).
    """
    fuera = (tis == T.AIRE) & (ves > 0)
    if not fuera.any():
        return ves, 0
    ves = ves.copy()
    ves[fuera] = 0
    A._limpia_migajas(ves)
    return ves, int(fuera.sum())


def _abre_forameness(sem, margen=1):
    """El vaso se abre su canal en el hueso: canal carotideo, agujero magno,
    agujeros transversos.

    `cabeza.py` genera la calota como una CASCARA CERRADA, asi que sin esto los
    vasos que entran al craneo atraviesan 6 mm de hueso macizo. Medido sobre la
    semilla 3 antes de arreglarlo, fraccion de la superficie de cada vaso que era
    hueso: ICA cervical der 21 %, izq 19 %, basilar 19 %, vertebral izq 17 %,
    PICA 13 % -- cuando en los donantes el arbol ENTERO da el 1.1 %. Los donantes
    lo tienen bien porque un craneo de verdad tiene esos agujeros.

    Se quita el hueso a `margen` voxeles del vaso y nada mas: el resto de la
    calota se queda intacta.
    """
    vaso = (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)
    if not vaso.any():
        return sem, 0
    canal = ndi.binary_dilation(vaso, ndi.generate_binary_structure(3, 1),
                                iterations=margen) & (sem == C.BONE)
    sem = sem.copy()
    sem[canal] = C.SOFT
    return sem, int(canal.sum())


def _oclusion_aleatoria(ves, rng, min_vox=200):
    """Arteria y fraccion. Solo entre las que `cow_edit` considera ocluibles y con longitud suficiente: en un
    arbol real adaptado una etiqueta puede ser un trozo de pocos voxeles que `occlude` no sabe partir."""
    ocl = [a for a in CE.occludable(ves) if int((ves == C.VID[a]).sum()) >= min_vox]
    if not ocl:
        return None, None
    return str(rng.choice(ocl)), float(np.round(rng.uniform(0.20, 0.80), 2))


RAMAS_DISTALES = False     # ramas distales (ramas.py): no se usan en el articulo
PRIOR_LESION = None        # genera.py --prior_lesion: otro mapa de frecuencia de infarto del atlas (None = lesionfreq_COW0)


def mascara_lesion(*args, prior=None, **kw):
    """`infarto.mascara` con el mapa `prior` del atlas (None = `lesionfreq_COW0`; si no esta, uniforme)."""
    return INF.mascara(*args, prior=prior, **kw)


def ensambla(seed=0, variante=None, arteria=None, frac=None, fase=None,
             sano=False, shape=None, cabeza_fn=None):
    """Semilla -> dict con sem, tis, par, les, affine e info. Cero voxeles de donante.

    `arteria=None` sortea una de las ocluibles; `sano=True` no ocluye nada y deja
    `les` a cero (hace falta: no todos los casos de un lote deben tener infarto).
    """
    rng = np.random.default_rng(seed + 10_000)      # no comparte flujo con arbol/cabeza
    info = {"seed": int(seed)}

    G, ves = A.arbol(seed=seed, variante=variante, shape=shape)
    variante = G.graph["variante"]
    # `cabeza_fn`: por defecto la parametrica (`cabeza.cabeza`); la fuente `aprendida` pasa
    # `cabeza_aprendida.cabeza`. Todo lo demas (arbol, variante, oclusion, siembra, lesion) es igual.
    sem, tis, par, info_h = (cabeza_fn or H.cabeza)(seed=seed, sim=G.graph["similitud"], shape=shape)

    # Compartir la similitud NO basta: el tamano de la cabeza sale ademas de sus
    # propios modos PCA, independientes de los del arbol. Se mide cuanto se aparta
    # esta cabeza de la media (descontando lo que ya aporta la similitud) y se
    # reconstruye el arbol a esa escala. Sin esto, una cabeza pequena deja los
    # vasos aplastados contra la calota.
    est_h = H.carga()[0]
    det = float(abs(np.linalg.det(np.asarray(G.graph["similitud"]["M"], float))))
    esperado = est_h["intra_ml"]["mu"] * det
    k = float(np.clip((info_h["intra_ml"] / max(esperado, 1e-6)) ** (1 / 3), 0.85, 1.18))
    if abs(k - 1.0) > 0.01:
        G, ves = A.arbol(seed=seed, variante=variante, shape=shape, escala_extra=k)
        variante = G.graph["variante"]

    ves, n_fuera = _recorta_al_cuerpo(ves, tis)
    faltan = [s for s in CE.SOURCES if not CE.present(ves, s)]
    if faltan:
        raise RuntimeError(f"el recorte al cuerpo se llevo fuentes: {faltan} (ADR 5.5)")

    # ramas distales (M3, A3, P3P4) hacia la corteza de cada territorio: `arbol.py` termina en la M2
    if RAMAS_DISTALES:
        import ramas as RD
        ves, n_ramas = RD.ramas_distales(ves, tis, par, np.random.default_rng(seed + 20_000))
        info["ramas_distales"] = n_ramas

    info["cabeza"] = info_h
    info["arbol"] = {**(info.get("arbol") or {}), "segmentos": G.number_of_nodes(),
                     "puentes": G.graph["puentes"],
                     "migajas": G.graph["migajas_cedidas"],
                     "escala_por_cabeza": round(k, 4),
                     "recortado_fuera_vox": n_fuera}

    # --- variante de CoW: la aplica `cow_edit`, no nosotros -------------------
    ves_intacto = ves.copy()          # para `infarto.mascara`, ver mas abajo
    ves, hecho = CE.apply_variant(ves, variante)
    info["variante"] = variante
    info["variante_ops"] = hecho
    if variante != "CoW completo" and not hecho:
        raise RuntimeError(f"la variante '{variante}' no mordio: caso mal etiquetado")

    # --- oclusion --------------------------------------------------------------
    sorteada = False
    if sano:
        arteria, frac = None, None
    elif arteria is None:
        arteria, frac = _oclusion_aleatoria(ves, rng)
        sorteada = True
    if frac is None and arteria is not None:
        frac = float(np.round(rng.uniform(0.20, 0.80), 2))

    trombo = None
    if arteria is not None:
        # en un arbol real una etiqueta puede estar partida y el tramo unido a su padre ser demasiado corto
        # para `occlude`: si la arteria era sorteada, se sortea otra
        descartadas = []
        while True:
            try:
                antes = int((ves == C.VID[arteria]).sum())
                ves_o, trombo, ocl = CE.occlude(ves, arteria, frac=frac, rng=rng, variante=variante)
                break
            except ValueError:
                if not sorteada:
                    raise
                descartadas.append(arteria)
                quedan = [x for x in CE.occludable(ves) if x not in descartadas]
                if not quedan:
                    raise
                arteria = str(rng.choice(quedan))
        ves = ves_o
        despues = int((ves == C.VID[arteria]).sum())
        # `distal_retrogrado` es la razon por la que un caso puede salir SIN infarto
        # teniendo una oclusion: la colateral rellena el territorio por detras.
        # Ejemplo real de este generador: PCA fetal derecha + oclusion de R-P1P2 ->
        # el Pcom engrosado llena la PCA desde la ICA y no cae nada. Es la
        # hemodinamica correcta, y es justo para lo que existe `cow_edit`; sin
        # registrarlo parece un fallo mudo.
        info["oclusion"] = {"arteria": arteria, "frac": frac,
                            "apagados": list(ocl.get("apagados", [])),
                            "distal_retrogrado": bool(ocl.get("distal_retrogrado", False)),
                            "borrado_frac": round(1 - despues / max(antes, 1), 3)}
        if despues >= antes:
            raise RuntimeError(f"ocluir {arteria} no borro nada distal (ADR 5.1)")
    else:
        info["oclusion"] = None

    # --- composicion, en el orden del ADR §4 -----------------------------------
    # OJO: `infarto.mascara` NO acepta un mapa ya ocluido. Reconstruye `ves` a
    # partir de `sem` y aplica la variante Y la oclusion ella misma
    # (`infarto.py:226-238`), asi que hay que darle el arbol INTACTO, igual que un
    # donante. Pasandole el ocluido, la segunda oclusion no encuentra nada que
    # apagar y sale "no cae ningun territorio": un caso con oclusion de ICA y cero
    # infarto, sin ningun error.
    sem_intacto, _, _ = _pinta_vasos(sem, tis, par, ves_intacto)
    sem_intacto, _ = _abre_forameness(sem_intacto)
    sem, tis, par = _pinta_vasos(sem, tis, par, ves)
    sem, n_canal = _abre_forameness(sem)
    info["foramenes_vox"] = n_canal
    # el hueso que se quita deja `tis`/`par` a NONE bajo SOFT: lo rellena la misma
    # funcion que usa `generate.py` tras una oclusion (generate.py:185-202)
    tis, par = GEN.rellena_tejido(sem, tis, par)
    tis, par = T.recorta_cuello(sem, tis, par)
    cfg_h = H.carga()[1]
    fz = float(np.clip(rng.normal(cfg_h["leuco"]["fazekas_mu"],
                                  cfg_h["leuco"]["fazekas_sd"]), 0, 3))
    nc = float(np.clip(rng.normal(cfg_h["calcio"]["focos_mu"],
                                  cfg_h["calcio"]["focos_sd"]), 0, 30))
    par = GEN.sembrar_leuco(tis, par, rng, fz)
    par = GEN.sembrar_calcio(tis, par, rng, nc)
    info["fazekas"], info["focos_calcio"] = round(fz, 2), round(nc, 1)

    # --- lesion -----------------------------------------------------------------
    aff = C.target_affine(np.zeros(3))
    les = np.zeros(sem.shape, np.uint8)
    if arteria is not None:
        fase = int(rng.integers(N.SUTIL, N.MARCADO + 1)) if fase is None else int(fase)
        les, det = mascara_lesion(sem_intacto, tis, aff, variant=variante, artery=arteria,
                                  frac=frac, fase=fase, seed=seed,
                                  forma="parametrico", prior=PRIOR_LESION)     # sin banco de formas
        info["lesion"] = det
        # los dos caminos tienen que coincidir: si `mascara` ve otros segmentos
        # apagados que los que borro `occlude`, la lesion no corresponde al mapa
        if set(det.get("apagados", [])) != set(info["oclusion"]["apagados"]):
            info["lesion"]["AVISO"] = (
                f"apagados distintos: mapa {info['oclusion']['apagados']} vs "
                f"lesion {det.get('apagados')}")
    else:
        info["lesion"] = {"nota": "caso sano, sin oclusion"}

    # `ves_intacto` va en la salida para que `metrics.py` pueda comparar el arbol
    # con el de los donantes, que estan SIN ocluir. Medir `ocluibles` sobre el mapa
    # ya ocluido daba 14/15 contra 15/15 y parecia un desplazamiento: era comparar
    # dos cosas distintas.
    return {"sem": sem, "tis": tis, "par": par, "les": les,
            "ves": ves, "ves_intacto": ves_intacto, "trombo": trombo,
            "affine": aff, "info": info}


def guarda(caso, destino):
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destino / "S.npz", sem=caso["sem"], tis=caso["tis"],
                        par=caso["par"], les=caso["les"], ves=caso["ves"],
                        ves_intacto=caso["ves_intacto"], affine=caso["affine"])
    (destino / "info.json").write_text(
        json.dumps(caso["info"], indent=1, ensure_ascii=False, default=str),
        encoding="utf-8")
    return destino


def resumen(caso):
    i = caso["info"]
    o = i["oclusion"]
    n = int((caso["les"] > 0).sum())
    cola = H.resumen(i["cabeza"]) if "cabeza" in i else f"donante {i.get('donante', '?')}"
    return (f"seed {i['seed']:4d} | {i['variante']:26s} | "
            f"{(o['arteria'] + ' @' + str(o['frac'])) if o else 'sin oclusion':22s} | "
            f"apagados {len(o['apagados']) if o else 0:2d} | "
            f"lesion {n * C.SPACING ** 3 / 1000:6.1f} ml | " + cola)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variante", default=None)
    ap.add_argument("--arteria", default=None)
    ap.add_argument("--frac", type=float, default=None)
    ap.add_argument("--sano", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    caso = ensambla(a.seed, a.variante, a.arteria, a.frac, sano=a.sano)
    print(resumen(caso))
    if a.out:
        print(f"-> {guarda(caso, a.out)}")
