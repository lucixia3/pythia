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

import common as C
import tejidos as T
import cow_edit as CE
import generate as GEN
import common_ncct as N
import infarto as INF

import arbol as A
import cabeza as H


def _pinta_vasos(sem, tis, par, ves):
    hay = ves > 0
    sem = sem.copy()
    sem[hay] = (C.VESSEL0 + ves[hay].astype(np.int16) - 1).astype(np.uint8)
    tis, par = tis.copy(), par.copy()
    tis[hay] = T.NONE
    par[hay] = T.NADA
    return sem, tis, par


def _recorta_al_cuerpo(ves, tis):
    fuera = (tis == T.AIRE) & (ves > 0)
    if not fuera.any():
        return ves, 0
    ves = ves.copy()
    ves[fuera] = 0
    A._limpia_migajas(ves)
    return ves, int(fuera.sum())


def _abre_forameness(sem, margen=1):
    vaso = (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)
    if not vaso.any():
        return sem, 0
    canal = ndi.binary_dilation(vaso, ndi.generate_binary_structure(3, 1),
                                iterations=margen) & (sem == C.BONE)
    sem = sem.copy()
    sem[canal] = C.SOFT
    return sem, int(canal.sum())


def _oclusion_aleatoria(ves, rng, min_vox=200):
    ocl = [a for a in CE.occludable(ves) if int((ves == C.VID[a]).sum()) >= min_vox]
    if not ocl:
        return None, None
    return str(rng.choice(ocl)), float(np.round(rng.uniform(0.20, 0.80), 2))


RAMAS_DISTALES = False
PRIOR_LESION = None


def mascara_lesion(*args, prior=None, **kw):
    return INF.mascara(*args, prior=prior, **kw)


def ensambla(seed=0, variante=None, arteria=None, frac=None, fase=None,
             sano=False, shape=None, cabeza_fn=None):
    rng = np.random.default_rng(seed + 10_000)
    info = {"seed": int(seed)}

    G, ves = A.arbol(seed=seed, variante=variante, shape=shape)
    variante = G.graph["variante"]
    sem, tis, par, info_h = (cabeza_fn or H.cabeza)(seed=seed, sim=G.graph["similitud"], shape=shape)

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

    ves_intacto = ves.copy()
    ves, hecho = CE.apply_variant(ves, variante)
    info["variante"] = variante
    info["variante_ops"] = hecho
    if variante != "CoW completo" and not hecho:
        raise RuntimeError(f"la variante '{variante}' no mordio: caso mal etiquetado")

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
        info["oclusion"] = {"arteria": arteria, "frac": frac,
                            "apagados": list(ocl.get("apagados", [])),
                            "distal_retrogrado": bool(ocl.get("distal_retrogrado", False)),
                            "borrado_frac": round(1 - despues / max(antes, 1), 3)}
        if despues >= antes:
            raise RuntimeError(f"ocluir {arteria} no borro nada distal (ADR 5.1)")
    else:
        info["oclusion"] = None

    sem_intacto, _, _ = _pinta_vasos(sem, tis, par, ves_intacto)
    sem_intacto, _ = _abre_forameness(sem_intacto)
    sem, tis, par = _pinta_vasos(sem, tis, par, ves)
    sem, n_canal = _abre_forameness(sem)
    info["foramenes_vox"] = n_canal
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

    aff = C.target_affine(np.zeros(3))
    les = np.zeros(sem.shape, np.uint8)
    if arteria is not None:
        fase = int(rng.integers(N.SUTIL, N.MARCADO + 1)) if fase is None else int(fase)
        les, det = mascara_lesion(sem_intacto, tis, aff, variant=variante, artery=arteria,
                                  frac=frac, fase=fase, seed=seed,
                                  forma="parametrico", prior=PRIOR_LESION)
        info["lesion"] = det
        if set(det.get("apagados", [])) != set(info["oclusion"]["apagados"]):
            info["lesion"]["AVISO"] = (
                f"apagados distintos: mapa {info['oclusion']['apagados']} vs "
                f"lesion {det.get('apagados')}")
    else:
        info["lesion"] = {"nota": "caso sano, sin oclusion"}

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
