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

import common as C
import cow_edit as CE

ANATOMIA = RAIZ / "configs" / "anatomia.json"
VARIANTES = RAIZ / "configs" / "cow_variants.yaml"

PASO = 0.25
N_SIGMA = 2.5

OBLIGATORIOS = set(CE.SOURCES) | set(C.OCCLUDABLE) | {"R-Pcom", "L-Pcom", "Acom"}

DOS_EXTREMOS = {
    "Acom":   ("R-A1A2", "L-A1A2"),
    "R-Pcom": ("R-ICA-C6-C7", "R-P1P2"),
    "L-Pcom": ("L-ICA-C6-C7", "L-P1P2"),
}

UNIONES_EXTRA = [("L-VA", "BA")]

PEGA_DISTAL = {"L-VA": "BA"}


_cache = {}


def carga(anatomia=None, variantes=None):
    a, v = str(anatomia or ANATOMIA), str(variantes or VARIANTES)
    if (a, v) not in _cache:
        with open(a, encoding="utf-8") as f:
            est = json.load(f)
        with open(v, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        _cache[(a, v)] = (est, cfg)
    return _cache[(a, v)]


def _similitud(rng, cfg, shape):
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
    e = est["segmentos"][nombre]
    pts = np.array(e["centro"], float)
    modos = np.array(e["modos"], float)
    if modos.size:
        sd = np.array(e["modo_sd"], float)
        b = np.clip(rng.normal(size=len(modos)), -n_sigma, n_sigma)
        pts = pts + ((b * sd) @ modos).reshape(pts.shape)
    return pts


SOLAPE = 0.8


def _engancha(pts, padre_pts, terminal, r_hijo=0.0, r_padre=None):
    if padre_pts is None or len(padre_pts) == 0:
        return pts
    j = (len(padre_pts) - 1 if terminal
         else int(np.argmin(np.linalg.norm(padre_pts - pts[0], axis=1))))
    ancla = padre_pts[j]
    rp = float(r_padre[j]) if r_padre is not None and len(r_padre) == len(padre_pts) \
        else (float(np.mean(r_padre)) if r_padre is not None else 0.0)
    d = ancla - pts[0]
    nd = float(np.linalg.norm(d))
    if nd < 1e-6:
        return pts
    mueve = max(0.0, nd - SOLAPE * (r_hijo + rp))
    return pts + d * (mueve / nd)


def _entre(pts, a, b):
    p0, p1 = pts[0], pts[-1]
    v, w = p1 - p0, np.asarray(b, float) - np.asarray(a, float)
    nv, nw = np.linalg.norm(v), np.linalg.norm(w)
    if nv < 1e-6 or nw < 1e-6:
        return pts + (np.asarray(a, float) - p0)
    u, t = v / nv, w / nw
    c = float(np.dot(u, t))
    k = np.cross(u, t)
    sk = np.linalg.norm(k)
    if sk < 1e-9:
        R = np.eye(3) if c > 0 else -np.eye(3)
    else:
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]) / sk
        R = np.eye(3) + np.sin(np.arccos(np.clip(c, -1, 1))) * K + (1 - c) * (K @ K)
    return a + (pts - p0) @ (R.T * (nw / nv))


def _mas_cerca(linea, p):
    return linea[int(np.argmin(np.linalg.norm(linea - p, axis=1)))]


def _spline(pts, paso=PASO):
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
        u = np.linspace(0, 1, len(pts))
        return np.stack([np.interp(np.linspace(0, 1, n), u, pts[:, d])
                         for d in range(3)], 1)


def _esfera(vol, centro, r, etiqueta):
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


def _dependencias(n):
    d = set(DOS_EXTREMOS.get(n, ()))
    if n in PEGA_DISTAL:
        d.add(PEGA_DISTAL[n])
    p = CE.PARENT.get(n)
    if p is not None:
        d.add(p)
    return d


def _orden_topologico(nombres):
    fuera, pendientes = [], list(nombres)
    while pendientes:
        avance = False
        for n in list(pendientes):
            if not (_dependencias(n) & set(pendientes)):
                fuera.append(n)
                pendientes.remove(n)
                avance = True
        if not avance:
            fuera += pendientes
            break
    return fuera


def _limpia_migajas(vol):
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
    st = ndi.generate_binary_structure(3, 3)
    puentes = []
    for a, b in pares:
        if a not in lineas or b not in lineas:
            continue
        ma_f, mb_f = vol == C.VID[a], vol == C.VID[b]
        if not ma_f.any() or not mb_f.any():
            continue
        idx = np.array(np.nonzero(ma_f | mb_f))
        sl = tuple(slice(max(int(lo) - 2, 0), int(hi) + 3)
                   for lo, hi in zip(idx.min(1), idx.max(1)))
        off = np.array([s.start for s in sl])
        ma, mb = ma_f[sl], mb_f[sl]
        if (ndi.binary_dilation(ma, st) & mb).any():
            continue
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
    fijos = (OBLIGATORIOS | set(obliga)) & set(est["segmentos"])
    hay = set()
    for n in C.VESSEL_NAMES:
        e = est["segmentos"].get(n)
        if e is None:
            continue
        if n in fijos or rng.random() < e.get("presencia", 0.5):
            hay.add(n)
    hay |= fijos
    for n in _orden_topologico(sorted(hay)):
        p = CE.PARENT.get(n)
        if p is not None and p not in hay and n not in fijos:
            hay.discard(n)
    return hay


def arbol(seed=0, variante=None, shape=None, anatomia=None, variantes=None,
          obliga=(), escala_extra=1.0, sim_fija=None, deforma=None):
    est, cfg = carga(anatomia, variantes)
    shape = tuple(shape or C.SHAPE)
    rng = np.random.default_rng(seed)

    frec = cfg["frecuencias"]
    if variante is None:
        nombres = list(frec)
        pesos = np.array([frec[n] for n in nombres], float)
        variante = nombres[int(rng.choice(len(nombres), p=pesos / pesos.sum()))]

    sim = _similitud(rng, cfg, shape)
    if sim_fija is not None:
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
        r = float(np.exp(rng.normal(e["radio_mu"], e["radio_sd"])))
        suelo = (rcfg["min_vox_hypo"] if n in rcfg["segmentos_hypo"]
                 else rcfg["min_vox"])
        r = float(np.clip(r, suelo, rcfg["max_vox"]))

        pts = _aplica(sim, _forma(est, n, rng))
        if deforma is not None:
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

    for n in sorted(lineas, key=lambda k: -float(np.mean(radios[k]))):
        _pinta(vol, lineas[n], radios[n], C.VID[n])

    obligatorias = [(a, b) for a, b in UNIONES_EXTRA]
    obligatorias += [(n, x) for n, ex in DOS_EXTREMOS.items() for x in ex]
    obligatorias += [(h, p) for h, p in CE.PARENT.items()
                     if h in lineas and p in lineas]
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
