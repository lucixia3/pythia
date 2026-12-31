import numpy as np
from scipy import ndimage as ndi

import common as C

V = C.VID

FLOW = [
    ("R-ICA-C1-C5", "R-ICA-C6-C7"), ("L-ICA-C1-C5", "L-ICA-C6-C7"),
    ("R-ICA-C6-C7", "R-M1"), ("R-M1", "R-M2"), ("R-M2", "R-M3"),
    ("L-ICA-C6-C7", "L-M1"), ("L-M1", "L-M2"), ("L-M2", "L-M3"),
    ("R-ICA-C6-C7", "R-A1A2"), ("R-A1A2", "R-A3"),
    ("L-ICA-C6-C7", "L-A1A2"), ("L-A1A2", "L-A3"),
    ("R-ICA-C6-C7", "R-AChA"), ("L-ICA-C6-C7", "L-AChA"),
    ("R-ICA-C6-C7", "R-OA"), ("L-ICA-C6-C7", "L-OA"),
    ("R-VA", "BA"), ("L-VA", "BA"),
    ("R-VA", "R-PICA"), ("L-VA", "L-PICA"),
    ("BA", "R-AICA"), ("BA", "L-AICA"),
    ("BA", "R-SCA"), ("BA", "L-SCA"),
    ("BA", "R-P1P2"), ("BA", "L-P1P2"),
    ("R-P1P2", "R-P3P4"), ("L-P1P2", "L-P3P4"),
    ("3rd-A2", "3rd-A3"),
]
COMM = [
    ("Acom", "R-A1A2"), ("Acom", "L-A1A2"), ("Acom", "3rd-A2"),
    ("R-Pcom", "R-P1P2"), ("R-Pcom", "R-ICA-C6-C7"),
    ("L-Pcom", "L-P1P2"), ("L-Pcom", "L-ICA-C6-C7"),
]
EDGES = FLOW + COMM
SOURCES = ["R-ICA-C1-C5", "L-ICA-C1-C5", "R-VA", "L-VA"]


def _directed(nodes, cortes=()):
    adj = {}
    for a, b in FLOW:
        if a in nodes and b in nodes and (a, b) not in cortes:
            adj.setdefault(a, set()).add(b)
    for a, b in COMM:
        if a in nodes and b in nodes:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
    return adj

PARENT = {
    "R-ICA-C6-C7": "R-ICA-C1-C5", "L-ICA-C6-C7": "L-ICA-C1-C5",
    "R-M1": "R-ICA-C6-C7", "L-M1": "L-ICA-C6-C7",
    "R-M2": "R-M1", "L-M2": "L-M1", "R-M3": "R-M2", "L-M3": "L-M2",
    "R-A1A2": "R-ICA-C6-C7", "L-A1A2": "L-ICA-C6-C7",
    "R-A3": "R-A1A2", "L-A3": "L-A1A2",
    "BA": "R-VA", "R-P1P2": "BA", "L-P1P2": "BA",
    "R-P3P4": "R-P1P2", "L-P3P4": "L-P1P2",
    "R-Pcom": "R-P1P2", "L-Pcom": "L-P1P2",
    "R-SCA": "BA", "L-SCA": "BA", "R-AICA": "BA", "L-AICA": "BA",
    "R-PICA": "R-VA", "L-PICA": "L-VA",
    "R-AChA": "R-ICA-C6-C7", "L-AChA": "L-ICA-C6-C7",
    "R-OA": "R-ICA-C6-C7", "L-OA": "L-ICA-C6-C7",
    "Acom": "R-A1A2", "3rd-A2": "Acom", "3rd-A3": "3rd-A2",
}

TERMINAL_CHILDREN = {
    "R-ICA-C1-C5": ["R-ICA-C6-C7"], "L-ICA-C1-C5": ["L-ICA-C6-C7"],
    "R-ICA-C6-C7": ["R-M1", "R-A1A2"], "L-ICA-C6-C7": ["L-M1", "L-A1A2"],
    "R-M1": ["R-M2"], "L-M1": ["L-M2"], "R-M2": ["R-M3"], "L-M2": ["L-M3"],
    "R-A1A2": ["R-A3"], "L-A1A2": ["L-A3"],
    "R-VA": ["BA"], "L-VA": ["BA"],
    "BA": ["R-P1P2", "L-P1P2"],
    "R-P1P2": ["R-P3P4"], "L-P1P2": ["L-P3P4"],
    "3rd-A2": ["3rd-A3"],
}

ADJ = {}
for a, b in EDGES:
    ADJ.setdefault(a, set()).add(b)
    ADJ.setdefault(b, set()).add(a)


def present(ves, name, min_vox=20):
    return int((ves == V[name]).sum()) >= min_vox


def _bfs(adj, sources):
    seen, stack = set(sources), list(sources)
    while stack:
        for m in adj.get(stack.pop(), ()):
            if m not in seen:
                seen.add(m)
                stack.append(m)
    return seen


def reachable(ves, split=None, cortes=()):
    nodes = {n for n in V if present(ves, n)}
    cortes = set(cortes)
    if split is None:
        return _bfs(_directed(nodes, cortes), {s for s in SOURCES if s in nodes})

    art, side = split
    P, D = art + "|prox", art + "|dist"
    adj = _directed(nodes - {art}, cortes)
    for a, b in FLOW:
        if a not in nodes or b not in nodes or (a, b) in cortes:
            continue
        if a == art:
            adj.setdefault(P if side.get(b, "dist") == "prox" else D, set()).add(b)
        elif b == art:
            adj.setdefault(a, set()).add(P if side.get(a, "prox") == "prox" else D)
    for a, b in COMM:
        if a not in nodes or b not in nodes:
            continue
        if art in (a, b):
            other = b if a == art else a
            end = P if side.get(other, "dist") == "prox" else D
            adj.setdefault(end, set()).add(other)
            adj.setdefault(other, set()).add(end)

    srcs = {s for s in SOURCES if s in nodes and s != art}
    if art in SOURCES:
        srcs.add(P)
    return _bfs(adj, srcs)


INFLOW = {}
for _a, _b in FLOW:
    INFLOW.setdefault(_b, []).append(_a)


def _seed_of(ves, name):
    m = ves == V[name]
    idx = np.array(np.nonzero(m))
    par = np.zeros(m.shape, bool)
    for p in INFLOW.get(name, []):
        if present(ves, p):
            par |= ves == V[p]
    if par.any():
        dt = ndi.distance_transform_edt(~par)
        return idx[:, int(np.argmin(dt[m]))]
    return idx[:, int(np.argmin(idx[2]))]


def geodesic(mask, seed):
    dist = np.full(mask.shape, -1, np.int32)
    cur = np.zeros(mask.shape, bool)
    cur[tuple(seed)] = True
    dist[cur] = 0
    st = ndi.generate_binary_structure(3, 1)
    d = 0
    while True:
        nxt = ndi.binary_dilation(cur, st) & mask & (dist < 0)
        if not nxt.any():
            break
        d += 1
        dist[nxt] = d
        cur = nxt
    return dist


def occlude(ves, artery, frac=0.5, rng=None, thrombus_mm=4.0, variante=None):
    cortes = cortes_variante(variante)
    rng = rng or np.random.default_rng()
    if not present(ves, artery):
        raise ValueError(f"{artery} no esta presente en este caso")

    ves = ves.copy()
    antes = reachable(ves, cortes=cortes)
    m = ves == V[artery]
    seed = _seed_of(ves, artery)
    gd = geodesic(m, seed)
    valid = gd >= 0
    dmax = int(gd[valid].max())
    if dmax < 4:
        raise ValueError(f"{artery} demasiado corto para ocluir ({dmax} vox)")
    cut = max(2, min(dmax - 1, int(round(frac * dmax))))

    term = set(TERMINAL_CHILDREN.get(artery, ()))
    side = {}
    for nb in ADJ.get(artery, ()):
        if not present(ves, nb):
            continue
        if nb in term:
            side[nb] = "dist"
            continue
        if nb in INFLOW.get(artery, []):
            side[nb] = "prox"
            continue
        nbm = ndi.binary_dilation(ves == V[nb], ndi.generate_binary_structure(3, 3))
        touch = gd[nbm & valid]
        origin = float(np.percentile(touch, 10)) if touch.size else np.inf
        side[nb] = "prox" if origin <= cut else "dist"

    nvox = max(1, int(round(thrombus_mm / C.SPACING)))
    thr_band = valid & (gd > cut) & (gd <= cut + nvox)
    ves[thr_band] = 0

    keep = reachable(ves, split=(artery, side), cortes=cortes)
    dist_ok = (artery + "|dist") in keep
    if not dist_ok:
        ves[valid & (gd > cut)] = 0

    lost = []
    for name, vid in V.items():
        if name == artery or name in keep or not present(ves, name):
            continue
        if name not in antes:
            continue
        ves[ves == vid] = 0
        lost.append(name)

    rescued = sorted(n for n in ADJ.get(artery, ())
                     if present(ves, n) and n in keep and side.get(n) == "dist")
    info = {"artery": artery, "frac": float(frac), "cut": cut, "len_vox": dmax,
            "apagados": sorted(lost), "distal_retrogrado": bool(dist_ok),
            "ramas_distales_rescatadas": rescued}
    return ves, thr_band, info


VARIANTS = {
    "CoW completo":            [],
    "Pcom derecha ausente":    [("del", "R-Pcom")],
    "Pcom izquierda ausente":  [("del", "L-Pcom")],
    "Pcom bilateral ausente":  [("del", "R-Pcom"), ("del", "L-Pcom")],
    "Acom ausente":            [("del", "Acom")],
    "PCA fetal derecha":       [("fetal", "R")],
    "PCA fetal izquierda":     [("fetal", "L")],
    "PCA fetal bilateral":     [("fetal", "R"), ("fetal", "L")],
    "A1 hipoplasica derecha":  [("hypo", "R-A1A2")],
    "A1 hipoplasica izquierda": [("hypo", "L-A1A2")],
    "A1 derecha ausente":      [("delprox", "R-A1A2")],
    "A1 izquierda ausente":    [("delprox", "L-A1A2")],
}


def cortes_variante(variante):
    out = set()
    for op, arg in VARIANTS.get(variante, []) if variante else []:
        if op == "delprox" and arg.endswith("A1A2"):
            out.add((arg[0] + "-ICA-C6-C7", arg))
        elif op == "fetal":
            out.add(("BA", f"{arg}-P1P2"))
    return out


def _erode_segment(ves, name, keep_frac=0.5):
    m = ves == V[name]
    e = ndi.binary_erosion(m, ndi.generate_binary_structure(3, 1))
    if e.sum() < 0.15 * m.sum():
        return ves
    ves[m & ~e] = 0
    return ves


def _del_proximal(ves, name, frac=0.45):
    m = ves == V[name]
    gd = geodesic(m, _seed_of(ves, name))
    valid = gd >= 0
    dmax = int(gd[valid].max())
    ves[valid & (gd <= int(frac * dmax))] = 0
    return ves


def apply_variant(ves, variant):
    if variant not in VARIANTS:
        raise ValueError(f"variante desconocida: {variant}")
    ves = ves.copy()
    done = []
    for op, arg in VARIANTS[variant]:
        if op == "del":
            if present(ves, arg):
                ves[ves == V[arg]] = 0
                done.append(f"borrado {arg}")
        elif op == "hypo":
            if present(ves, arg):
                ves = _erode_segment(ves, arg)
                done.append(f"hipoplasia {arg}")
        elif op == "delprox":
            if present(ves, arg):
                ves = _del_proximal(ves, arg)
                done.append(f"A1 ausente ({arg})")
        elif op == "fetal":
            side = arg
            pcom, p1 = f"{side}-Pcom", f"{side}-P1P2"
            if present(ves, p1):
                m = ves == V[p1]
                gd = geodesic(m, _seed_of(ves, p1))
                valid = gd >= 0
                ves[valid & (gd <= int(0.3 * int(gd[valid].max())))] = 0
                done.append(f"P1 {side} ausente (fetal)")
            if present(ves, pcom):
                d = ndi.binary_dilation(ves == V[pcom],
                                        ndi.generate_binary_structure(3, 1))
                ves[d & (ves == 0)] = V[pcom]
                done.append(f"Pcom {side} engrosado")
    return ves, done


def available_variants(ves):
    out = []
    for name, ops in VARIANTS.items():
        ok = True
        for op, arg in ops:
            seg = f"{arg}-Pcom" if op == "fetal" else arg
            if op == "fetal":
                ok &= present(ves, f"{arg}-Pcom") and present(ves, f"{arg}-P1P2")
            elif not present(ves, seg):
                ok = False
        if ok:
            out.append(name)
    return out


def occludable(ves):
    return [a for a in C.OCCLUDABLE if present(ves, a, min_vox=60)]
