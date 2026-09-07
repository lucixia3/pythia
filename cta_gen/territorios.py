"""Maps switched-off arterial segments to parenchymal territories."""
import os
from pathlib import Path
import sys

import numpy as np
import nibabel as nib
from scipy import ndimage

L2N = os.environ.get("PYTHIA_ATLAS") or str(
    Path(__file__).resolve().parent.parent / "lesion2ncct_bundle")

_R2 = None


# optional: the lesion2ncct bank/GAN helpers, only for the non-default paths
def _r2():
    global _R2
    if _R2 is None:
        if L2N not in sys.path:
            sys.path.insert(0, L2N)
        import run_case
        _R2 = run_case
    return _R2


ATLAS_DIR = os.path.join(L2N, "atlas")

TERR = {"L": {"aca": 1, "mca": 3, "pca": 5, "post": 7, "deep": 9},
        "R": {"aca": 2, "mca": 4, "pca": 6, "post": 8, "deep": 10}}
DEEP = (TERR["L"]["deep"], TERR["R"]["deep"])

NOMBRE = {1: "ACA izq", 2: "ACA der", 3: "MCA izq", 4: "MCA der",
          5: "PCA izq", 6: "PCA der", 7: "fosa post izq", 8: "fosa post der",
          9: "profundo izq", 10: "profundo der"}


def _tabla():
    v = {}
    for s in ("L", "R"):
        t = TERR[s]
        v[f"{s}-M1"] = [(t["mca"], 55), (t["deep"], 13)]
        v[f"{s}-M2"] = [(t["mca"], 25)]
        v[f"{s}-M3"] = [(t["mca"], 10)]
        v[f"{s}-A1A2"] = [(t["aca"], 20)]
        v[f"{s}-A3"] = [(t["aca"], 10)]
        v[f"{s}-P1P2"] = [(t["pca"], 22)]
        v[f"{s}-P3P4"] = [(t["pca"], 10)]
        v[f"{s}-AChA"] = [(t["deep"], 8)]
        v[f"{s}-SCA"] = [(t["post"], 12)]
        v[f"{s}-AICA"] = [(t["post"], 10)]
        v[f"{s}-PICA"] = [(t["post"], 15)]
        v[f"{s}-VA"] = [(t["post"], 15)]
    v["BA"] = [(TERR["L"]["post"], 15), (TERR["R"]["post"], 15)]
    v["3rd-A2"] = [(TERR["L"]["aca"], 10), (TERR["R"]["aca"], 10)]
    v["3rd-A3"] = [(TERR["L"]["aca"], 8), (TERR["R"]["aca"], 8)]
    for n in ("R-ICA-C1-C5", "L-ICA-C1-C5", "R-ICA-C6-C7", "L-ICA-C6-C7",
              "R-Pcom", "L-Pcom", "Acom", "R-OA", "L-OA"):
        v[n] = []
    return v


VESSEL_TERR = _tabla()

PERF_FRAC = 0.7


def territorios(apagados, artery=None, frac=None, distal_muerto=True):
    segs = list(apagados)
    if artery and distal_muerto:
        segs.append(artery)

    vol = {}
    for s in segs:
        for tid, ml in VESSEL_TERR.get(s, []):
            if (s == artery and s.endswith("-M1") and tid in DEEP
                    and frac is not None and frac > PERF_FRAC):
                continue
            vol[tid] = max(vol.get(tid, 0), ml)
    return vol


def _atlas():
    at = np.asanyarray(nib.load(os.path.join(ATLAS_DIR, "atlas_territories.nii.gz"))
                       .dataobj).squeeze().astype(np.int16)
    tis = np.asanyarray(nib.load(os.path.join(ATLAS_DIR, "tissue.nii.gz"))
                        .dataobj).squeeze()
    return at, tis


CONTROL_DIR = os.environ.get("CONTROL_NCCT_DIR", os.path.join(L2N, "control_ncct"))


def control_pool():
    if not os.path.isdir(CONTROL_DIR):
        return []
    import glob
    return sorted(glob.glob(os.path.join(CONTROL_DIR, "*_ncct.nii.gz")))


def bank_ncct_pool():
    import csv
    import glob
    fam = {}
    man = os.path.join(_r2().BANK, "manifest.csv")
    if os.path.isfile(man):
        with open(man, encoding="utf-8") as f:
            fam = {r["pid"]: int(r["cow_id"]) for r in csv.DictReader(f)}
    out = []
    for p in sorted(glob.glob(os.path.join(_r2().BANK, "*_ncct.nii.gz"))):
        pid = os.path.basename(p).replace("_ncct.nii.gz", "")
        out.append((pid, fam.get(pid, 0), p))
    return out


def pick_ncct_base(seed, source="banco", variante=""):
    rng = np.random.default_rng([int(seed), 99, sum(map(ord, str(variante)))])
    if source == "control":
        pool = control_pool()
        if pool:
            p = pool[int(rng.integers(len(pool)))]
            im = nib.load(p)
            hu = np.asanyarray(im.dataobj).astype(np.float32)
            if rng.random() < 0.5:
                hu = hu[::-1].copy()
            return hu, im.affine, os.path.basename(p), 0, False

    pool = bank_ncct_pool()
    if not pool:
        return None
    pid, cow, p = pool[int(rng.integers(len(pool)))]
    im = nib.load(p)
    hu = np.asanyarray(im.dataobj).astype(np.float32)
    esp = bool(rng.random() < 0.5)
    if esp:
        hu = hu[::-1].copy()
    return hu, im.affine, f"{pid}{' (espejo)' if esp else ''}", cow, True


def pick_control(seed):
    r = pick_ncct_base(seed, source="control")
    if r is None or r[4]:
        return None
    return r[0], r[1], r[2]


FASES = {
    "hiperagudo": (30.0, 0.35),
    "agudo":      (26.0, 0.60),
    "subagudo":   (21.0, 0.80),
    "cronico":    (11.0, 0.95),
}
FASE_DEF = "agudo"


def _insertar_infarto(base, mask, strength=1.0, fase=FASE_DEF):
    if not mask.any():
        return base.astype(np.float32)
    obj, a_core = FASES.get(fase, FASES[FASE_DEF])

    dt = ndimage.distance_transform_edt(mask).astype(np.float32)
    perfil = np.clip(dt / 4.0, 0, 1)
    perfil = ndimage.gaussian_filter(perfil, 1.0)
    alpha = np.clip(perfil * a_core * strength, 0, 0.98)

    out = base.astype(np.float32).copy()
    sel = mask & (base > 5)
    lerp = base[sel] + (obj - base[sel]) * alpha[sel]
    out[sel] = np.minimum(base[sel], lerp)
    return out.astype(np.float32)


def _oscurece(base, mask, strength):
    return _insertar_infarto(base, mask, strength=strength, fase=FASE_DEF)


def infer_ncct(pid, mask, cow_id, dev, strength, espejo=False, base=None, aff=None,
               use_gen=True, fase=FASE_DEF):
    import torch
    import torch.nn.functional as F

    if base is None:
        mi = nib.load(os.path.join(_r2().BANK, f"{pid}_ncct.nii.gz"))
        ncct = np.asanyarray(mi.dataobj).astype(np.float32)
        aff = mi.affine
        if espejo:
            ncct = ncct[::-1].copy()
    else:
        ncct = np.asarray(base, np.float32)

    if not mask.any():
        return aff, ncct

    if not use_gen:
        return aff, _insertar_infarto(ncct, mask, strength, fase)

    base01 = np.clip(ncct / _r2().HU_HI, 0, 1).astype(np.float32)

    G = _r2().Gen3D().to(dev).eval()
    G.load_state_dict(torch.load(_r2().WEIGHTS, map_location=dev)["G"])
    b = torch.from_numpy(base01)[None, None].to(dev)
    m = torch.from_numpy(mask.astype(np.float32))[None, None].to(dev)
    sh = base01.shape
    pp = (0, (16 - sh[2] % 16) % 16, 0, (16 - sh[1] % 16) % 16, 0, (16 - sh[0] % 16) % 16)
    with torch.no_grad():
        fp = G(F.pad(b, pp), F.pad(m, pp), torch.tensor([cow_id], device=dev))
    out = (fp[0, 0, :sh[0], :sh[1], :sh[2]].cpu().numpy() * _r2().HU_HI).astype(np.float32)
    return aff, _insertar_infarto(out, mask, strength, fase)


def _intracraneal_ncct(nc):
    head = ndimage.binary_fill_holes(nc > 5)
    skull = ndimage.binary_dilation(nc >= 78, iterations=1)
    cav = head & ~skull
    lab, n = ndimage.label(cav)
    if n == 0:
        return np.ones(nc.shape, np.float32)
    big = lab == (1 + int(np.argmax(np.bincount(lab.ravel())[1:])))
    big = ndimage.binary_erosion(big, iterations=2)
    return ndimage.gaussian_filter(big.astype(np.float32), 4.0)


def deformar(ncct, mask, rng, alpha=3.0, sigma=14.0):
    im = _intracraneal_ncct(ncct)
    g = []
    for _ in range(3):
        f = ndimage.gaussian_filter(rng.normal(0, 1, ncct.shape), sigma).astype(np.float32)
        f *= alpha / (f.std() + 1e-8)
        g.append(f * im)
    idx = np.indices(ncct.shape, dtype=np.float32)
    co = [idx[i] + g[i] for i in range(3)]
    nc = ndimage.map_coordinates(ncct, co, order=1, mode="nearest").astype(np.float32)
    mk = ndimage.map_coordinates(mask.astype(np.uint8), co, order=0, mode="nearest") > 0
    return nc, mk


def _un_blob(terr_ids, vol, cow_id, rng, shape, at, tis):
    allowed = np.isin(at, list(terr_ids)) & np.isin(tis, (1, 2))
    if allowed.sum() == 0:
        allowed = np.isin(at, list(terr_ids))
    if allowed.sum() == 0:
        return np.zeros(shape, bool)

    lf = os.path.join(ATLAS_DIR, f"lesionfreq_COW{cow_id}.nii.gz")
    p = (np.asanyarray(nib.load(lf).dataobj).squeeze() * allowed
         if os.path.exists(lf) else allowed.astype(float)).astype(np.float64)
    if p.sum() <= 0:
        p = allowed.astype(np.float64)
    p /= p.sum()
    seed_vox = np.unravel_index(rng.choice(p.size, p=p.ravel()), p.shape)
    target = int(np.clip(vol * 1000, 1, allowed.sum()))

    try:
        bank = _r2()._load_bank()
    except Exception:
        bank = None
    if bank:
        crop = bank[int(rng.integers(len(bank)))]
        m = _r2()._place_shape(crop, seed_vox, allowed, rng, target)
        if m is not None and m.sum() >= 200:
            return _r2()._largest_cc(ndimage.binary_closing(m, iterations=1) & allowed)

    seedm = np.zeros(shape, bool)
    seedm[seed_vox] = True
    edt = ndimage.distance_transform_edt(~seedm).astype(np.float32)
    field = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), 3.0)
    field = (field - field.mean()) / (field.std() + 1e-6)
    eff = edt * np.clip(1.0 + 0.6 * field, 0.15, None)
    vals = np.sort(eff[allowed])
    R = vals[min(target, len(vals) - 1)]
    cand = allowed & (eff <= R)
    lab, _ = ndimage.label(cand)
    mask = (lab == lab[seed_vox]) if lab[seed_vox] > 0 else cand
    return ndimage.binary_closing(mask, iterations=1) & allowed


def synth_mask(vol_terr, cow_id, seed, shape):
    if not vol_terr or sum(vol_terr.values()) <= 0:
        return np.zeros(shape, bool), 0.0

    rng = np.random.default_rng(seed)
    at, tis = _atlas()

    jit = float(np.clip(rng.lognormal(0.0, 0.3), 0.4, 2.5))

    mask = np.zeros(shape, bool)
    for par in (1, 0):
        lado = {t: v for t, v in vol_terr.items() if t % 2 == par}
        if not lado:
            continue
        vol = min(sum(lado.values()) * jit, 250.0)
        mask |= _un_blob(list(lado), vol, cow_id, rng, shape, at, tis)

    return mask, float(mask.sum()) / 1000.0
