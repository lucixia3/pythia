r"""
Generador de casos de ictus realistas — PORTABLE y autocontenido.

(COW + sitio de oclusión) -> CTA-con-oclusión + NCCT-con-infarto del mismo paciente.
Anatomía = banco real anónimo embebido (./anatomy_bank); patología = sintética y
controlable. Pesos del infarto aprendidos (./weights). No depende de datos externos.

Uso:
  python run_case.py --cow 0 --occ M1-R --out_dir caso1
  python run_case.py --cow 2 --occ P1-L --out_dir caso2 --infarct_strength 1.5

COW: 0=completo, 1=A1 hipoplasia, 2=ACP fetal.
OCC: M1-L/M1-R, ICA-L/ICA-R, A1-L/A1-R, P1-L/P1-R, BA.
"""
import argparse
import csv
import os
import random
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from scipy import ndimage
from nibabel.processing import resample_from_to
from nibabel.orientations import io_orientation, axcodes2ornt, ornt_transform

from models_lesion2ncct import Gen3D

BASE = os.path.dirname(os.path.abspath(__file__))
BANK = os.path.join(BASE, "anatomy_bank")
ATLAS_DIR = os.path.join(BASE, "atlas")
WEIGHTS = os.path.join(BASE, "weights", "lesion2ncct_G.pt")
HU_HI = 80.0

# oclusión -> etiquetas TopCoW de la segmentación (qué vaso suprimir)
OCC_VESSEL = {"M1-R": (5,), "M1-L": (7,), "M2-R": (5,), "M2-L": (7,),
              "ICA-R": (4, 5, 11), "ICA-L": (6, 7, 12),
              "A1-R": (11,), "A1-L": (12,), "P1-R": (2,), "P1-L": (3,), "BA": (1,), "V4": (1,)}
# oclusión -> territorio (atlas) + volumen típico (ml) para el infarto
OCC_TERR = {"M1-R": ({4}, 55), "M1-L": ({3}, 55), "M2-R": ({4}, 25), "M2-L": ({3}, 25),
            "ICA-R": ({4, 2}, 90), "ICA-L": ({3, 1}, 90), "A1-R": ({2}, 20), "A1-L": ({1}, 20),
            "P1-R": ({6}, 22), "P1-L": ({5}, 22), "BA": ({7, 8}, 30), "V4": ({7, 8}, 30)}


SHAPE_BANK = os.path.join(BASE, "shape_bank.npz")
_BANK = None


def _load_bank():
    """Banco de formas de infarto realistas (pre-generadas con el LDM 3D)."""
    global _BANK
    if _BANK is None:
        _BANK = [np.load(SHAPE_BANK)[k] for k in np.load(SHAPE_BANK).files] if os.path.exists(SHAPE_BANK) else []
    return _BANK


def _largest_cc(b):
    lab, n = ndimage.label(b)
    if n <= 1:
        return b
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def _place_shape(crop, anchor, allowed, rng, target):
    """Coloca una forma del banco (centroide=anchor), recortada al territorio, y BUSCA
    el factor de escala para que el volumen DENTRO del territorio alcance el objetivo
    -> forma realista del LDM, en el sitio correcto, con el tamano pedido."""
    sc0 = crop.astype(bool)
    if rng.random() < 0.5: sc0 = sc0[::-1]
    if rng.random() < 0.5: sc0 = sc0[:, ::-1]
    if rng.random() < 0.5: sc0 = sc0[:, :, ::-1]

    def carve(f):
        sc = ndimage.zoom(sc0.astype(np.float32), f, order=1) > 0.5
        if sc.sum() == 0:
            return None
        co = np.array(np.where(sc), float)
        nc = (co + (np.array(anchor) - co.mean(1)).round().astype(int)[:, None]).astype(int)
        ok = np.all((nc >= 0) & (nc < np.array(allowed.shape)[:, None]), axis=0)
        nc = nc[:, ok]
        m = np.zeros(allowed.shape, bool)
        m[nc[0], nc[1], nc[2]] = True
        m &= allowed
        return _largest_cc(m) if m.sum() else None

    lo, hi, best = 0.4, 12.0, None
    for _ in range(9):
        f = 0.5 * (lo + hi)
        m = carve(f)
        v = int(m.sum()) if m is not None else 0
        if m is not None:
            best = m
        if v < target:
            lo = f
        else:
            hi = f
        if m is not None and abs(v - target) < 0.12 * target:
            break
    return best


def pick(cow_id, seed):
    rows = [r for r in csv.DictReader(open(os.path.join(BANK, "manifest.csv"), encoding="utf-8"))
            if int(r["cow_id"]) == cow_id]
    if not rows:
        raise SystemExit(f"No hay anatomía COW={cow_id} en el banco.")
    random.Random(seed).shuffle(rows)
    return rows[0]["pid"]


def _brain_mask(cta):
    """Máscara intracraneal aproximada: cavidad encerrada por el cráneo (para que la
    supresión distal viaje por vasos cerebrales y NO por el hueso)."""
    head = ndimage.binary_fill_holes(cta > -200)
    skull = ndimage.binary_dilation(cta > 300, iterations=1)
    cav = head & ~skull
    lab, n = ndimage.label(cav)
    if n == 0:
        return cav
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def _distal_zone(occ, brain, vessel):
    """Zona del territorio DISTAL a la oclusión (CTA canónico RAS: x=Derecha, y=Anterior,
    z=Superior). Como solo se borra contraste NO etiquetado dentro de la zona, el COW
    (etiquetado) siempre se conserva; la zona define qué ramas distales se apagan, en el
    hemisferio ocluido, sin tocar el lado sano."""
    X, Y, Z = brain.shape
    bx, by, bz = [c.mean() for c in np.where(brain)]            # centro anatómico
    cx = np.where(vessel)[0].mean() if vessel.any() else bx
    sign = 1.0 if cx >= bx else -1.0                            # hemisferio ocluido
    x = np.arange(X)[:, None, None]; y = np.arange(Y)[None, :, None]
    same = (x - bx) * sign > 0
    base = occ.split("-")[0]
    if base in ("M1", "M2"):                # ACM: lateral del hemisferio ocluido
        zone = same & ((x - bx) * sign > 0.08 * X)
    elif base == "A1":                      # ACA: paramedial anterior
        zone = same & (np.abs(x - bx) < 0.20 * X) & (y > by - 0.05 * Y)
    elif base == "P1":                      # ACP: posterior del hemisferio ocluido
        zone = same & (y < by)
    elif base == "ICA":                     # carótida: toda la circulación anterior de ese lado
        zone = same & (y > by - 0.20 * Y)
    elif base in ("BA", "V4"):              # basilar: posterior, bilateral
        zone = np.broadcast_to(y < by, brain.shape)
    else:
        zone = same
    return zone & brain


def occlude_cta(pid, occ, dilate=3, vessel_hu=380.0, thicken=1, seed=0,
                distal=True, distal_thr=140.0):
    cta_img = nib.as_closest_canonical(nib.load(os.path.join(BANK, f"{pid}_cta.nii.gz")))
    cta = np.asanyarray(cta_img.dataobj).astype(np.float32)
    seg = np.asanyarray(nib.load(os.path.join(BANK, f"{pid}_seg.nii.gz")).dataobj).astype(np.int16)
    rng = np.random.default_rng(seed)

    vessel = np.isin(seg, list(OCC_VESSEL[occ]))
    grow = ndimage.binary_dilation(vessel, iterations=dilate)
    region = grow | ndimage.binary_dilation((cta > 200) & grow, iterations=1)

    # --- SUPRESIÓN DISTAL: el territorio distal (M2/M3, A2, ... NO etiquetados) no se
    # opacifica tras una oclusión. La columna de contraste está fragmentada, así que en vez
    # de un flood por conectividad (que se corta) borramos el contraste no etiquetado dentro
    # de la ZONA del territorio (hemisferio ocluido + dirección), preservando el COW.
    if distal:
        brain = _brain_mask(cta)
        zone = _distal_zone(occ, brain, vessel)
        unlab = brain & (cta > distal_thr) & (cta < 500.0) & (seg == 0)
        dist = unlab & zone
        dist = ndimage.binary_dilation(dist, iterations=1) & brain & (seg == 0)
        region |= dist

    out = cta.copy()

    # --- OCLUSIÓN REALISTA: el vaso "desaparece" -> rellenar el segmento SOLO con
    # parénquima vecino (sin copiar hueso ni otros vasos) y fundir el borde (cutoff limpio).
    if region.sum():
        soft = (cta > -20) & (cta < 90) & ~region          # tejido cerebral plausible
        if soft.sum() == 0:
            soft = ~region
        ind = ndimage.distance_transform_edt(~soft, return_distances=False, return_indices=True)
        fill = cta[tuple(ind)].astype(np.float32)
        fill += ndimage.gaussian_filter(rng.standard_normal(cta.shape).astype(np.float32), 0.8) * 3.0
        out[region] = fill[region]
        band = ndimage.binary_dilation(region, iterations=2) & ~region   # borde del parche
        sm = ndimage.gaussian_filter(out, 1.0)
        out[band] = sm[band]

    # --- COW MÁS VISIBLE: engrosar las arterias NO ocluidas y realzarlas a HU arterial
    # realista (~vessel_hu) con un borde SUAVE (alpha gaussiano), no de golpe.
    keep = (seg > 0) & ~region
    if keep.sum():
        keep_thick = ndimage.binary_dilation(keep, iterations=thicken) if thicken else keep
        alpha = np.clip(ndimage.gaussian_filter(keep_thick.astype(np.float32), 0.7), 0, 1)
        jitter = ndimage.gaussian_filter(rng.standard_normal(cta.shape).astype(np.float32), 0.8) * 25.0
        bright = np.maximum(out, vessel_hu + jitter).astype(np.float32)   # núcleo arterial brillante
        out = (out * (1.0 - alpha) + bright * alpha).astype(np.float32)
    return cta_img.affine, out, int(region.sum())


def synth_mask(occ, cow_id, seed, shape, aff):
    rng = np.random.default_rng(seed)
    terr_ids, vdef = OCC_TERR[occ]
    vol_ml = float(np.clip(rng.lognormal(np.log(vdef), 0.5), 3, 250))
    atlas = np.asanyarray(nib.load(os.path.join(ATLAS_DIR, "atlas_territories.nii.gz")).dataobj).squeeze().astype(np.int16)
    tis = np.asanyarray(nib.load(os.path.join(ATLAS_DIR, "tissue.nii.gz")).dataobj).squeeze()
    allowed = np.isin(atlas, list(terr_ids)) & np.isin(tis, (1, 2))
    if allowed.sum() == 0:
        allowed = np.isin(atlas, list(terr_ids))
    lf_p = os.path.join(ATLAS_DIR, f"lesionfreq_COW{cow_id}.nii.gz")
    p = (np.asanyarray(nib.load(lf_p).dataobj).squeeze() * allowed) if os.path.exists(lf_p) else allowed.astype(float)
    p = p.astype(np.float64)
    if p.sum() <= 0:
        p = allowed.astype(np.float64)
    p /= p.sum()
    seed_vox = np.unravel_index(rng.choice(p.size, p=p.ravel()), p.shape)
    target = int(np.clip(vol_ml * 1000, 1, allowed.sum()))

    # 1a opcion: forma realista del banco LDM, colocada en el territorio de la oclusion
    bank = _load_bank()
    if bank:
        crop = bank[int(rng.integers(len(bank)))]
        m = _place_shape(crop, seed_vox, allowed, rng, target)
        if m is not None and m.sum() >= 200:
            m = ndimage.binary_closing(m, iterations=1) & allowed
            return _largest_cc(m), vol_ml

    # fallback: radio "ruidoso" desde la semilla (cuneiforme/giriforme) recortado al territorio.
    seedm = np.zeros(shape, bool); seedm[seed_vox] = True
    edt = ndimage.distance_transform_edt(~seedm).astype(np.float32)
    field = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), 3.0)
    field = (field - field.mean()) / (field.std() + 1e-6)
    eff = edt * np.clip(1.0 + 0.6 * field, 0.15, None)        # distancia perturbada
    vals = np.sort(eff[allowed])
    R = vals[min(target, len(vals) - 1)]
    cand = allowed & (eff <= R)
    lab, _ = ndimage.label(cand)
    mask = (lab == lab[seed_vox]) if lab[seed_vox] > 0 else cand   # componente conexa de la semilla
    mask = ndimage.binary_closing(mask, iterations=1) & allowed
    return mask, vol_ml


def infer_ncct(pid, mask, cow_id, dev, strength):
    # NCCT en CRUDO (LAS), igual que en el entrenamiento, para que base y mascara
    # compartan orientacion (evita el volteo izquierda/derecha).
    mi = nib.load(os.path.join(BANK, f"{pid}_ncct.nii.gz"))
    ncct = np.asanyarray(mi.dataobj).astype(np.float32)
    base01 = np.clip(ncct / HU_HI, 0, 1).astype(np.float32)
    G = Gen3D().to(dev).eval(); G.load_state_dict(torch.load(WEIGHTS, map_location=dev)["G"])
    b = torch.from_numpy(base01)[None, None].to(dev); m = torch.from_numpy(mask.astype(np.float32))[None, None].to(dev)
    sh = base01.shape
    pp = (0, (16 - sh[2] % 16) % 16, 0, (16 - sh[1] % 16) % 16, 0, (16 - sh[0] % 16) % 16)
    with torch.no_grad():
        fp = G(F.pad(b, pp), F.pad(m, pp), torch.tensor([cow_id], device=dev))
    out = (fp[0, 0, :sh[0], :sh[1], :sh[2]].cpu().numpy() * HU_HI).astype(np.float32)
    dt = ndimage.distance_transform_edt(mask).astype(np.float32); core = dt / (dt.max() + 1e-6)
    soft = np.clip(ndimage.gaussian_filter(mask.astype(np.float32), 1.5), 0, 1)
    out = np.clip(out - soft * (10 + 12 * core) * strength, 0, None).astype(np.float32)
    return mi.affine, out


def save_mip_preview(cta_img, path, occ):
    """Guarda un PNG con MIP (max-intensity projection) del CTA en axial y coronal —
    la forma estándar de ver el polígono de Willis. Slab centrado en el COW."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    # canónico RAS para que arriba sea superior y el lado sea consistente
    img = nib.as_closest_canonical(cta_img)
    vol = np.asanyarray(img.dataobj).astype(np.float32)
    X, Y, Z = vol.shape
    win = lambda a: np.clip((a - 100.0) / (450.0 - 100.0), 0, 1)   # ventana arterial CTA
    # slab axial alrededor del COW (~55% de la altura), MIP superior
    z0, z1 = int(Z * 0.45), int(Z * 0.70)
    ax = win(vol[:, :, z0:z1].max(2))
    # slab coronal alrededor del COW, MIP frontal
    y0, y1 = int(Y * 0.45), int(Y * 0.70)
    cor = win(vol[:, y0:y1, :].max(1))
    fig, axs = plt.subplots(1, 2, figsize=(9, 5))
    axs[0].imshow(np.rot90(ax), cmap="gray"); axs[0].set_title(f"MIP axial (COW) — {occ}")
    axs[1].imshow(np.rot90(cor), cmap="gray"); axs[1].set_title("MIP coronal (COW)")
    for a in axs:
        a.axis("off"); a.text(0.02, 0.5, "R", color="yellow", transform=a.transAxes, fontsize=12, va="center")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return path


def reorient_like(img, ref_affine):
    """Reorienta `img` (Nifti1Image) a la MISMA convención (axcodes) que `ref_affine`,
    conservando el affine correcto. Así CTA y NCCT comparten orientación y NINGÚN visor
    los muestra espejados entre sí (aunque ignore el affine). No mueve la anatomía: solo
    reordena/voltea ejes para que la izquierda/derecha radiológica coincida en ambos."""
    cur = io_orientation(img.affine)
    tgt = axcodes2ornt(nib.aff2axcodes(ref_affine))
    return img.as_reoriented(ornt_transform(cur, tgt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cow", type=int, required=True, choices=(0, 1, 2))
    ap.add_argument("--occ", required=True, choices=list(OCC_VESSEL))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--infarct_strength", type=float, default=1.5)
    ap.add_argument("--occ_dilate", type=int, default=3, help="cuánto se suprime el vaso ocluido")
    ap.add_argument("--vessel_hu", type=float, default=380.0, help="brillo arterial del COW (HU)")
    ap.add_argument("--vessel_thicken", type=int, default=1, help="engrosado de vasos (vox)")
    ap.add_argument("--no_distal", action="store_true", help="no suprimir el árbol distal de la oclusión")
    ap.add_argument("--distal_thr", type=float, default=150.0, help="HU min del contraste distal a suprimir")
    ap.add_argument("--no_preview", action="store_true", help="no generar el PNG de MIP")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    pid = pick(args.cow, args.seed)
    print(f"anatomia: {pid} (COW {args.cow}) | oclusion {args.occ} | dev {dev}", flush=True)

    aff_c, cta, nrem = occlude_cta(pid, args.occ, dilate=args.occ_dilate,
                                   vessel_hu=args.vessel_hu, thicken=args.vessel_thicken,
                                   seed=args.seed, distal=not args.no_distal,
                                   distal_thr=args.distal_thr)

    ncct_ref = nib.as_closest_canonical(nib.load(os.path.join(BANK, f"{pid}_ncct.nii.gz")))
    mask, vol = synth_mask(args.occ, args.cow, args.seed, ncct_ref.shape, ncct_ref.affine)
    aff_n, ncct = infer_ncct(pid, mask, args.cow, dev, args.infarct_strength)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), aff_n), os.path.join(args.out_dir, "mask.nii.gz"))
    nib.save(nib.Nifti1Image(ncct, aff_n), os.path.join(args.out_dir, "ncct_infarto.nii.gz"))

    # Guarda el CTA en la MISMA orientación que el NCCT (misma izquierda/derecha radiológica),
    # para que la oclusión y el infarto NO se vean en lados opuestos en visores que ignoran el affine.
    cta_img = reorient_like(nib.Nifti1Image(cta, aff_c), aff_n)
    nib.save(cta_img, os.path.join(args.out_dir, "cta_oclusion.nii.gz"))

    png = None
    if not args.no_preview:
        png = save_mip_preview(cta_img, os.path.join(args.out_dir, "cta_mip.png"), args.occ)

    print(f"Caso en {args.out_dir}:  vaso_suprimido={nrem}vox  infarto~{vol:.0f}ml")
    print("  cta_oclusion.nii.gz  ncct_infarto.nii.gz  mask.nii.gz" + ("  cta_mip.png" if png else ""))


if __name__ == "__main__":
    main()
