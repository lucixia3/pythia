import sys
import glob
import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import common_ncct as N
from common_ncct import T

ROOT = N.ROOT


def contraste_espejo(hu, les, tis):
    if les.sum() < 200:
        return float("nan")
    esp = les[::-1]
    sano = esp.astype(bool) & (~les.astype(bool)) & (tis == T.ENCEFALO)
    if sano.sum() < 200:
        return float("nan")
    return float(np.median(hu[les > 0]) - np.median(hu[sano]))


def panel(n=4, out="qc_datos.png"):
    fs = sorted(glob.glob(str(ROOT / "datos" / "train" / "*.npz")))
    fs = sorted(fs, key=lambda f: -int(np.load(f)["les"].sum()))[:n]
    fig, axs = plt.subplots(2, len(fs), figsize=(3.1 * len(fs), 6.4))
    axs = np.atleast_2d(axs.reshape(2, -1))
    for j, f in enumerate(fs):
        d = np.load(f)
        hu = N.to_hu(d["img"].astype(np.float32))
        les, tis, par = d["les"], d["tis"], d["par"]
        z = int(np.argmax(les.sum(axis=(0, 1)))) if les.any() else hu.shape[2] // 2
        c = contraste_espejo(hu, les, tis)

        axs[0, j].imshow(np.rot90(hu[:, :, z]), cmap="gray", vmin=0, vmax=80)
        axs[0, j].set_title(f"{Path(f).stem}\nlesion {int(les.sum())} vox | "
                            f"vs espejo {c:+.1f} HU", fontsize=8)
        rgb = np.dstack([np.clip(np.rot90(hu[:, :, z]) / 80, 0, 1)] * 3)
        m = np.rot90(les[:, :, z]) > 0
        rgb[m] = 0.55 * rgb[m] + 0.45 * np.array([1.0, 0.25, 0.25])
        borde = np.rot90((par[:, :, z] == T.BLANCA))
        rgb[borde & ~m] = 0.85 * rgb[borde & ~m] + 0.15 * np.array([0.3, 0.5, 1.0])
        axs[1, j].imshow(rgb)
        axs[1, j].set_title("rojo lesion | azul blanca", fontsize=8)
        for a in axs[:, j]:
            a.axis("off")
        print(f"  {Path(f).stem}: lesion {int(les.sum())} vox, vs espejo {c:+.1f} HU, "
              f"encefalo {100*float((tis==T.ENCEFALO).mean()):.1f}%", flush=True)
    fig.suptitle("NCCT de ISLES en el slab de 0.6 mm (ventana de cerebro 0-80 HU)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / out, dpi=110)
    print(f"-> {ROOT / out}")


def resumen():
    cs, vox = [], []
    for f in sorted(glob.glob(str(ROOT / "datos" / "*" / "*.npz"))):
        d = np.load(f)
        les = d["les"]
        if les.sum() < 200:
            continue
        c = contraste_espejo(N.to_hu(d["img"].astype(np.float32)), les, d["tis"])
        if np.isfinite(c):
            cs.append(c); vox.append(int(les.sum()))
    cs, vox = np.array(cs), np.array(vox)
    print(f"{len(cs)} casos con lesion medible")
    print(f"  contraste lesion-espejo: mediana {np.median(cs):+.1f} HU, "
          f"p10 {np.percentile(cs,10):+.1f}, p90 {np.percentile(cs,90):+.1f}")
    print(f"  {int((cs < -3).sum())} casos por debajo de -3 HU (infarto claramente visible)")
    print(f"  volumen de lesion: mediana {np.median(vox):.0f} vox "
          f"({np.median(vox)*0.6**3/1000:.1f} ml), max {vox.max()*0.6**3/1000:.1f} ml")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--resumen", action="store_true")
    a = ap.parse_args()
    resumen() if a.resumen else panel(a.n)
