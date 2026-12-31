import sys
import json
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi
from monai.networks.nets import UNet
from monai.inferers import sliding_window_inference

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import cow_edit as E

ROOT = Path(__file__).parent
DEV = "cuda"

CHAINS = {
    "R": [["R-ICA-C1-C5", "R-ICA-C6-C7", "R-M1", "R-M2", "R-M3"],
          ["R-ICA-C6-C7", "R-A1A2", "R-A3"],
          ["R-VA", "R-P1P2", "R-P3P4"]],
    "L": [["L-ICA-C1-C5", "L-ICA-C6-C7", "L-M1", "L-M2", "L-M3"],
          ["L-ICA-C6-C7", "L-A1A2", "L-A3"],
          ["L-VA", "L-P1P2", "L-P3P4"]],
}


def load_seg():
    ck = torch.load(ROOT / "ckpt" / "seg_best.pt", map_location=DEV, weights_only=False)
    net = UNet(spatial_dims=3, in_channels=1, out_channels=ck["ncls"],
               channels=(32, 64, 128, 256, 320), strides=(2, 2, 2, 2),
               num_res_units=2).to(DEV)
    net.load_state_dict(ck["model"])
    net.eval()
    print(f"segmentador: Dice val {ck['dice']:.4f} (epoca {ck['epoch']+1})")
    return net, ck["patch"]


@torch.no_grad()
def predict(net, img, patch):
    x = torch.from_numpy(img[None, None].astype(np.float32)).to(DEV)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lo = sliding_window_inference(x, (patch,) * 3, 2, net, overlap=0.5)
    return lo.argmax(1)[0].cpu().numpy().astype(np.uint8)


def fuse(gt, pred):
    out = gt.copy()
    add = (gt == 0) & (pred > 15)
    out[add] = pred[add]
    return out


def detect_occlusion(ves):
    vol = {n: int((ves == v).sum()) for n, v in E.V.items()}
    info = {"ratios": {}}
    best = None

    for side, chains in CHAINS.items():
        other = "L" if side == "R" else "R"
        for chain in chains:
            for i, seg in enumerate(chain):
                if i == 0:
                    continue
                mirror = other + seg[1:]
                a, b = vol.get(seg, 0), vol.get(mirror, 0)
                if b < 100:
                    continue
                r = a / b
                info["ratios"][seg] = round(r, 2)
                if r < 0.40:
                    prox = chain[i - 1]
                    if vol.get(prox, 0) < 100:
                        continue
                    score = 1.0 - r
                    if best is None or score > best[0]:
                        best = (score, prox, seg)
                    break

    if best is None:
        return None, np.zeros(ves.shape, bool), {**info, "detected": False}

    _, prox, lost = best
    m = ves == E.V[prox]
    gd = E.geodesic(m, E._seed_of(ves, prox))
    valid = gd >= 0
    dmax = int(gd[valid].max())
    thr = valid & (gd > dmax - max(2, int(4.0 / C.SPACING)))
    return prox, thr, {**info, "detected": True, "arteria": prox,
                       "territorio_apagado": lost, "len_vox": dmax}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="topcow,isles,topaneu")
    a = ap.parse_args()
    dss = a.ds.split(",")

    net = patch = None
    if {"topcow", "isles"} & set(dss):
        net, patch = load_seg()

    report = {}
    for ds in dss:
        (ROOT / "sem" / ds).mkdir(parents=True, exist_ok=True)
        files = sorted((ROOT / "prep" / ds).glob("*.npz"))
        for k, f in enumerate(files, 1):
            d = np.load(f)
            img = d["img"].astype(np.float32)
            hu = C.to_hu(img)
            ane = d["ane"]
            thr = None
            occ = {}

            if ds == "topaneu":
                ves = d["ves"]
            else:
                ves = fuse(d["ves"], predict(net, img, patch))
                if ds == "isles":
                    art, thr, occ = detect_occlusion(ves)
                    occ["arteria"] = art

            sem = C.semantic_map(hu, ves, ane, thr)
            np.savez_compressed(ROOT / "sem" / ds / f.name, sem=sem, ves=ves,
                                affine=d["affine"], src=ds)
            report[f.stem] = {"ds": ds, "vessel_vox": int((ves > 0).sum()),
                              "n_clases": int(len(np.unique(ves)) - 1), **occ}
            msg = f"[{ds} {k}/{len(files)}] {f.stem}: {int((ves>0).sum())} vox, " \
                  f"{int(len(np.unique(ves))-1)} clases"
            if ds == "isles":
                msg += f" | oclusion: {occ.get('arteria') or 'NO DETECTADA'}"
            print(msg, flush=True)

    (ROOT / "sem" / "report.json").write_text(json.dumps(report, indent=1))
    isl = [v for v in report.values() if v["ds"] == "isles"]
    if isl:
        det = sum(1 for v in isl if v.get("arteria"))
        print(f"\nISLES: oclusion localizada en {det}/{len(isl)} casos")
        from collections import Counter
        print(" ", Counter(v.get("arteria") for v in isl).most_common())


if __name__ == "__main__":
    main()
