import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parent
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CLASES = ("fondo", "LCR", "gris", "blanca")
N_CLASES = 4


def bloque(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1, bias=False), nn.InstanceNorm3d(co),
        nn.LeakyReLU(0.01, True),
        nn.Conv3d(co, co, 3, padding=1, bias=False), nn.InstanceNorm3d(co),
        nn.LeakyReLU(0.01, True))


class UNet3D(nn.Module):

    def __init__(self, base=24, niveles=4):
        super().__init__()
        c = [base * 2 ** i for i in range(niveles + 1)]
        self.baja = nn.ModuleList([bloque(1 if i == 0 else c[i - 1], c[i])
                                   for i in range(niveles)])
        self.fondo = bloque(c[niveles - 1], c[niveles])
        self.sube = nn.ModuleList([nn.ConvTranspose3d(c[i + 1], c[i], 2, stride=2)
                                   for i in reversed(range(niveles))])
        self.junta = nn.ModuleList([bloque(c[i] * 2, c[i])
                                    for i in reversed(range(niveles))])
        self.salida = nn.Conv3d(c[0], N_CLASES, 1)

    def forward(self, x):
        saltos = []
        for b in self.baja:
            x = b(x)
            saltos.append(x)
            x = F.max_pool3d(x, 2)
        x = self.fondo(x)
        for up, jn, s in zip(self.sube, self.junta, reversed(saltos)):
            x = up(x)
            x = jn(torch.cat([x, s], 1))
        return self.salida(x)


def dice_ce(logits, y, pesos=None):
    ce = F.cross_entropy(logits, y, weight=pesos)
    p = logits.softmax(1)
    yh = F.one_hot(y, N_CLASES).permute(0, 4, 1, 2, 3).float()
    ejes = (0, 2, 3, 4)
    inter = (p * yh).sum(ejes)
    dice = 1 - ((2 * inter + 1.0) / (p.sum(ejes) + yh.sum(ejes) + 1.0))
    return ce + dice.mean(), ce.item()


@torch.no_grad()
def dados(logits, y):
    pred = logits.argmax(1)
    out = []
    for k in range(N_CLASES):
        a, b = pred == k, y == k
        d = (2 * (a & b).sum().item()) / max((a.sum() + b.sum()).item(), 1)
        out.append(d)
    return out


def aumenta(x, y, rng):
    if rng.random() < 0.5:
        x, y = torch.flip(x, [2]), torch.flip(y, [1])
    if rng.random() < 0.9:
        ganancia = 1.0 + float(rng.normal(0, 0.18))
        desplaz = float(rng.normal(0, 0.12))
        x = (x * ganancia + desplaz).clamp(-1.2, 1.2)
    if rng.random() < 0.3:
        x = x + torch.randn_like(x) * float(rng.uniform(0.01, 0.05))
    return x, y


def carga(res):
    d = np.load(RAIZ / "datos" / f"seg_{res}.npz")
    meta = json.loads((RAIZ / "datos" / f"seg_{res}_meta.json").read_text(encoding="utf-8"))
    x = torch.from_numpy(d["x"].astype(np.float32)).unsqueeze(1)
    y = torch.from_numpy(d["y"].astype(np.int64))
    val = [m["i"] for m in meta["muestras"] if m["split"] == "val"]
    tr = [m["i"] for m in meta["muestras"] if m["split"] != "val"]
    if not val:
        val, tr = list(range(0, len(x), 6)), [i for i in range(len(x)) if i % 6]
    print(f"{len(tr)} entrenamiento / {len(val)} validacion")
    return x, y, tr, val


@torch.no_grad()
def pinta_muestras(net, x, y, idx, destino, etiqueta=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import scipy.ndimage as ndi

    cmap = ListedColormap(["#000000", "#3b7dd8", "#8c8c8c", "#e8e8e8"])
    net.eval()
    n = min(4, len(idx))
    fig, ax = plt.subplots(3, n, figsize=(3.4 * n, 10))
    ax = np.atleast_2d(ax)
    comps = []
    for j, i in enumerate(idx[:n]):
        xb = x[i:i + 1].to(DEV)
        pred = net(xb).argmax(1)[0].cpu().numpy()
        k = pred.shape[2] // 2
        ax[0, j].imshow(np.rot90(x[i, 0, :, :, k].numpy()), cmap="gray", vmin=-1, vmax=1)
        ax[1, j].imshow(np.rot90(y[i, :, :, k].numpy()), cmap=cmap, vmin=0, vmax=3,
                        interpolation="nearest")
        ax[2, j].imshow(np.rot90(pred[:, :, k]), cmap=cmap, vmin=0, vmax=3,
                        interpolation="nearest")
        c = int(ndi.label(pred == 3)[1])
        comps.append(c)
        ax[0, j].set_title(f"caso {i}", fontsize=9)
        ax[2, j].set_title(f"predicho · blanca {c} comp", fontsize=9)
        for r in range(3):
            ax[r, j].axis("off")
    for r, t in enumerate(("imagen", "CTseg (verdad)", "segmentador")):
        ax[r, 0].set_ylabel(t)
    fig.suptitle(f"segmentador {etiqueta}   ·   LCR=azul  gris  blanca", fontsize=11)
    fig.tight_layout()
    fig.savefig(destino, dpi=100, facecolor="white")
    plt.close(fig)
    net.train()
    return comps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--epocas", type=int, default=300)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--mon", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--muestras", action="store_true")
    a = ap.parse_args()

    x, y, tr, val = carga(a.res)
    net = UNet3D(a.base).to(DEV)
    npar = sum(p.numel() for p in net.parameters())
    print(f"UNet3D base {a.base}: {npar/1e6:.1f} M parametros, {DEV}")

    ck = AQUI / "ckpt" / "seg_last.pt"
    ep0 = 0
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    if (a.resume or a.muestras) and ck.exists():
        est = torch.load(ck, map_location=DEV, weights_only=False)
        net.load_state_dict(est["model"])
        ep0 = est["epoch"] + 1
        if "opt" in est and a.resume:
            opt.load_state_dict(est["opt"])
        print(f"reanudado en la epoca {ep0}")

    if a.muestras:
        c = pinta_muestras(net, x, y, val, AQUI / "samples" / "val.png", f"epoca {ep0}")
        print(f"muestras -> samples/val.png   componentes de blanca: {c}")
        return

    frac = np.bincount(y[tr].numpy().ravel(), minlength=N_CLASES) / y[tr].numel()
    pesos = torch.tensor((1.0 / np.maximum(frac, 1e-6)) ** 0.5, dtype=torch.float32)
    pesos = (pesos / pesos.mean()).to(DEV)
    print("pesos de clase:", {c: round(float(p), 2) for c, p in zip(CLASES, pesos)})

    rng = np.random.default_rng(0)
    mejor = 0.0
    (AQUI / "ckpt").mkdir(exist_ok=True)
    (AQUI / "samples").mkdir(exist_ok=True)
    hist = []
    for ep in range(ep0, a.epocas):
        net.train()
        t0 = time.time()
        orden = rng.permutation(tr)
        perd = []
        for k in range(0, len(orden), a.bs):
            lote = orden[k:k + a.bs]
            xb = torch.stack([x[i, 0] for i in lote]).unsqueeze(1)
            yb = torch.stack([y[i] for i in lote])
            xb, yb = aumenta(xb, yb, rng)
            xb, yb = xb.to(DEV), yb.to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                out = net(xb)
            loss, _ = dice_ce(out.float(), yb, pesos)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            perd.append(loss.item())

        linea = f"ep {ep+1:4d}  perdida {np.mean(perd):.4f}  ({time.time()-t0:.0f}s)"
        if (ep + 1) % 5 == 0 or ep + 1 == a.epocas:
            net.eval()
            ds = []
            with torch.no_grad():
                for i in val:
                    o = net(x[i:i + 1].to(DEV))
                    ds.append(dados(o, y[i:i + 1].to(DEV)))
            d = np.mean(ds, 0)
            med = float(np.mean(d[1:]))
            linea += "   dice " + " ".join(f"{c} {v:.3f}" for c, v in zip(CLASES, d))
            hist.append({"ep": ep + 1, "dice": d.tolist()})
            if med > mejor:
                mejor = med
                torch.save({"model": net.state_dict(), "epoch": ep, "dice": d.tolist()},
                           AQUI / "ckpt" / "seg_best.pt")
                linea += "  *mejor*"
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(),
                        "epoch": ep}, ck)
            (AQUI / "ckpt" / "historial.json").write_text(json.dumps(hist, indent=1),
                                                          encoding="utf-8")
        print(linea, flush=True)
        if (ep + 1) % a.mon == 0:
            c = pinta_muestras(net, x, y, val,
                               AQUI / "samples" / f"ep{ep+1:04d}.png", f"epoca {ep+1}")
            print(f"      muestras -> samples/ep{ep+1:04d}.png  "
                  f"componentes de blanca {c} (CTseg da ~108 a esta rejilla)", flush=True)


if __name__ == "__main__":
    main()
