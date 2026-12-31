from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import fid_cerebro as FC
import valida_fidelidad as VF

RAIZ = Path(__file__).resolve().parents[1]
PESOS = Path(str(_R.MODELOS / "radimagenet/RadImageNet-ResNet50_notop.pth"))
SETS = ["nuestro=casos_aprendida/sint_*",
        "baseline_intensidad=validacion_v28/revision/baseline_intensidad/sint_*",
        "maisi_1mm=validacion_v28/lote_aprendida/maisi1/sint_*",
        "gan=validacion_v28/gan/casos/sint_*"]


class _B(nn.Module):
    def __init__(self, cin, p, stride=1, down=None):
        super().__init__()
        bn = lambda c: nn.BatchNorm2d(c, eps=1.001e-5)
        self.conv1, self.bn1 = nn.Conv2d(cin, p, 1, stride, bias=True), bn(p)
        self.conv2, self.bn2 = nn.Conv2d(p, p, 3, 1, 1, bias=True), bn(p)
        self.conv3, self.bn3 = nn.Conv2d(p, 4 * p, 1, bias=True), bn(4 * p)
        self.relu, self.downsample = nn.ReLU(inplace=True), down

    def forward(self, x):
        i = x if self.downsample is None else self.downsample(x)
        x = self.relu(self.bn1(self.conv1(x))); x = self.relu(self.bn2(self.conv2(x)))
        return self.relu(self.bn3(self.conv3(x)) + i)


class RadResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.conv1, self.bn1 = nn.Conv2d(3, 64, 7, 2, 3, bias=True), nn.BatchNorm2d(64, eps=1.001e-5)
        self.relu, self.maxpool = nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1)
        self.layer1, self.layer2 = self._l(64, 3), self._l(128, 4, 2)
        self.layer3, self.layer4 = self._l(256, 6, 2), self._l(512, 3, 2)

    def _l(self, p, n, s=1):
        down = None
        if s != 1 or self.inplanes != 4 * p:
            down = nn.Sequential(nn.Conv2d(self.inplanes, 4 * p, 1, s, bias=True), nn.BatchNorm2d(4 * p, eps=1.001e-5))
        L = [_B(self.inplanes, p, s, down)]; self.inplanes = 4 * p
        return nn.Sequential(*L, *[_B(self.inplanes, p) for _ in range(1, n)])

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


class RadImageNet:
    def __init__(self, device):
        self.dev = device
        self.net = RadResNet50()
        self.net.load_state_dict(torch.load(PESOS, map_location="cpu", weights_only=True))
        self.net.eval().to(device)
        self.mean = torch.tensor([0.406, 0.456, 0.485], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def feats(self, slices, bs=32):
        out = []
        for i in range(0, len(slices), bs):
            x = torch.from_numpy(np.stack(slices[i:i + bs]).astype(np.float32) / 255.0)[:, None].to(self.dev)
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1) - self.mean
            out.append(self.net(x).mean((2, 3)).cpu().numpy())
        return np.concatenate(out).astype(np.float64)


def kid(a, b, rng):
    return float(VF.kid(a, b, size=min(len(a), len(b), 300), rng=rng)[0])


def resume(v):
    v = np.asarray(v, float)
    return {"media": float(v.mean()), "p2.5": float(np.percentile(v, 2.5)), "p97.5": float(np.percentile(v, 97.5))}


def evalua(FR, fr_vol, fg_vol, n, rep, rng, B=200):
    f, k = [], []
    for _ in range(rep):
        g = np.concatenate([fg_vol[i] for i in rng.choice(len(fg_vol), n, replace=False)])
        f.append(VF.fid(FR, g)); k.append(kid(FR, g, rng))
    G = np.concatenate(fg_vol)
    bf, bk = [], []
    for _ in range(B):
        gi = rng.choice(len(fg_vol), len(fg_vol)); ri = rng.choice(len(fr_vol), len(fr_vol))
        g = np.concatenate([fg_vol[i] for i in gi]); r = np.concatenate([fr_vol[i] for i in ri])
        bf.append(VF.fid(r, g)); bk.append(kid(r, g, rng))
    return {"sorteos_n": {"FID": resume(f), "KID": resume(k)},
            "todos": {"n_vol": len(fg_vol), "FID": VF.fid(FR, G), "KID": kid(FR, G, rng),
                      "FID_IC95": [float(np.percentile(bf, 2.5)), float(np.percentile(bf, 97.5))],
                      "KID_IC95": [float(np.percentile(bk, 2.5)), float(np.percentile(bk, 97.5))]}}


def suelo(fr_vol, n, rep, rng):
    f, k = [], []
    for _ in range(rep):
        p = rng.permutation(len(fr_vol))
        X = np.concatenate([fr_vol[i] for i in p[:n]]); Y = np.concatenate([fr_vol[i] for i in p[n:]])
        f.append(VF.fid(Y, X)); k.append(kid(Y, X, rng))
    return {"FID": resume(f), "KID": resume(k)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=SETS)
    ap.add_argument("--mods", nargs="*", default=["ncct", "cta"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--rep", type=int, default=100)
    ap.add_argument("--slices", type=int, default=24)
    ap.add_argument("--out", default="validacion_v28/fid_medico/fid_medico.json")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    redes = {"inception": VF.Inception(a.device), "radimagenet": RadImageNet(a.device)}
    res = {"protocolo": {"n": a.n, "rep": a.rep, "cortes": a.slices, "bootstrap_todos": 200,
                         "mascara": "tis==ENCEFALO erosion 2; fuera = media del encefalo del corte"}}
    for m in a.mods:
        reales = [c for c in FC.real(m, a.slices) if c]
        res[m] = {"n_real": len(reales)}
        for nm_red, red in redes.items():
            rng = np.random.default_rng(0)
            fr_vol = [red.feats(c) for c in reales]; FR = np.concatenate(fr_vol)
            r = {"real_real": suelo(fr_vol, a.n, a.rep, rng)}
            for s in a.sets:
                nm, pat = s.split("=", 1)
                ds = sorted({p.parent for p in RAIZ.glob(pat + f"/{m}.nii.gz")})
                if len(ds) < a.n:
                    print(f"{m} {nm}: {len(ds)} casos, se salta", flush=True); continue
                fg_vol = [red.feats(FC.gen(d, m, a.slices)) for d in ds]
                r[nm] = evalua(FR, fr_vol, fg_vol, a.n, a.rep, rng)
                print(m, nm_red, nm, json.dumps(r[nm]["sorteos_n"]), flush=True)
            res[m][nm_red] = r
            print(m, nm_red, "real_real", json.dumps(r["real_real"]), flush=True)
    out = RAIZ / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
