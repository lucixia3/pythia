from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))
import rutas as _R

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from monai.networks.nets import PatchDiscriminator

NG = Path(str(_R.REPO / "ncct_gen"))
sys.path.insert(0, str(NG))
import common_ncct as N
import model_ncct as M
import train_ncct as TN

AQUI = Path(__file__).resolve().parent
CK = AQUI / "ckpt"
DEV = "cuda"


def batch(datos, P, bs, rng, p_lesion=0.6, aug=True):
    xs, ss, ts, ps, ls = [], [], [], [], []
    for _ in range(bs):
        d = datos[rng.integers(len(datos))]
        r = TN.sample_patch(*d[1:], P, rng, p_lesion=p_lesion)
        r = TN.augment(*r, rng) if aug else tuple(np.ascontiguousarray(v) for v in r)
        xs.append(r[0][None].astype(np.float32)); ss.append(r[1]); ts.append(r[2]); ps.append(r[3]); ls.append(r[4])
    x0 = N.normalize(torch.from_numpy(np.stack(xs)).to(DEV))
    seg = M.labelmap(np.stack(ss), np.stack(ts), np.stack(ps), np.stack(ls), DEV)
    les = torch.from_numpy(np.stack(ls).astype(np.int64)).to(DEV)[:, None] > 0
    return x0, seg, les


def gen(net, seg, generator=None):
    z = torch.randn((seg.shape[0], 1, *seg.shape[2:]), device=DEV, generator=generator)
    t = torch.zeros((seg.shape[0],), device=DEV, dtype=torch.long)
    return net(x=z, timesteps=t, seg=seg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters_total", type=int, default=20000)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr_g", type=float, default=1e-4)
    ap.add_argument("--lr_d", type=float, default=2e-4)
    ap.add_argument("--l1", type=float, default=10.0)
    ap.add_argument("--fm", type=float, default=10.0)
    ap.add_argument("--lesion_w", type=float, default=4.0)
    ap.add_argument("--val_cada", type=int, default=1000)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    CK.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    tr, va = TN.load_all()
    print(f"train {len(tr)} | val {len(va)}", flush=True)
    G = M.build().to(DEV)
    D = PatchDiscriminator(spatial_dims=3, channels=32, in_channels=1 + 53, out_channels=1, num_layers_d=3,
                           norm="INSTANCE").to(DEV)
    oG = torch.optim.Adam(G.parameters(), lr=a.lr_g, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), lr=a.lr_d, betas=(0.5, 0.999))
    it0, best, hist = 0, 1e9, []
    if a.resume and (CK / "gan_last.pt").exists():
        st = torch.load(CK / "gan_last.pt", map_location=DEV, weights_only=False)
        G.load_state_dict(st["G"]); D.load_state_dict(st["D"]); oG.load_state_dict(st["oG"]); oD.load_state_dict(st["oD"])
        it0, best, hist = st["it"], st["best"], st["hist"]
        rng = np.random.default_rng(it0)
        print(f"reanudado en la iteracion {it0}", flush=True)
    else:
        st = torch.load(N.CTA_GEN / "ckpt" / "gen_best.pt", map_location=DEV, weights_only=False)
        info = M.warm_start(G, st["model"])
        print(f"warm-start desde el pintor de CTA (igual que el pintor de NCCT): {info['iguales']} iguales, "
              f"{info['ampliados']} ampliados", flush=True)
    sch = lambda o: torch.optim.lr_scheduler.LambdaLR(o, lambda i: 1.0 if i < a.iters_total // 2 else
                                                      max(0.0, 2 * (1 - i / a.iters_total)))
    sG, sD = sch(oG), sch(oD)
    for _ in range(it0):
        sG.step(); sD.step()

    t0 = time.time(); acc = np.zeros(4)
    for it in range(it0, a.iters_total):
        G.train(); D.train()
        x0, seg, les = batch(tr, a.patch, a.bs, rng)
        w = 1.0 + a.lesion_w * les.float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fake = gen(G, seg).float()
            d_real = D(torch.cat([x0, seg], 1))
            d_fake = D(torch.cat([fake.detach(), seg], 1))
            lD = 0.5 * (((d_real[-1].float() - 1) ** 2).mean() + (d_fake[-1].float() ** 2).mean())
        oD.zero_grad(set_to_none=True); lD.backward(); oD.step()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d_fake = D(torch.cat([fake, seg], 1))
            d_real = [f.detach() for f in D(torch.cat([x0, seg], 1))]
            lA = ((d_fake[-1].float() - 1) ** 2).mean()
            lF = sum(F.l1_loss(f.float(), r.float()) for f, r in zip(d_fake[:-1], d_real[:-1])) / (len(d_fake) - 1)
            lL = (w * (fake - x0).abs()).sum() / w.sum()
            lG = lA + a.fm * lF + a.l1 * lL
        oG.zero_grad(set_to_none=True); lG.backward(); oG.step()
        sG.step(); sD.step()
        acc += [lD.item(), lA.item(), lF.item(), lL.item()]
        if it == it0:
            pico = torch.cuda.max_memory_allocated(); _, vram = torch.cuda.mem_get_info()
            print(f"   VRAM pico {pico / 2**30:.1f} GB de {vram / 2**30:.1f} GB", flush=True)
        if (it + 1) % 100 == 0:
            dt = (time.time() - t0) / (it + 1 - it0)
            print(f"it {it + 1}  D {acc[0] / 100:.3f}  adv {acc[1] / 100:.3f}  fm {acc[2] / 100:.3f}  "
                  f"L1 {acc[3] / 100:.4f}  {dt:.2f} s/it  quedan {dt * (a.iters_total - it - 1) / 3600:.1f} h", flush=True)
            acc[:] = 0
        if (it + 1) % a.val_cada == 0 or it + 1 == a.iters_total:
            G.eval(); r = np.random.default_rng(123); g = torch.Generator(device=DEV).manual_seed(0); vl = []
            with torch.no_grad():
                for _ in range(len(va)):
                    x0v, segv, lesv = batch(va, a.patch, 1, r, aug=False)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        fv = gen(G, segv, g).float()
                    vl.append(float((fv - x0v).abs().mean()))
            vl = float(np.mean(vl)); hist.append({"it": it + 1, "val_l1": vl})
            print(f"   val L1 {vl:.4f} (mejor {best:.4f})", flush=True)
            st = {"G": G.state_dict(), "D": D.state_dict(), "oG": oG.state_dict(), "oD": oD.state_dict(),
                  "it": it + 1, "best": min(best, vl), "hist": hist, "args": vars(a)}
            torch.save(st, CK / "gan_last.pt")
            if vl < best:
                best = vl; torch.save({"G": G.state_dict(), "it": it + 1, "val_l1": vl, "args": vars(a)}, CK / "gan_best.pt")
            (AQUI / "historial.json").write_text(json.dumps(hist, indent=1))
    print("FIN", flush=True)


if __name__ == "__main__":
    main()
