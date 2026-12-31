import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import common_ncct as N
import model_ncct as M
from common_ncct import C, T

ROOT = N.ROOT
DEV = "cuda"


def load_all():
    consp = json.loads((ROOT / "datos" / "conspicuidad.json").read_text())
    data = {"train": [], "val": []}
    for split in ("train", "val"):
        for f in sorted((ROOT / "datos" / split).glob("*.npz")):
            d = np.load(f)
            clase = consp.get(f.stem, {}).get("clase", N.OCULTO)
            les = (d["les"] > 0).astype(np.uint8) * np.uint8(clase)
            data[split].append((f.stem, d["img"].astype(np.float32), d["sem"],
                                d["tis"], d["par"], les))
    if not data["train"]:
        raise SystemExit("no hay datos: corre antes `python datos.py`")
    return data["train"], data["val"]


def sample_patch(img, sem, tis, par, les, P, rng, p_lesion=0.6):
    if rng.random() < p_lesion and les.any():
        idx = np.array(np.nonzero(les))
        c = idx[:, rng.integers(idx.shape[1])]
    else:
        c = np.array([rng.integers(s) for s in img.shape])
    lo = np.clip(c - P // 2, 0, np.array(img.shape) - P)
    s = tuple(slice(l, l + P) for l in lo)
    return img[s], sem[s], tis[s], par[s], les[s]


def augment(img, sem, tis, par, les, rng):
    if rng.random() < 0.5:
        img, sem, tis, par, les = (a[::-1].copy() for a in (img, sem, tis, par, les))
    if rng.random() < 0.3:
        img = img * rng.normal(1.0, 0.05) + rng.normal(0.0, 0.03)
    return (img.astype(np.float32), sem.astype(np.uint8), tis.astype(np.uint8),
            par.astype(np.uint8), les.astype(np.uint8))


def _contraste_lesion(hu, les, par, tis):
    m = les > 0
    if m.sum() < 100:
        return float("nan")
    sano = (tis == T.ENCEFALO) & ~m
    if sano.sum() < 100:
        return float("nan")
    fg = float((par[m] == T.GRIS).mean())
    ref = fg * np.median(hu[sano & (par == T.GRIS)] if (sano & (par == T.GRIS)).any()
                         else hu[sano]) + \
        (1 - fg) * np.median(hu[sano & (par == T.BLANCA)] if (sano & (par == T.BLANCA)).any()
                             else hu[sano])
    return float(np.median(hu[m]) - ref)


@torch.no_grad()
def monitorizar(net, ep, ref, out_dir, steps=50):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img, sem, tis, par, les = ref
    P = sem.shape[0]
    torch.cuda.empty_cache()
    modo = net.training
    net.eval()
    try:
        sch = M.sampler()
        sch.set_timesteps(steps)
        g = torch.Generator(device=DEV); g.manual_seed(0)
        x = torch.randn((1, 1, P, P, P), device=DEV, generator=g)
        seg = M.labelmap(sem[None], tis[None], par[None], les[None], DEV)
        for t in sch.timesteps:
            tt = torch.full((1,), int(t), device=DEV, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = net(x=x, timesteps=tt, seg=seg).float()
            x, _ = sch.step(e, t, x, generator=g)
        hu = N.to_hu(N.denormalize(x[0, 0].float()).clamp(-1, 1).cpu().numpy())
    finally:
        net.train(modo)
        torch.cuda.empty_cache()

    hu_r = N.to_hu(img)
    cg = _contraste_lesion(hu, les, par, tis)
    cr = _contraste_lesion(hu_r, les, par, tis)
    gb_g = (np.median(hu[par == T.GRIS]) - np.median(hu[par == T.BLANCA])
            if (par == T.GRIS).any() and (par == T.BLANCA).any() else float("nan"))
    z = P // 2
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9))
    for a, (v, t) in zip(axs, ((hu, f"generado  ep {ep}"), (hu_r, "real"))):
        a.imshow(np.rot90(v[:, :, z]), cmap="gray", vmin=0, vmax=80)
        a.set_title(t, fontsize=10)
    rgb = np.dstack([np.clip(np.rot90(hu[:, :, z]) / 80, 0, 1)] * 3)
    m = np.rot90(les[:, :, z]) > 0
    rgb[m] = 0.6 * rgb[m] + 0.4 * np.array([1.0, 0.25, 0.25])
    axs[2].imshow(rgb); axs[2].set_title("lesion pedida", fontsize=10)
    for a in axs:
        a.axis("off")
    fig.suptitle(f"epoca {ep} — lesion-tejido {cg:+.1f} HU (real {cr:+.1f}) | "
                 f"gris-blanca {gb_g:+.1f} HU", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / f"ep{ep:04d}.png", dpi=95)
    plt.close(fig)
    return cg, cr, gb_g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--bs", type=int, default=3,
                    help="OJO: a 96^3 el limite medido en una tarjeta de 48 GB es 3. "
                         "Pasarse NO da OOM en Windows: desborda a RAM y tumba el driver")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lesion_w", type=float, default=4.0,
                    help="peso extra de la perdida dentro del infarto")
    ap.add_argument("--mon", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--from", dest="desde", default="ncct_last.pt")
    ap.add_argument("--cta", default=str(N.CTA_GEN / "ckpt" / "gen_best.pt"),
                    help="checkpoint del pintor de CTA para el warm-start inicial")
    ap.add_argument("--warmup", type=int, default=500)
    a = ap.parse_args()

    (ROOT / "ckpt").mkdir(exist_ok=True)
    mon_dir = ROOT / "mon"; mon_dir.mkdir(exist_ok=True)

    tr, va = load_all()
    rng = np.random.default_rng(0)
    con_les = sum(1 for d in tr if d[5].any())
    print(f"train {len(tr)} | val {len(va)} | {con_les}/{len(tr)} con lesion", flush=True)

    net = M.build().to(DEV)
    sched = M.scheduler()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-6)
    lrs = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler()
    ep0, best, warmup = 0, 1e9, 0

    ck = ROOT / "ckpt" / "ncct_last.pt"
    desde = ROOT / "ckpt" / a.desde
    if a.resume and desde.exists():
        st = torch.load(desde, map_location=DEV, weights_only=False)
        info = M.warm_start(net, st["model"])
        if info["ampliados"] == 0 and "opt" in st:
            opt.load_state_dict(st["opt"])
        else:
            warmup = a.warmup
        if "lrs" in st and st["lrs"].get("T_max") == a.epochs:
            lrs.load_state_dict(st["lrs"])
        else:
            for _ in range(st["epoch"] + 1):
                lrs.step()
        ep0, best = st["epoch"] + 1, st.get("best", 1e9)
        print(f"reanudado desde {a.desde} en la epoca {ep0}", flush=True)
    else:
        st = torch.load(a.cta, map_location=DEV, weights_only=False)
        info = M.warm_start(net, st["model"])
        warmup = a.warmup
        print(f"warm-start desde el pintor de CTA: {info['iguales']} tensores tal cual, "
              f"{info['ampliados']} ampliados con ceros", flush=True)

    ref_case = va[0] if va else tr[0]
    r = np.random.default_rng(123)
    ref = sample_patch(*ref_case[1:], a.patch, r, p_lesion=1.0)
    print(f"monitor: {ref_case[0]} parche {a.patch}^3 -> {mon_dir}", flush=True)
    hist = ROOT / "mon" / "contraste.csv"
    if not hist.exists():
        hist.write_text("epoca,caso,loss,val,lesion_gen,lesion_real,gris_blanca\n")

    nT = sched.num_train_timesteps
    paso = 0
    for ep in range(ep0, a.epochs):
        net.train()
        tl, t0 = 0.0, time.time()
        lr_ep = [g["lr"] for g in opt.param_groups]
        for _ in range(a.iters):
            if warmup:
                fw = min(1.0, (paso + 1) / warmup)
                for gp, b in zip(opt.param_groups, lr_ep):
                    gp["lr"] = b * fw
            paso += 1
            xs, ss, ts, ps, ls = [], [], [], [], []
            for _ in range(a.bs):
                d = tr[rng.integers(len(tr))]
                pi, psem, pt, pp, pl = sample_patch(*d[1:], a.patch, rng)
                pi, psem, pt, pp, pl = augment(pi, psem, pt, pp, pl, rng)
                xs.append(pi[None]); ss.append(psem); ts.append(pt)
                ps.append(pp); ls.append(pl)
            x0 = N.normalize(torch.from_numpy(np.stack(xs)).to(DEV))
            les_t = torch.from_numpy(np.stack(ls).astype(np.int64)).to(DEV)
            seg = M.labelmap(np.stack(ss), np.stack(ts), np.stack(ps), np.stack(ls), DEV)

            noise = torch.randn_like(x0)
            t = torch.randint(0, nT, (x0.shape[0],), device=DEV)
            xt = sched.add_noise(x0, noise, t)
            target = sched.get_velocity(x0, noise, t)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(x=xt, timesteps=t, seg=seg)
                w = torch.ones_like(x0) + a.lesion_w * (les_t > 0)[:, None].float()
                loss = (w * (pred.float() - target) ** 2).sum() / w.sum()

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item()

            if paso == 1:
                pico = torch.cuda.max_memory_allocated()
                _, vram = torch.cuda.mem_get_info()
                print(f"   VRAM pico {pico/2**30:.1f} GB de {vram/2**30:.1f} GB", flush=True)
                if pico > 0.90 * vram:
                    raise SystemExit(
                        f"ABORTADO: el paso pide {pico/2**30:.1f} GB de "
                        f"{vram/2**30:.1f} GB. No daria OOM, desbordaria a RAM del "
                        f"sistema y dejaria el equipo inservible. Baja --bs.")
        for gp, b in zip(opt.param_groups, lr_ep):
            gp["lr"] = b
        lrs.step()
        tl /= a.iters

        vl = float("nan")
        if (ep + 1) % 20 == 0 or ep == a.epochs - 1:
            net.eval()
            vl, nb = 0.0, 0
            g = torch.Generator(device=DEV).manual_seed(0)
            with torch.no_grad():
                for d in va:
                    for _ in range(4):
                        pi, psem, pt, pp, pl = sample_patch(
                            *d[1:], a.patch, np.random.default_rng(nb))
                        x0 = N.normalize(torch.from_numpy(pi[None, None]).to(DEV))
                        seg = M.labelmap(psem[None], pt[None], pp[None], pl[None], DEV)
                        noise = torch.randn(x0.shape, device=DEV, generator=g)
                        t = torch.randint(0, nT, (1,), device=DEV, generator=g)
                        xt = sched.add_noise(x0, noise, t)
                        target = sched.get_velocity(x0, noise, t)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            pred = net(x=xt, timesteps=t, seg=seg)
                        vl += F.mse_loss(pred.float(), target).item()
                        nb += 1
            vl /= max(nb, 1)
            print(f"ep {ep+1:4d} loss {tl:.4f} val {vl:.4f} ({time.time()-t0:.0f}s)",
                  flush=True)
            if vl < best:
                best = vl
                torch.save({"model": net.state_dict(), "epoch": ep, "val": vl},
                           ROOT / "ckpt" / "ncct_best.pt")
                print(f"   -> ncct_best.pt (val {vl:.4f})", flush=True)
        else:
            print(f"ep {ep+1:4d} loss {tl:.4f} ({time.time()-t0:.0f}s)", flush=True)

        if a.mon and ((ep + 1) % a.mon == 0 or ep == a.epochs - 1):
            cg, cr, gb = monitorizar(net, ep + 1, ref, mon_dir)
            print(f"   lesion-tejido {cg:+.1f} HU (real {cr:+.1f}) | "
                  f"gris-blanca {gb:+.1f} HU -> mon/ep{ep+1:04d}.png", flush=True)
            with hist.open("a") as fh:
                fh.write(f"{ep+1},{ref_case[0]},{tl:.5f},{vl:.5f},"
                         f"{cg:.2f},{cr:.2f},{gb:.2f}\n")

        torch.save({"model": net.state_dict(), "opt": opt.state_dict(),
                    "lrs": lrs.state_dict(), "epoch": ep, "best": best}, ck)


if __name__ == "__main__":
    main()
