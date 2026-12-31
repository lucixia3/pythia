import sys
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import model as M
import tejidos as T
import hybrid as H
import oclusiones as O

ROOT = Path(__file__).parent
DEV = "cuda"


def load_all():
    data = []
    for ds in ("topaneu", "topcow", "isles"):
        for f in sorted((ROOT / "sem" / ds).glob("*.npz")):
            s = np.load(f)
            for k in ("tis", "par"):
                if k not in s:
                    raise SystemExit(f"{f.name} no tiene '{k}'. Ejecuta antes: "
                                     f"python tejidos.py --workers 6")
            p = np.load(ROOT / "prep" / ds / f.name)
            data.append((f.stem, ds, p["img"].astype(np.float32), s["sem"], s["tis"],
                         s["par"], O.cargar(f.stem)))
    return data


def sample_patch(img, sem, tis, par, P, rng, con_lo=False):
    ves = (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)
    if rng.random() < 0.70 and ves.any():
        idx = np.array(np.nonzero(ves))
        c = idx[:, rng.integers(idx.shape[1])]
    else:
        c = np.array([rng.integers(s) for s in img.shape])
    lo = np.clip(c - P // 2, 0, np.array(img.shape) - P)
    s = tuple(slice(l, l + P) for l in lo)
    if con_lo:
        return img[s], sem[s], tis[s], par[s], lo
    return img[s], sem[s], tis[s], par[s]


def aplicar_oclusion(pi, ps, pt, pp, lo, shape, receta, rng):
    apagados = np.asarray(receta["apagados"], np.uint8)

    ves = np.zeros(ps.shape, np.uint8)
    m = (ps >= C.VESSEL0) & (ps <= C.VESSEL0 + C.N_VESSEL - 1)
    ves[m] = ps[m] - C.VESSEL0 + 1
    lost = (ves > 0) & np.isin(ves, apagados)

    if not lost.any():
        return pi, ps, pt, pp

    ves2 = ves.copy()
    ves2[lost] = 0
    hu = H.render(C.to_hu(pi), ves, ves2, None, rng=rng)
    pi = C.to_unit(hu).astype(np.float32)

    ps = ps.copy()
    ps[lost] = C.SOFT
    pt, pp = pt.copy(), pp.copy()
    _, ind = ndi.distance_transform_edt(lost, return_indices=True)
    ix = tuple(i[lost] for i in ind)
    pt[lost], pp[lost] = pt[ix], pp[ix]
    return pi, ps, pt, pp


def augment(img, sem, tis, par, rng):
    if rng.random() < 0.5:
        img = img[::-1].copy()
        sem = sem[::-1].copy()
        tis = tis[::-1].copy()
        par = par[::-1].copy()
        v = (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)
        sem[v] = C.VESSEL0 + C.LR_SWAP[sem[v] - C.VESSEL0 + 1] - 1
    if rng.random() < 0.3:
        img = img * rng.normal(1.0, 0.05) + rng.normal(0.0, 0.03)
    return (img.astype(np.float32), sem.astype(np.uint8), tis.astype(np.uint8),
            par.astype(np.uint8))


def _contraste(hu, sem):
    ves = (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)
    if ves.sum() < 50:
        return float("nan")
    anillo = ndi.binary_dilation(ves, iterations=6) & ~ndi.binary_dilation(ves, iterations=2)
    if anillo.sum() < 50:
        return float("nan")
    return float(np.median(hu[ves]) - np.median(hu[anillo]))


def _tejido(hu, tis):
    br, cs = tis == T.ENCEFALO, tis == T.LCR
    if br.sum() < 200 or cs.sum() < 200:
        return float("nan")
    return float(np.median(hu[br]) - np.median(hu[cs]))


def _gris_blanca(hu, par):
    g, b = par == T.GRIS, par == T.BLANCA
    if g.sum() < 200 or b.sum() < 200:
        return float("nan")
    return float(np.median(hu[g]) - np.median(hu[b]))


@torch.no_grad()
def monitorizar(net, ep, ref, out_dir, steps=50):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img, sem, tis, par = ref
    P = sem.shape[0]
    torch.cuda.empty_cache()
    modo = net.training
    net.eval()
    try:
        sch = M.sampler()
        sch.set_timesteps(steps)
        g = torch.Generator(device=DEV); g.manual_seed(0)
        x = torch.randn((1, 1, P, P, P), device=DEV, generator=g)
        seg = M.labelmap(sem[None], tis[None], par[None], DEV)
        for t in sch.timesteps:
            tt = torch.full((1,), int(t), device=DEV, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = net(x=x, timesteps=tt, seg=seg).float()
            x, _ = sch.step(e, t, x, generator=g)
        hu = C.to_hu(C.denormalize(x[0, 0].float()).clamp(-1, 1).cpu().numpy())
    finally:
        net.train(modo)
        torch.cuda.empty_cache()

    cg, cr = _contraste(hu, sem), _contraste(C.to_hu(img), sem)
    tg, tr = _tejido(hu, tis), _tejido(C.to_hu(img), tis)
    gg, gr = _gris_blanca(hu, par), _gris_blanca(C.to_hu(img), par)
    z = P // 2
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9))
    for a, (v, t) in zip(axs, ((hu, f"generado  ep {ep}"), (C.to_hu(img), "real"))):
        a.imshow(np.rot90(v[:, :, z]), cmap="gray", vmin=-50, vmax=250)
        a.set_title(t, fontsize=10)
    axs[2].imshow(np.rot90(np.clip(hu, 0, 400)[:, :, z] - np.clip(C.to_hu(img), 0, 400)[:, :, z]),
                  cmap="coolwarm", vmin=-200, vmax=200)
    axs[2].set_title("diferencia", fontsize=10)
    for a in axs:
        a.axis("off")
    fig.suptitle(f"epoca {ep} — vaso-parenquima {cg:+.0f} HU (real {cr:+.0f}) | "
                 f"encefalo-LCR {tg:+.0f} HU (real {tr:+.0f}) | "
                 f"gris-blanca {gg:+.0f} HU (real {gr:+.0f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / f"ep{ep:04d}.png", dpi=95)
    plt.close(fig)
    return cg, cr, tg, tr, gg, gr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--bs", type=int, default=3,
                    help="OJO: con patch 96 el limite son 3 en una tarjeta de 48 GB. "
                         "Ver la tabla en el docstring")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--vessel_w", type=float, default=4.0,
                    help="peso extra de la perdida dentro de los vasos")
    ap.add_argument("--tissue_w", type=float, default=0.0,
                    help="peso extra sobre encefalo/LCR: parenquima mas liso y "
                         "realista (fine-tune). 0 = comportamiento clasico")
    ap.add_argument("--oclu_p", type=float, default=0.35,
                    help="probabilidad de aplicar una receta de oclusion al parche "
                         "(0 = desactivado). Requiere haber corrido oclusiones.py")
    ap.add_argument("--mon", type=int, default=10,
                    help="cada cuantas epocas muestrear y guardar PNG en mon/")
    ap.add_argument("--mon_patch", type=int, default=96)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--from", dest="desde", default="gen_last.pt",
                    help="checkpoint del que reanudar (dentro de ckpt/)")
    ap.add_argument("--warmup", type=int, default=500,
                    help="pasos de rampa lineal del LR. IMPRESCINDIBLE al reanudar "
                         "con los momentos de AdamW reiniciados (ver abajo)")
    a = ap.parse_args()
    (ROOT / "ckpt").mkdir(exist_ok=True)
    mon_dir = ROOT / "mon"; mon_dir.mkdir(exist_ok=True)

    data = load_all()
    rng = np.random.default_rng(0)
    val = {d[0] for d in data[::12]}
    tr = [d for d in data if d[0] not in val]
    va = [d for d in data if d[0] in val]
    from collections import Counter
    con_rec = sum(1 for d in tr if d[6])
    print(f"train {len(tr)} | val {len(va)}  {Counter(d[1] for d in tr)}", flush=True)
    print(f"oclusiones: {con_rec}/{len(tr)} donantes con receta, p={a.oclu_p}"
          f"{'  (corre oclusiones.py)' if not con_rec else ''}", flush=True)

    net = M.build().to(DEV)
    sched = M.scheduler()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-6)
    lrs = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler()
    ep0, best = 0, 1e9

    ck = ROOT / "ckpt" / "gen_last.pt"
    desde = ROOT / "ckpt" / a.desde
    warmup = 0
    if a.resume and desde.exists():
        st = torch.load(desde, map_location=DEV, weights_only=False)
        info = M.warm_start(net, st["model"])
        if info["ampliados"] == 0 and "opt" in st:
            opt.load_state_dict(st["opt"])
        else:
            warmup = a.warmup
            print(f"   ({info['ampliados']} tensores ampliados -> momentos de AdamW "
                  f"reiniciados; rampa de LR de {warmup} pasos)", flush=True)
        if "lrs" in st and st["lrs"].get("T_max") == a.epochs:
            lrs.load_state_dict(st["lrs"])
        else:
            for _ in range(st["epoch"] + 1):
                lrs.step()
            print(f"   (horizonte distinto: scheduler avanzado a mano, "
                  f"lr {lrs.get_last_lr()[0]:.2e})", flush=True)
        ep0, best = st["epoch"] + 1, st.get("best", 1e9)
        print(f"reanudado desde {a.desde} en la epoca {ep0} (best {best:.4f})", flush=True)

    ref_case = va[0] if va else tr[0]
    r = np.random.default_rng(123)
    ref = sample_patch(ref_case[2], ref_case[3], ref_case[4], ref_case[5],
                       a.mon_patch, r)
    print(f"monitor: {ref_case[0]} parche {a.mon_patch}^3 -> {mon_dir}", flush=True)
    hist = ROOT / "mon" / "contraste.csv"
    if not hist.exists():
        hist.write_text("epoca,caso,loss,val,contraste_gen,contraste_real,frac,"
                        "tejido_gen,tejido_real,gris_blanca_gen,gris_blanca_real\n")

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
            xs, ss, ts, ps_ = [], [], [], []
            for _ in range(a.bs):
                _, _, img, sem, tis, par, rec = tr[rng.integers(len(tr))]
                pi, ps, pt, pp, lo = sample_patch(img, sem, tis, par, a.patch, rng,
                                                  con_lo=True)
                if rec and rng.random() < a.oclu_p:
                    m = rec[rng.integers(len(rec))]
                    pi, ps, pt, pp = aplicar_oclusion(pi, ps, pt, pp, lo, img.shape,
                                                      m, rng)
                pi, ps, pt, pp = augment(pi, ps, pt, pp, rng)
                xs.append(pi[None]); ss.append(ps); ts.append(pt); ps_.append(pp)
            x0 = C.normalize(torch.from_numpy(np.stack(xs)).to(DEV))
            sem_t = torch.from_numpy(np.stack(ss).astype(np.int64)).to(DEV)
            tis_t = torch.from_numpy(np.stack(ts).astype(np.int64)).to(DEV)
            seg = M.labelmap(np.stack(ss), np.stack(ts), np.stack(ps_), DEV)

            noise = torch.randn_like(x0)
            t = torch.randint(0, nT, (x0.shape[0],), device=DEV)
            xt = sched.add_noise(x0, noise, t)
            target = sched.get_velocity(x0, noise, t)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(x=xt, timesteps=t, seg=seg)
                w = torch.ones_like(x0)
                ves = ((sem_t >= C.VESSEL0) &
                       (sem_t <= C.VESSEL0 + C.N_VESSEL - 1))[:, None]
                w = w + a.vessel_w * ves.float()
                if a.tissue_w:
                    tej = ((tis_t == T.ENCEFALO) | (tis_t == T.LCR))[:, None]
                    w = w + a.tissue_w * tej.float()
                loss = (w * (pred.float() - target) ** 2).sum() / w.sum()

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item()

            if paso == 1:
                pico = torch.cuda.max_memory_allocated()
                _, vram = torch.cuda.mem_get_info()
                print(f"   VRAM pico {pico/2**30:.1f} GB de {vram/2**30:.1f} GB",
                      flush=True)
                if pico > 0.90 * vram:
                    raise SystemExit(
                        f"\nABORTADO: el paso pide {pico/2**30:.1f} GB y la tarjeta "
                        f"tiene {vram/2**30:.1f} GB.\nNo daria OOM -- desbordaria a "
                        f"RAM del sistema y dejaria el equipo inservible.\n"
                        f"Baja --bs (a 96^3 el maximo son 3) o --patch. "
                        f"Ver la tabla en el docstring.")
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
                for _, _, img, sem, tis, par, _ in va:
                    for _ in range(4):
                        pi, ps, pt, pp = sample_patch(img, sem, tis, par, a.patch,
                                                      np.random.default_rng(nb))
                        x0 = C.normalize(torch.from_numpy(pi[None, None]).to(DEV))
                        seg = M.labelmap(ps[None], pt[None], pp[None], DEV)
                        noise = torch.randn(x0.shape, device=DEV, generator=g)
                        t = torch.randint(0, nT, (1,), device=DEV, generator=g)
                        xt = sched.add_noise(x0, noise, t)
                        target = sched.get_velocity(x0, noise, t)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            pred = net(x=xt, timesteps=t, seg=seg)
                        vl += F.mse_loss(pred.float(), target).item()
                        nb += 1
            vl /= nb
            print(f"ep {ep+1:4d} loss {tl:.4f} val {vl:.4f} ({time.time()-t0:.0f}s)",
                  flush=True)
            if vl < best:
                best = vl
                torch.save({"model": net.state_dict(), "epoch": ep, "val": vl},
                           ROOT / "ckpt" / "gen_best.pt")
                print(f"   -> gen_best.pt (val {vl:.4f})", flush=True)
        else:
            print(f"ep {ep+1:4d} loss {tl:.4f} ({time.time()-t0:.0f}s)", flush=True)

        if a.mon and ((ep + 1) % a.mon == 0 or ep == a.epochs - 1):
            cg, cr, tg, t_real, gg, g_real = monitorizar(net, ep + 1, ref, mon_dir)
            print(f"   vaso-parenquima {cg:+.0f} HU (real {cr:+.0f}) | "
                  f"encefalo-LCR {tg:+.0f} HU (real {t_real:+.0f}) | "
                  f"gris-blanca {gg:+.0f} HU (real {g_real:+.0f})"
                  f"  -> mon/ep{ep+1:04d}.png", flush=True)
            with hist.open("a") as fh:
                fh.write(f"{ep+1},{ref_case[0]},{tl:.5f},{vl:.5f},"
                         f"{cg:.1f},{cr:.1f},{cg/cr if cr else float('nan'):.3f},"
                         f"{tg:.1f},{t_real:.1f},{gg:.1f},{g_real:.1f}\n")

        torch.save({"model": net.state_dict(), "opt": opt.state_dict(),
                    "lrs": lrs.state_dict(), "epoch": ep, "best": best}, ck)


if __name__ == "__main__":
    main()
