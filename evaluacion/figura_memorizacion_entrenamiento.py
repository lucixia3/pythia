import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parents[1] / "validacion_v28" / "memorizacion_entrenamiento"
res = json.loads((D / "memorizacion_entrenamiento.json").read_text(encoding="utf-8"))
mm = json.loads((_R.REPO / "figuras/aprendida/memorization_learned_46.json").read_text(encoding="utf-8"))
paneles = [("Intracranial mask, max Dice\nall training maps (790)", res["por_caso"]["dice"], mm["real_real"]["dice_publica"]),
           ("NCCT, max intracerebral NCC\nall ISLES'24 NCCT (148)", res["por_caso"]["ncc_ncct"], res["real_real_ncc_ncct"]),
           ("CTA, max intracerebral NCC\nall training angiograms (209)", res["por_caso"]["ncc_cta"], res["real_real_ncc_cta"])]
rng = np.random.default_rng(0)
fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
for x, (tit, g, r), l in zip(axs, paneles, "abc"):
    g, r = np.array(g), np.array(r); p = float(np.percentile(r, 95))
    x.violinplot([r], [0], showmedians=True)
    x.scatter(rng.uniform(-0.1, 0.1, r.size), r, s=4, color="gray", alpha=0.45)
    x.scatter(1 + rng.uniform(-0.1, 0.1, g.size), g, s=22, color="tab:green", label=f"Synth ({g.size}; above p95: {(g > p).sum()})")
    x.hlines(np.median(g), 0.75, 1.25, color="k", lw=2)
    x.axhline(p, color="k", ls="--", lw=1, label=f"Real data p95 ({p:.3f})")
    x.set_xticks([0, 1], ["Real data\n(nearest other real)", "Synth\n(nearest real)"])
    x.set_title(tit, fontsize=10)
    lo, hi = min(r.min(), g.min()), max(r.max(), g.max(), p)
    x.set_ylim(lo - 0.30 * (hi - lo), hi + 0.04 * (hi - lo))
    x.legend(fontsize=7.5, loc="lower left")
    x.text(-0.12, 1.02, l, transform=x.transAxes, fontsize=13, weight="bold")
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(D / f"fig-memorizacion.{e}", dpi=300)
print(len(mm["real_real"]["dice_publica"]), res["resumen"]["dice_entrenamiento"]["real_real_p95"])
