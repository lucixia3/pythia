from __future__ import annotations

import argparse
import sys

import ablacion_grafo as AG
import ablacion_grafo_v2 as V2

E = AG.E
A1 = [("R-ICA-C6-C7", "R-A1A2"), ("L-ICA-C6-C7", "L-A1A2")]
FLOW0, COMM0 = list(E.FLOW), list(E.COMM)


def pon(bidir):
    E.FLOW[:] = [e for e in FLOW0 if not (bidir and e in A1)]
    E.COMM[:] = COMM0 + (A1 if bidir else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["bidireccional", "salvo_T"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_ml", type=float, default=1.0)
    a = ap.parse_args()
    grafo0 = AG.grafo

    def grafo(ves, variante, arteria, **kw):
        pon(not (a.modo == "salvo_T" and arteria.endswith("ICA-C6-C7")))
        try:
            return grafo0(ves, variante, arteria, **kw)
        finally:
            pon(False)

    AG.grafo = grafo
    sys.argv = [sys.argv[0], "--out", a.out, "--min_ml", str(a.min_ml)]
    V2.main()


if __name__ == "__main__":
    main()
