"""Calcula declividade e TRI dos recortes reais e a "régua" de variabilidade
natural: a distância D (KS) entre todos os pares de recortes reais.

Uso (na pasta do projeto, com o ambiente ativo, depois de rodar recortes.py):
    python scripts/regua_real.py

Saídas em results/:
    regua_real_pares.csv   D de declividade e de TRI para cada par de recortes
    regua_real.json        resumo (mín, mediana, máx dos D entre pares)
    regua_real.png         distribuições de declividade e de TRI por recorte
"""
import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import DX, ks_distance, slope_horn, tri_riley  # noqa: E402


def resumo(v):
    v = np.asarray(v)
    return {"min": float(v.min()), "mediana": float(np.median(v)),
            "max": float(v.max())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--recortes", default="data/recortes")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    arqs = sorted(Path(args.recortes).glob("recorte_*.npy"))
    if len(arqs) < 3:
        sys.exit(f"Preciso de pelo menos 3 recortes em {args.recortes}/ "
                 f"(achei {len(arqs)}). Rode recortes.py antes.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    dados = {}
    print(f"Espaçamento horizontal adotado: {DX:.0f} m\n")
    print(f"{'recorte':<14}{'relevo(m)':>10}{'decl. med.':>12}{'decl. p95':>11}"
          f"{'TRI med.':>10}{'TRI p95':>9}")
    for f in arqs:
        z = np.load(f).astype(np.float64)
        s = slope_horn(z).ravel()
        t = tri_riley(z).ravel()
        dados[f.stem] = (s, t)
        print(f"{f.stem:<14}{z.max() - z.min():>10.0f}{np.median(s):>11.1f}°"
              f"{np.percentile(s, 95):>10.1f}°{np.median(t):>9.1f}"
              f"{np.percentile(t, 95):>9.1f}")

    nomes = list(dados)
    pares = list(itertools.combinations(nomes, 2))
    print(f"\nCalculando D (KS) para {len(pares)} pares...")
    t0 = time.perf_counter()
    linhas = []
    for a, b in pares:
        linhas.append({"a": a, "b": b,
                       "D_declividade": ks_distance(dados[a][0], dados[b][0]),
                       "D_TRI": ks_distance(dados[a][1], dados[b][1])})
    print(f"  ({time.perf_counter() - t0:.1f} s)")

    with open(out / "regua_real_pares.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["a", "b", "D_declividade", "D_TRI"])
        w.writeheader()
        w.writerows(linhas)

    rd = resumo([l["D_declividade"] for l in linhas])
    rt = resumo([l["D_TRI"] for l in linhas])
    print("\nRégua de variabilidade natural (D entre pares de recortes reais):")
    print(f"  declividade: mín {rd['min']:.3f} | mediana {rd['mediana']:.3f} | "
          f"máx {rd['max']:.3f}")
    print(f"  TRI        : mín {rt['min']:.3f} | mediana {rt['mediana']:.3f} | "
          f"máx {rt['max']:.3f}")

    with open(out / "regua_real.json", "w", encoding="utf-8") as f:
        json.dump({"n_recortes": len(nomes), "n_pares": len(pares), "dx_m": DX,
                   "D_declividade": rd, "D_TRI": rt}, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for nome, (s, t) in dados.items():
        for k, v in enumerate((s, t)):
            vs = np.sort(v)[::50]
            ax[k].plot(vs, np.linspace(0, 1, vs.size), lw=1, alpha=0.8)
    ax[0].set_xlabel("declividade (graus)")
    ax[1].set_xlabel("TRI de Riley (m)")
    for a_ in ax:
        a_.set_ylabel("distribuição acumulada")
        a_.grid(alpha=0.3)
    ax[0].set_title("Declividade por recorte real")
    ax[1].set_title("TRI por recorte real")
    fig.tight_layout()
    fig.savefig(out / "regua_real.png", dpi=120)
    print(f"\nSalvo em {out}/: regua_real_pares.csv, regua_real.json, regua_real.png")


if __name__ == "__main__":
    main()
