"""distribuicoes.py - Diagnostico: onde a erosao muda a distribuicao de declividade e TRI?

Compara, em 513x513, as distribuicoes de declividade e TRI de:
  - recortes reais do SRTM (faixa min-max e mediana entre recortes);
  - metodo A (fBm sem erosao);
  - metodo B (mesmo fBm + erosao) para cada rho pedido.

Para cada condicao, a distribuicao de cada mapa e resumida por seus quantis; as
curvas mostradas sao a media dos quantis entre as sementes (media de quantis,
que preserva a forma da distribuicao). Usa sementes de DIAGNOSTICO (2000+),
distintas das de piloto (1000+) e das finais (0-9).

Uso (raiz do projeto, ambiente ativado):
    python scripts\\distribuicoes.py
    python scripts\\distribuicoes.py --sementes 5 --rhos 1 4
Saidas: results/distribuicoes.png, results/distribuicoes_quantis.csv,
        results/distribuicoes.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perlin import fbm_metros              # noqa: E402
from erosion import erodir, gotas_por_rho  # noqa: E402
from metrics import slope_horn, tri_riley  # noqa: E402

AMPLITUDE = 449.0
SEMENTE_BASE = 2000
PERC = np.array([1, 5, 10, 25, 50, 75, 90, 95, 99], dtype=float)
GRADE = np.linspace(0.5, 99.5, 199)          # grade fina para as curvas


def reescalar(z):
    return (z - z.min()) / (z.max() - z.min()) * AMPLITUDE


def quantis(z, p):
    return (np.percentile(slope_horn(z).ravel(), p),
            np.percentile(tri_riley(z).ravel(), p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=513)
    ap.add_argument("--sementes", type=int, default=5)
    ap.add_argument("--rhos", type=float, nargs="+", default=[1, 4])
    ap.add_argument("--dados", default="data/recortes")
    ap.add_argument("--saida", default="results")
    a = ap.parse_args()

    arqs = sorted(Path(a.dados).glob("recorte_*.npy"))
    if not arqs:
        sys.exit(f"Nenhum recorte em {a.dados}. Rode recortes.py antes.")

    # --- reais ---
    real = {"decl": [], "tri": []}
    for f in arqs:
        z = np.load(f).astype(np.float64)
        s, t = quantis(z, GRADE)
        real["decl"].append(s)
        real["tri"].append(t)
    real = {k: np.array(v) for k, v in real.items()}
    print(f"{len(arqs)} recortes reais.")

    # --- sinteticos ---
    erodir(fbm_metros(65, 0), 100, 0)        # aquece o Numba
    cond = ["A"] + [f"B rho={r:g}" for r in a.rhos]
    sint = {c: {"decl": [], "tri": []} for c in cond}
    for k in range(a.sementes):
        sem = SEMENTE_BASE + k
        z = fbm_metros(a.n, sem)
        s, t = quantis(z, GRADE)
        sint["A"]["decl"].append(s)
        sint["A"]["tri"].append(t)
        for r in a.rhos:
            e, _ = erodir(z, gotas_por_rho(a.n, r), sem)
            s, t = quantis(reescalar(e), GRADE)
            sint[f"B rho={r:g}"]["decl"].append(s)
            sint[f"B rho={r:g}"]["tri"].append(t)
        print(f"semente {sem} ok")
    sint = {c: {m: np.array(v) for m, v in d.items()} for c, d in sint.items()}

    # --- tabela de percentis ---
    idx = [int(np.argmin(np.abs(GRADE - p))) for p in PERC]
    rotulo = {"decl": "declividade (graus)", "tri": "TRI (m)"}
    linhas = []
    resumo = {}
    for m in ("decl", "tri"):
        print(f"\n=== {rotulo[m]}: percentis (media entre mapas) ===")
        cab = f"{'':14}" + "".join(f"{'p%g' % p:>8}" for p in PERC)
        print(cab)
        rmed = np.median(real[m], axis=0)[idx]
        rmin = real[m].min(axis=0)[idx]
        rmax = real[m].max(axis=0)[idx]
        print(f"{'real mediana':14}" + "".join(f"{v:8.1f}" for v in rmed))
        print(f"{'real minimo':14}" + "".join(f"{v:8.1f}" for v in rmin))
        print(f"{'real maximo':14}" + "".join(f"{v:8.1f}" for v in rmax))
        resumo[m] = {"real_mediana": rmed.tolist(), "real_min": rmin.tolist(),
                     "real_max": rmax.tolist()}
        for nome, v in (("real mediana", rmed), ("real minimo", rmin), ("real maximo", rmax)):
            linhas.append([m, nome] + [round(x, 3) for x in v])
        qa = sint["A"][m].mean(axis=0)[idx]
        for c in cond:
            q = sint[c][m].mean(axis=0)[idx]
            print(f"{c:14}" + "".join(f"{x:8.1f}" for x in q))
            linhas.append([m, c] + [round(x, 3) for x in q])
            resumo[m][c] = q.tolist()
            if c != "A":
                dq = q - qa
                print(f"{'  (B - A)':14}" + "".join(f"{x:+8.2f}" for x in dq))
                linhas.append([m, f"{c} menos A"] + [round(x, 3) for x in dq])
        # onde A fica em relacao a faixa real
        fora_baixo = [f"p{p:g}" for p, v, lo in zip(PERC, qa, rmin) if v < lo]
        fora_alto = [f"p{p:g}" for p, v, hi in zip(PERC, qa, rmax) if v > hi]
        print(f"A abaixo do minimo real em: {fora_baixo or 'nenhum percentil'}; "
              f"acima do maximo real em: {fora_alto or 'nenhum percentil'}")
        resumo[m]["A_abaixo_min_real"] = fora_baixo
        resumo[m]["A_acima_max_real"] = fora_alto

    Path(a.saida).mkdir(exist_ok=True)
    with open(Path(a.saida) / "distribuicoes_quantis.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metrica", "condicao"] + [f"p{p:g}" for p in PERC])
        w.writerows(linhas)
    with open(Path(a.saida) / "distribuicoes.json", "w") as f:
        json.dump(dict(n=a.n, sementes=a.sementes, rhos=a.rhos, percentis=PERC.tolist(),
                       resumo=resumo), f, indent=2)

    # --- figura ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cores = {"A": "C0"}
    for i, r in enumerate(a.rhos):
        cores[f"B rho={r:g}"] = f"C{i + 1}"
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for j, m in enumerate(("decl", "tri")):
        a0 = ax[0, j]
        a0.fill_betweenx(GRADE / 100, real[m].min(axis=0), real[m].max(axis=0),
                         color="0.85", label="reais (mín–máx)")
        a0.plot(np.median(real[m], axis=0), GRADE / 100, c="0.4", lw=1.5, label="real (mediana)")
        for c in cond:
            a0.plot(sint[c][m].mean(axis=0), GRADE / 100, c=cores[c], lw=1.5, label=c)
        a0.set(xlabel=rotulo[m], ylabel="probabilidade acumulada",
               title=f"Distribuição acumulada: {rotulo[m]}")
        a0.legend(fontsize=8, loc="lower right")
        a1 = ax[1, j]
        qa = sint["A"][m].mean(axis=0)
        for c in cond[1:]:
            a1.plot(GRADE, sint[c][m].mean(axis=0) - qa, c=cores[c], label=c)
        a1.axhline(0, c="k", lw=0.8)
        a1.set(xlabel="percentil", ylabel="B − A (mesmas unidades)",
               title=f"Onde a erosão desloca a distribuição: {rotulo[m]}")
        a1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(a.saida) / "distribuicoes.png", dpi=150)
    print("\nSalvo em", a.saida)


if __name__ == "__main__":
    main()
