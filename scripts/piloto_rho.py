"""piloto_rho.py - Piloto para escolher rho (gotas por celula, G = rho * N^2).

Para cada rho, erode mapas fBm (513x513, 449 m, 30 m/celula) e mede a distancia
D (Kolmogorov-Smirnov) de declividade e TRI em relacao aos recortes reais
(media sobre os recortes; mediana sobre as sementes). Procura o menor rho a
partir do qual D deixa de melhorar de forma relevante.

IMPORTANTE: usa sementes de PILOTO (1000+), diferentes das sementes finais do
experimento (0-9), para que a escolha de rho nao seja ajustada aos mapas finais.

Uso (na raiz do projeto, com o ambiente ativado):
    python scripts\\piloto_rho.py
    python scripts\\piloto_rho.py --sementes 5 --rhos 0.25 0.5 1 2 4 8 16
Saidas: results/piloto_rho.csv, results/piloto_rho.json, results/piloto_rho.png
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perlin import fbm_metros              # noqa: E402
from erosion import erodir, gotas_por_rho  # noqa: E402
from metrics import slope_horn, tri_riley, ks_distance  # noqa: E402

AMPLITUDE = 449.0
SEMENTE_BASE = 1000


def reescalar(z, amplitude=AMPLITUDE):
    return (z - z.min()) / (z.max() - z.min()) * amplitude


def d_medio(z, reais):
    """D medio (declividade, TRI) de um mapa contra todos os recortes reais."""
    s, t = slope_horn(z).ravel(), tri_riley(z).ravel()
    ds = np.mean([ks_distance(s, r[0]) for r in reais])
    dt = np.mean([ks_distance(t, r[1]) for r in reais])
    return ds, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=513)
    ap.add_argument("--sementes", type=int, default=5)
    ap.add_argument("--rhos", type=float, nargs="+",
                    default=[0.25, 0.5, 1, 2, 4, 8, 16])
    ap.add_argument("--tol", type=float, default=0.01,
                    help="melhora absoluta de D abaixo da qual considera estabilizado")
    ap.add_argument("--dados", default="data/recortes")
    ap.add_argument("--saida", default="results")
    a = ap.parse_args()

    arqs = sorted(Path(a.dados).glob("recorte_*.npy"))
    if not arqs:
        sys.exit(f"Nenhum recorte em {a.dados}. Rode recortes.py antes.")
    reais = []
    for f in arqs:
        z = np.load(f).astype(np.float64)
        reais.append((slope_horn(z).ravel(), tri_riley(z).ravel()))
    print(f"{len(arqs)} recortes reais carregados.")

    # aquece o Numba (compilacao fora da medicao)
    erodir(fbm_metros(65, 0), 100, 0)

    rhos = sorted(a.rhos)
    linhas = []                      # (semente, rho, tempo, dS, dT)  rho=0 -> sem erosao
    for k in range(a.sementes):
        sem = SEMENTE_BASE + k
        z = fbm_metros(a.n, sem)
        ds, dt = d_medio(z, reais)
        linhas.append((sem, 0.0, 0.0, ds, dt))
        for rho in rhos:
            t0 = time.perf_counter()
            e, _ = erodir(z, gotas_por_rho(a.n, rho), sem)
            tempo = time.perf_counter() - t0
            ds, dt = d_medio(reescalar(e), reais)
            linhas.append((sem, rho, tempo, ds, dt))
            print(f"semente {sem} rho={rho:<5g} {tempo:6.2f}s  D_decl={ds:.3f}  D_TRI={dt:.3f}")

    Path(a.saida).mkdir(exist_ok=True)
    with open(Path(a.saida) / "piloto_rho.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["semente", "rho", "tempo_s", "D_declividade", "D_TRI"])
        w.writerows(linhas)

    arr = np.array(linhas)
    todos = [0.0] + rhos
    med = {}
    for r in todos:
        m = arr[arr[:, 1] == r]
        med[r] = dict(tempo=float(np.median(m[:, 2])), dS=float(np.median(m[:, 3])),
                      dT=float(np.median(m[:, 4])))

    print("\n=== Mediana entre sementes ===")
    print(f"{'rho':>6} {'tempo(s)':>9} {'D_decl':>8} {'D_TRI':>8}")
    for r in todos:
        print(f"{r:6g} {med[r]['tempo']:9.2f} {med[r]['dS']:8.3f} {med[r]['dT']:8.3f}")

    # menor rho cuja melhora para o proximo rho (dobro) e < tol nas duas metricas
    sugestao = None
    for i in range(1, len(todos) - 1):
        r, prox = todos[i], todos[i + 1]
        if (abs(med[r]["dS"] - med[prox]["dS"]) < a.tol
                and abs(med[r]["dT"] - med[prox]["dT"]) < a.tol):
            sugestao = r
            break
    print("\nSem erosao (A):  D_decl=%.3f  D_TRI=%.3f" % (med[0.0]["dS"], med[0.0]["dT"]))
    if sugestao is None:
        print(f"D ainda muda mais de {a.tol} ate o maior rho testado: "
              "teste rhos maiores ou aceite o maior rho como limite de tempo.")
    else:
        print(f"Menor rho com variacao < {a.tol} ate o proximo: {sugestao:g} "
              f"(~{med[sugestao]['tempo']:.1f} s por mapa em {a.n}x{a.n}).")

    with open(Path(a.saida) / "piloto_rho.json", "w") as f:
        json.dump(dict(n=a.n, sementes=a.sementes, tol=a.tol, sugestao_rho=sugestao,
                       mediana={str(k): v for k, v in med.items()}), f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    x = rhos
    ax[0].plot(x, [med[r]["dS"] for r in x], "o-", label="declividade")
    ax[0].plot(x, [med[r]["dT"] for r in x], "s-", label="TRI")
    ax[0].axhline(med[0.0]["dS"], ls="--", c="C0", lw=1)
    ax[0].axhline(med[0.0]["dT"], ls="--", c="C1", lw=1)
    ax[0].set_xscale("log", base=2)
    ax[0].set(xlabel="rho (gotas por celula)", ylabel="D médio vs. recortes reais",
              title="Realismo (tracejado: sem erosão)")
    ax[0].legend()
    ax[1].plot(x, [med[r]["tempo"] for r in x], "o-", c="C2")
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].set(xlabel="rho (gotas por celula)", ylabel="tempo de erosão (s)",
              title=f"Custo da erosão ({a.n}x{a.n})")
    fig.tight_layout()
    fig.savefig(Path(a.saida) / "piloto_rho.png", dpi=150)
    print("Salvo em", a.saida)


if __name__ == "__main__":
    main()
