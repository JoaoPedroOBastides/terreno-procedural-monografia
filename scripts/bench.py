"""bench.py - Custo de geracao: fBm (metodo A) e erosao por gotas (metodo B).

Protocolo (ver secao "Protocolo experimental"):
  - resolucoes 129, 257 e 513; 30 repeticoes por resolucao e componente;
  - uma chamada de aquecimento antes das medicoes (exclui a compilacao do Numba);
  - time.perf_counter; reportam-se mediana e desvio padrao;
  - fBm e erosao medidos separadamente; t_B = t_fBm + t_erosao (somados repeticao a
    repeticao, ja que a erosao parte do fBm da mesma semente);
  - execucoes INTERCALADAS: em cada repeticao percorrem-se todas as resolucoes e todos
    os rho, em ordem rotacionada, para que variacoes do sistema afetem todos igualmente;
  - o coletor de lixo e desligado durante cada chamada medida;
  - tempo de t_fBm: fbm_metros (gera, normaliza para [0,1] e escala para 449 m);
    tempo de t_erosao: erodir (inclui a copia do mapa de entrada), sem a normalizacao
    final e sem as metricas;
  - orcamento do cenario interativo: 16,7 ms (60 quadros/s); "cabe" = mediana <= 16,7 ms.

Uso (raiz do projeto, ambiente ativado):
    python scripts\\bench.py
    python scripts\\bench.py --reps 30 --rhos 0.25 1 2 4

ANTES DE RODAR: feche outros programas pesados, deixe o notebook na tomada e o plano de
energia em "Alto desempenho"; nao use o computador durante a medicao (leva alguns minutos).

Saidas: results/bench_bruto.csv, results/bench_resumo.csv, results/bench.json,
        results/bench.png
"""
import argparse
import csv
import gc
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perlin                                   # noqa: E402
from perlin import fbm_metros, GANHO_PADRAO     # noqa: E402
from erosion import erodir, gotas_por_rho       # noqa: E402

ORCAMENTO_MS = 1000.0 / 60.0                    # 16,67 ms
AMPLITUDE = 449.0


def cronometrar(f, *args, **kw):
    gc.collect()
    gc.disable()
    try:
        t0 = time.perf_counter()
        r = f(*args, **kw)
        dt = time.perf_counter() - t0
    finally:
        gc.enable()
    return r, dt * 1000.0                       # milissegundos


def ambiente():
    import numba
    import scipy
    return dict(python=platform.python_version(), sistema=platform.platform(),
                processador=platform.processor(), numpy=np.__version__,
                numba=numba.__version__, scipy=scipy.__version__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--tamanhos", type=int, nargs="+", default=[129, 257, 513])
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.25, 1, 2, 4])
    ap.add_argument("--semente-base", type=int, default=0)
    ap.add_argument("--saida", default="results")
    a = ap.parse_args()

    tam, rhos = list(a.tamanhos), list(a.rhos)
    amb = ambiente()
    print("Ambiente:", amb)
    print(f"Ganho do fBm: {GANHO_PADRAO} | repeticoes: {a.reps} | tamanhos: {tam} | rhos: {rhos}")

    # aquecimento: compila e toca a memoria em cada resolucao
    for n in tam:
        z = fbm_metros(n, 999, amplitude=AMPLITUDE)
        erodir(z, gotas_por_rho(n, min(rhos)), 999)

    tf = {n: [] for n in tam}
    te = {n: {r: [] for r in rhos} for n in tam}
    bruto = []
    for rep in range(a.reps):
        ordem_n = tam[rep % len(tam):] + tam[:rep % len(tam)]
        for n in ordem_n:
            sem = a.semente_base + rep
            z, t_f = cronometrar(fbm_metros, n, sem, amplitude=AMPLITUDE)
            tf[n].append(t_f)
            bruto.append([rep, n, "fbm", "", round(t_f, 4)])
            ordem_r = rhos[rep % len(rhos):] + rhos[:rep % len(rhos)]
            for r in ordem_r:
                _, t_e = cronometrar(erodir, z, gotas_por_rho(n, r), sem)
                te[n][r].append(t_e)
                bruto.append([rep, n, "erosao", r, round(t_e, 4)])
        print(f"repeticao {rep + 1}/{a.reps} ok", end="\r", flush=True)
    print()

    Path(a.saida).mkdir(exist_ok=True)
    with open(Path(a.saida) / "bench_bruto.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["repeticao", "N", "componente", "rho", "tempo_ms"])
        w.writerows(bruto)

    def est(x):
        x = np.asarray(x)
        return float(np.median(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0

    resumo, linhas = [], []
    print("\n=== Tempos (ms): mediana +- desvio padrao ===")
    for n in tam:
        mf, sf = est(tf[n])
        cabe_a = mf <= ORCAMENTO_MS
        print(f"\nN = {n}:  t_fBm = {mf:.3f} +- {sf:.3f} ms  (metodo A {'CABE' if cabe_a else 'NAO cabe'} em {ORCAMENTO_MS:.1f} ms)")
        for r in rhos:
            me, se = est(te[n][r])
            tb = np.array(tf[n]) + np.array(te[n][r])
            mb, sb = est(tb)
            razao = tb / np.array(tf[n])
            mr, sr = est(razao)
            dentro = float(np.mean(tb <= ORCAMENTO_MS) * 100)
            cabe_b = mb <= ORCAMENTO_MS
            print(f"  rho={r:<5g} t_erosao = {me:9.3f} +- {se:7.3f} | t_B = {mb:9.3f} +- {sb:7.3f} | "
                  f"razao = {mr:7.1f} | B {'CABE' if cabe_b else 'NAO cabe'} ({dentro:.0f}% das repeticoes <= 16,7 ms)")
            linhas.append([n, r, round(mf, 4), round(sf, 4), round(me, 4), round(se, 4),
                           round(mb, 4), round(sb, 4), round(mr, 2), round(sr, 2),
                           "sim" if cabe_a else "nao", "sim" if cabe_b else "nao", round(dentro, 1)])
            resumo.append(dict(N=n, rho=r, t_fbm_mediana=mf, t_fbm_dp=sf, t_erosao_mediana=me,
                               t_erosao_dp=se, t_B_mediana=mb, t_B_dp=sb, razao_mediana=mr,
                               razao_dp=sr, A_cabe=bool(cabe_a), B_cabe=bool(cabe_b),
                               pct_reps_B_dentro=dentro))

    with open(Path(a.saida) / "bench_resumo.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "rho", "t_fBm_mediana_ms", "t_fBm_dp_ms", "t_erosao_mediana_ms",
                    "t_erosao_dp_ms", "t_B_mediana_ms", "t_B_dp_ms", "razao_mediana",
                    "razao_dp", "A_cabe_16.7ms", "B_cabe_16.7ms", "pct_reps_B_dentro"])
        w.writerows(linhas)

    # expoente de escala: tempo ~ N^k (esperado k ~ 2: oitavas e rho constantes)
    logn = np.log(np.array(tam, dtype=float))
    expo = {}
    if len(tam) >= 2:
        expo["fbm"] = float(np.polyfit(logn, np.log([np.median(tf[n]) for n in tam]), 1)[0])
        for r in rhos:
            expo[f"erosao_rho{r:g}"] = float(
                np.polyfit(logn, np.log([np.median(te[n][r]) for n in tam]), 1)[0])
        print("\n=== Expoente de escala (tempo ~ N^k; esperado ~ 2) ===")
        for k, v in expo.items():
            print(f"  {k:16} k = {v:.2f}")

    with open(Path(a.saida) / "bench.json", "w") as f:
        json.dump(dict(ambiente=amb, ganho=GANHO_PADRAO, repeticoes=a.reps, tamanhos=tam,
                       rhos=rhos, orcamento_ms=ORCAMENTO_MS, expoentes=expo, resumo=resumo),
                  f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    ax[0].plot(tam, [np.median(tf[n]) for n in tam], "o-", c="k", label="fBm (método A)")
    for i, r in enumerate(rhos):
        ax[0].plot(tam, [np.median(te[n][r]) for n in tam], "s--", c=f"C{i}",
                   label=f"erosão, ρ = {r:g}")
    ax[0].axhline(ORCAMENTO_MS, c="r", lw=1)
    ax[0].text(tam[0], ORCAMENTO_MS * 1.1, "orçamento 16,7 ms", color="r", fontsize=8)
    ax[0].set(xscale="log", yscale="log", xlabel="N (amostras por lado)",
              ylabel="tempo, mediana (ms)", title="Custo de geração")
    ax[0].set_xticks(tam)
    ax[0].set_xticklabels([str(n) for n in tam])
    ax[0].legend(fontsize=8)
    for i, r in enumerate(rhos):
        ax[1].plot(tam, [np.median((np.array(tf[n]) + np.array(te[n][r])) / np.array(tf[n]))
                         for n in tam], "o-", c=f"C{i}", label=f"ρ = {r:g}")
    ax[1].set(xscale="log", yscale="log", xlabel="N (amostras por lado)",
              ylabel="razão (t_fBm + t_erosão) / t_fBm", title="Custo relativo do método B")
    ax[1].set_xticks(tam)
    ax[1].set_xticklabels([str(n) for n in tam])
    ax[1].legend(fontsize=8)
    for x_ in ax:
        x_.xaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    fig.savefig(Path(a.saida) / "bench.png", dpi=150)
    print("\nSalvo em", a.saida)


if __name__ == "__main__":
    main()
