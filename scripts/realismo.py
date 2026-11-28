"""realismo.py - Experimento final de realismo: metodo A (fBm) contra metodo B (fBm + erosao).

Para cada semente (0 a 9) e cada configuracao, gera o mapa de 513x513 (449 m, 30 m/celula),
calcula declividade (Horn) e TRI (Riley) e a distancia D de Kolmogorov-Smirnov contra cada um
dos recortes reais. O metodo B parte do MESMO fBm da semente (comparacao pareada).

Configuracao principal: ganho 0,6 e rho = 1.
Sensibilidades: rho = 0,25, 2 e 4 (ganho 0,6); ganho 0,55 e 0,65 (com rho = 1).

Referencias de variabilidade natural (recortes reais):
  - leave-one-out: para cada recorte, D medio contra os outros recortes (10 valores por metrica);
    um metodo esta "dentro da variabilidade natural" quando seu D medio cai entre o minimo e o
    maximo desses valores;
  - cruzada treino x teste (mesma divisao da calibracao do ganho: indices pares = treino,
    impares = teste), para interpretar o D contra cada grupo.

Estatistica: por configuracao, diferenca pareada DeltaD = D(B) - D(A) por semente; reportam-se a
mediana, a variacao relativa, o numero de sementes em que DeltaD < 0 e dois p-valores
(teste do sinal exato e Wilcoxon), lembrando que celulas vizinhas sao correlacionadas e D e
usado como DISTANCIA, nao como teste de significancia sobre as celulas.

Uso (raiz do projeto, ambiente ativado):
    python scripts\\realismo.py
    python scripts\\realismo.py --sementes 10
Leva alguns minutos. Saidas em results/:
    realismo_mapas.csv, realismo_resumo.csv, realismo.json, realismo.png
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perlin import fbm_metros, GANHO_PADRAO            # noqa: E402
from erosion import erodir, gotas_por_rho              # noqa: E402
from metrics import slope_horn, tri_riley, ks_distance  # noqa: E402

AMPLITUDE = 449.0


def reescalar(z):
    return (z - z.min()) / (z.max() - z.min()) * AMPLITUDE


def fmt(g):
    return f"{g:g}".replace(".", ",")


def rotulo(met, g, rho):
    return "A" if met == "A" else f"B (rho = {fmt(rho)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=513)
    ap.add_argument("--sementes", type=int, default=10)
    ap.add_argument("--ganho", type=float, default=GANHO_PADRAO)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--rhos-sens", type=float, nargs="*", default=[0.25, 2, 4])
    ap.add_argument("--ganhos-sens", type=float, nargs="*", default=[0.55, 0.65])
    ap.add_argument("--dados", default="data/recortes")
    ap.add_argument("--saida", default="results")
    a = ap.parse_args()

    # ------------------------------------------------------------------ recortes reais
    arqs = sorted(Path(a.dados).glob("recorte_*.npy"))
    if len(arqs) < 4:
        sys.exit(f"Sao necessarios pelo menos 4 recortes em {a.dados}.")
    reais = []
    for f in arqs:
        z = np.load(f).astype(np.float64)
        reais.append((slope_horn(z).ravel(), tri_riley(z).ravel()))
    m = len(reais)
    idx_treino = list(range(0, m, 2))
    idx_teste = list(range(1, m, 2))
    print(f"{m} recortes: {len(idx_treino)} treino (indices pares) e {len(idx_teste)} teste (impares).")

    # matriz de D entre recortes reais (declividade e TRI)
    Dr = {"decl": np.zeros((m, m)), "tri": np.zeros((m, m))}
    for i in range(m):
        for j in range(i + 1, m):
            Dr["decl"][i, j] = Dr["decl"][j, i] = ks_distance(reais[i][0], reais[j][0])
            Dr["tri"][i, j] = Dr["tri"][j, i] = ks_distance(reais[i][1], reais[j][1])

    ref = {}
    for k in ("decl", "tri"):
        M = Dr[k]
        loo = [float(np.mean([M[i, j] for j in range(m) if j != i])) for i in range(m)]
        ref[k] = dict(
            loo=loo, loo_min=min(loo), loo_med=float(np.median(loo)), loo_max=max(loo),
            vs_treino=[float(np.mean([M[i, j] for j in idx_treino])) for i in idx_teste],
            vs_teste=[float(np.mean([M[i, j] for j in idx_teste])) for i in idx_treino])
    print("\n=== Variabilidade natural (D medio de cada recorte contra os demais) ===")
    for k, nome in (("decl", "declividade"), ("tri", "TRI")):
        r = ref[k]
        print(f"{nome:12} leave-one-out: min {r['loo_min']:.3f} | mediana {r['loo_med']:.3f} | max {r['loo_max']:.3f}"
              f" | referencia vs. treino (recortes de teste): mediana {np.median(r['vs_treino']):.3f}"
              f" | vs. teste (recortes de treino): mediana {np.median(r['vs_teste']):.3f}")

    # ------------------------------------------------------------------ configuracoes
    cfgs = [("A", a.ganho, None)]
    for r in [a.rho] + list(a.rhos_sens):
        cfgs.append(("B", a.ganho, r))
    for g in a.ganhos_sens:
        cfgs.append(("A", g, None))
        cfgs.append(("B", g, a.rho))
    ganhos = sorted({c[1] for c in cfgs})

    erodir(fbm_metros(65, 0), 100, 0)          # aquece o Numba

    def avaliar(z):
        s, t = slope_horn(z).ravel(), tri_riley(z).ravel()
        ds = np.array([ks_distance(s, r[0]) for r in reais])
        dt = np.array([ks_distance(t, r[1]) for r in reais])
        return ds, dt

    linhas = []                                 # um registro por semente x configuracao
    t0 = time.perf_counter()
    for sem in range(a.sementes):
        base = {g: fbm_metros(a.n, sem, ganho=g, amplitude=AMPLITUDE) for g in ganhos}
        for met, g, rho in cfgs:
            if met == "A":
                z = base[g]
            else:
                e, _ = erodir(base[g], gotas_por_rho(a.n, rho), sem)
                z = reescalar(e)
            ds, dt = avaliar(z)
            linhas.append(dict(semente=sem, metodo=met, ganho=g, rho=rho if rho else 0.0,
                               decl_todos=float(ds.mean()), decl_treino=float(ds[idx_treino].mean()),
                               decl_teste=float(ds[idx_teste].mean()),
                               tri_todos=float(dt.mean()), tri_treino=float(dt[idx_treino].mean()),
                               tri_teste=float(dt[idx_teste].mean())))
        dec = time.perf_counter() - t0
        print(f"semente {sem} ok ({dec / 60:.1f} min)", flush=True)

    Path(a.saida).mkdir(exist_ok=True)
    cab = ["semente", "metodo", "ganho", "rho", "decl_todos", "decl_treino", "decl_teste",
           "tri_todos", "tri_treino", "tri_teste"]
    with open(Path(a.saida) / "realismo_mapas.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cab)
        for L in linhas:
            w.writerow([L[c] if not isinstance(L[c], float) else round(L[c], 6) for c in cab])

    # ------------------------------------------------------------------ resumo
    def sel(met, g, rho):
        return sorted([L for L in linhas if L["metodo"] == met and L["ganho"] == g
                       and (rho is None or L["rho"] == rho)], key=lambda L: L["semente"])

    metricas = [("decl", "declividade"), ("tri", "TRI")]
    resumo = []
    print("\n=== D medio contra os recortes reais (mediana entre sementes) ===")
    print(f"{'configuracao':28} | {'decl todos':>10} {'treino':>7} {'teste':>7} {'dentro?':>8} |"
          f" {'TRI todos':>10} {'treino':>7} {'teste':>7} {'dentro?':>8}")
    for met, g, rho in cfgs:
        S = sel(met, g, rho)
        nome = f"{rotulo(met, g, rho)}, ganho {fmt(g)}"
        reg = dict(configuracao=nome, metodo=met, ganho=g, rho=rho)
        partes = []
        for k, _ in metricas:
            todos = np.array([L[f"{k}_todos"] for L in S])
            med = float(np.median(todos))
            dentro = float(np.mean((todos >= ref[k]["loo_min"]) & (todos <= ref[k]["loo_max"])) * 100)
            reg[f"{k}_todos_mediana"] = med
            reg[f"{k}_treino_mediana"] = float(np.median([L[f"{k}_treino"] for L in S]))
            reg[f"{k}_teste_mediana"] = float(np.median([L[f"{k}_teste"] for L in S]))
            reg[f"{k}_pct_sementes_dentro_faixa_natural"] = dentro
            partes.append(f"{med:10.3f} {reg[f'{k}_treino_mediana']:7.3f} {reg[f'{k}_teste_mediana']:7.3f} "
                          f"{dentro:7.0f}%")
        print(f"{nome:28} | " + " |".join(f" {p}" for p in partes))
        resumo.append(reg)

    print("\n=== Diferenca pareada B - A (mesma semente e mesmo ganho) ===")
    print(f"{'configuracao':28} | {'metrica':11} {'mediana':>9} {'% de A':>7} {'melhoraram':>11} "
          f"{'p sinal':>8} {'p Wilcox.':>9}")
    for reg in resumo:
        if reg["metodo"] != "B":
            continue
        SA = sel("A", reg["ganho"], None)
        SB = sel("B", reg["ganho"], reg["rho"])
        for k, nome_m in metricas:
            for cj, lab in (("todos", "todos"), ("treino", "treino"), ("teste", "teste")):
                da = np.array([L[f"{k}_{cj}"] for L in SA])
                db = np.array([L[f"{k}_{cj}"] for L in SB])
                dif = db - da
                melh = int(np.sum(dif < 0))
                n_ = len(dif)
                try:
                    p_s = float(binomtest(melh, n_, 0.5).pvalue)
                except Exception:
                    p_s = float("nan")
                try:
                    p_w = float(wilcoxon(dif).pvalue) if np.any(dif != 0) else float("nan")
                except Exception:
                    p_w = float("nan")
                rel = float(np.median(dif) / np.median(da) * 100)
                reg[f"dD_{k}_{cj}_mediana"] = float(np.median(dif))
                reg[f"dD_{k}_{cj}_pct"] = rel
                reg[f"dD_{k}_{cj}_melhoraram"] = melh
                reg[f"dD_{k}_{cj}_p_sinal"] = p_s
                reg[f"dD_{k}_{cj}_p_wilcoxon"] = p_w
                if cj == "todos":
                    print(f"{reg['configuracao']:28} | {nome_m:11} {np.median(dif):+9.4f} {rel:+6.1f}% "
                          f"{melh:>6} de {n_:<3} {p_s:8.3f} {p_w:9.3f}")
    print("\n(Treino e teste: ver realismo_resumo.csv. Com 10 sementes, o menor p do teste do sinal e 0,002.)")

    cab_r = sorted({k for r in resumo for k in r.keys()})
    with open(Path(a.saida) / "realismo_resumo.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cab_r)
        w.writeheader()
        for r in resumo:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    with open(Path(a.saida) / "realismo.json", "w") as f:
        json.dump(dict(n=a.n, sementes=a.sementes, ganho_principal=a.ganho, rho_principal=a.rho,
                       referencia_real=ref, resumo=resumo), f, indent=2, default=float)

    # ------------------------------------------------------------------ figura
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    princ = [("A", a.ganho, None)] + [("B", a.ganho, r) for r in [a.rho] + list(a.rhos_sens)]
    princ.sort(key=lambda c: (c[0] == "B", c[2] or 0))
    nomes = [rotulo(c[0], c[1], c[2]).replace("B (rho = ", "ρ = ").replace(")", "") for c in princ]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for j, (k, nome_m) in enumerate(metricas):
        a0 = ax[0, j]
        a0.axhspan(ref[k]["loo_min"], ref[k]["loo_max"], color="0.88",
                   label="variabilidade natural (leave-one-out, mín–máx)")
        a0.axhline(ref[k]["loo_med"], c="0.5", lw=1)
        for i, c in enumerate(princ):
            v = [L[f"{k}_todos"] for L in sel(*c)]
            a0.plot([i] * len(v), v, "o", c=f"C{i}", alpha=0.6, ms=4)
            a0.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, c="k", lw=2)
        a0.set_xticks(range(len(princ)))
        a0.set_xticklabels(nomes, fontsize=8)
        a0.set(ylabel="D médio contra os recortes reais", title=f"{nome_m[0].upper()+nome_m[1:]}: D por semente")
        a0.legend(fontsize=7, loc="upper right")
        a1 = ax[1, j]
        SA = np.array([L[f"{k}_todos"] for L in sel("A", a.ganho, None)])
        for i, c in enumerate(princ[1:], start=1):
            dif = np.array([L[f"{k}_todos"] for L in sel(*c)]) - SA
            a1.plot([i] * len(dif), dif, "o", c=f"C{i}", alpha=0.6, ms=4)
            a1.plot([i - 0.25, i + 0.25], [np.median(dif)] * 2, c="k", lw=2)
        a1.axhline(0, c="k", lw=0.8)
        a1.set_xticks(range(1, len(princ)))
        a1.set_xticklabels(nomes[1:], fontsize=8)
        a1.set(ylabel="ΔD = D(B) − D(A), por semente (negativo = melhora)",
               title=f"{nome_m[0].upper()+nome_m[1:]}: diferença pareada")
    fig.tight_layout()
    fig.savefig(Path(a.saida) / "realismo.png", dpi=150)
    print("\nSalvo em", a.saida)


if __name__ == "__main__":
    main()
