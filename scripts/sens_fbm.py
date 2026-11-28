"""sens_fbm.py - Calibracao e sensibilidade do fBm (metodo A) contra recortes reais.

Varre o ganho (persistencia) e duas configuracoes de frequencia base/oitavas que
respeitam Nyquist em 129x129 (assim o mesmo gerador serve ao teste de tempo e ao
de realismo). Os recortes reais sao divididos:
    TREINO  = indices pares  (recorte_00, 02, ...)  -> escolhe a configuracao
    TESTE   = indices impares (recorte_01, 03, ...) -> confere se vale fora do treino
Sementes de calibracao: 3000+ (distintas das de piloto 1000+, diagnostico 2000+
e finais 0-9).

So o fBm (metodo A) e calibrado aqui; a erosao nao entra.

Uso (raiz do projeto, ambiente ativado):
    python scripts\\sens_fbm.py
    python scripts\\sens_fbm.py --sementes 5 --ganhos 0.5 0.55 0.6 0.65 0.7
Saidas: results/sens_fbm.csv, results/sens_fbm.json, results/sens_fbm.png
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perlin import fbm_metros                          # noqa: E402
from metrics import slope_horn, tri_riley, ks_distance  # noqa: E402

SEMENTE_BASE = 3000
# (frequencia base, oitavas): ambas satisfazem base * 2^(oitavas-1) <= 129/2
CONFIGS = [(4, 5), (2, 6)]
PERC = [50, 90, 99]


def carregar(dados):
    arqs = sorted(Path(dados).glob("recorte_*.npy"))
    if len(arqs) < 4:
        sys.exit("Sao necessarios pelo menos 4 recortes (treino e teste).")
    reais = []
    for f in arqs:
        z = np.load(f).astype(np.float64)
        reais.append((slope_horn(z).ravel(), tri_riley(z).ravel()))
    return reais


def d_medio(s, t, grupo):
    ds = np.mean([ks_distance(s, r[0]) for r in grupo])
    dt = np.mean([ks_distance(t, r[1]) for r in grupo])
    return ds, dt


def tempo_129(freq, oit, ganho, reps=7):
    fbm_metros(129, 0, freq_base=freq, oitavas=oit, ganho=ganho)   # aquecimento
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fbm_metros(129, 0, freq_base=freq, oitavas=oit, ganho=ganho)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=513)
    ap.add_argument("--sementes", type=int, default=5)
    ap.add_argument("--ganhos", type=float, nargs="+",
                    default=[0.5, 0.55, 0.6, 0.65, 0.7])
    ap.add_argument("--dados", default="data/recortes")
    ap.add_argument("--saida", default="results")
    a = ap.parse_args()

    reais = carregar(a.dados)
    treino = reais[0::2]
    teste = reais[1::2]
    print(f"{len(reais)} recortes: {len(treino)} treino (pares), {len(teste)} teste (impares).")

    # referencia: D entre recortes de treino e de teste (variabilidade natural cruzada)
    cruz_s = [ks_distance(x[0], y[0]) for x in treino for y in teste]
    cruz_t = [ks_distance(x[1], y[1]) for x in treino for y in teste]
    print(f"Referencia real treino x teste: mediana D_decl={np.median(cruz_s):.3f} "
          f"D_TRI={np.median(cruz_t):.3f}\n")

    # percentis reais (mediana entre recortes) para comparacao
    preal = {m: np.median([np.percentile(r[i], PERC) for r in reais], axis=0)
             for i, m in enumerate(("decl", "tri"))}

    linhas = []
    resultados = []
    for (freq, oit) in CONFIGS:
        for g in a.ganhos:
            t129 = tempo_129(freq, oit, g)
            dtr, dte, perc_s, perc_t = [], [], [], []
            for k in range(a.sementes):
                z = fbm_metros(a.n, SEMENTE_BASE + k, freq_base=freq, oitavas=oit, ganho=g)
                s, t = slope_horn(z).ravel(), tri_riley(z).ravel()
                dtr.append(d_medio(s, t, treino))
                dte.append(d_medio(s, t, teste))
                perc_s.append(np.percentile(s, PERC))
                perc_t.append(np.percentile(t, PERC))
            dtr = np.median(dtr, axis=0)
            dte = np.median(dte, axis=0)
            ps = np.mean(perc_s, axis=0)
            pt = np.mean(perc_t, axis=0)
            r = dict(freq=freq, oit=oit, ganho=g, t129=t129,
                     tr_decl=float(dtr[0]), tr_tri=float(dtr[1]),
                     te_decl=float(dte[0]), te_tri=float(dte[1]),
                     perc_decl=ps.tolist(), perc_tri=pt.tolist())
            r["tr_medio"] = (r["tr_decl"] + r["tr_tri"]) / 2
            resultados.append(r)
            linhas.append([freq, oit, g, round(t129 * 1000, 2), round(r["tr_decl"], 4),
                           round(r["tr_tri"], 4), round(r["te_decl"], 4),
                           round(r["te_tri"], 4)] + [round(x, 2) for x in ps]
                          + [round(x, 2) for x in pt])
            print(f"base={freq} oit={oit} ganho={g:<4}  "
                  f"treino D_decl={r['tr_decl']:.3f} D_TRI={r['tr_tri']:.3f} | "
                  f"teste D_decl={r['te_decl']:.3f} D_TRI={r['te_tri']:.3f} | "
                  f"fBm 129²: {t129 * 1000:.1f} ms")

    melhor = min(resultados, key=lambda r: r["tr_medio"])
    print("\n=== Percentis (p50, p90, p99), media entre sementes ===")
    print(f"{'real (mediana)':28} decl {np.round(preal['decl'], 1)}  TRI {np.round(preal['tri'], 1)}")
    for r in resultados:
        marca = "  <-- melhor no treino" if r is melhor else ""
        print(f"base={r['freq']} oit={r['oit']} ganho={r['ganho']:<4}      "
              f"decl {np.round(r['perc_decl'], 1)}  TRI {np.round(r['perc_tri'], 1)}{marca}")
    print(f"\nMelhor no TREINO: base={melhor['freq']}, oitavas={melhor['oit']}, "
          f"ganho={melhor['ganho']}")
    print(f"  treino: D_decl={melhor['tr_decl']:.3f} D_TRI={melhor['tr_tri']:.3f}")
    print(f"  teste : D_decl={melhor['te_decl']:.3f} D_TRI={melhor['te_tri']:.3f}")
    print("Se o D no teste for parecido com o do treino, a escolha vale fora do treino.")

    Path(a.saida).mkdir(exist_ok=True)
    with open(Path(a.saida) / "sens_fbm.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["freq_base", "oitavas", "ganho", "t_fbm_129_ms", "treino_D_decl",
                    "treino_D_TRI", "teste_D_decl", "teste_D_TRI"]
                   + [f"decl_p{p}" for p in PERC] + [f"TRI_p{p}" for p in PERC])
        w.writerows(linhas)
    with open(Path(a.saida) / "sens_fbm.json", "w") as f:
        json.dump(dict(n=a.n, sementes=a.sementes, melhor=melhor, resultados=resultados,
                       real_percentis={k: v.tolist() for k, v in preal.items()},
                       ref_treino_x_teste=dict(decl=float(np.median(cruz_s)),
                                               tri=float(np.median(cruz_t)))),
                  f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for j, (met, rot) in enumerate((("decl", "declividade"), ("tri", "TRI"))):
        for i, (freq, oit) in enumerate(CONFIGS):
            rs = [r for r in resultados if r["freq"] == freq and r["oit"] == oit]
            g = [r["ganho"] for r in rs]
            ax[j].plot(g, [r[f"tr_{met}"] for r in rs], "o-", c=f"C{i}",
                       label=f"base {freq}, {oit} oit. (treino)")
            ax[j].plot(g, [r[f"te_{met}"] for r in rs], "s--", c=f"C{i}", alpha=0.6,
                       label=f"base {freq}, {oit} oit. (teste)")
        ax[j].set(xlabel="ganho (persistência)", ylabel="D médio vs. recortes reais",
                  title=f"Calibração do fBm: {rot}")
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(a.saida) / "sens_fbm.png", dpi=150)
    print("Salvo em", a.saida)


if __name__ == "__main__":
    main()
