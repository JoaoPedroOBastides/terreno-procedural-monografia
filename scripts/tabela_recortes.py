"""tabela_recortes.py - Tabela dos recortes reais: amplitude, declividade mediana e TRI mediano.

Le data/recortes/recorte_*.npy e calcula, para cada recorte, o minimo, o maximo e a amplitude de
relevo (m), a mediana da declividade (Horn, graus), a mediana do TRI (Riley, m) e a fracao de
celulas internas com declividade exatamente zero. As metricas usam as celulas internas (N-2)^2,
como no restante do trabalho.

Uso (raiz do projeto, ambiente ativado):
    python scripts\\tabela_recortes.py
Saidas: results/tabela_recortes.csv e a tabela impressa no terminal.
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import slope_horn, tri_riley  # noqa: E402


def main(dados="data/recortes", saida="results"):
    arqs = sorted(Path(dados).glob("recorte_*.npy"))
    if not arqs:
        sys.exit(f"Nenhum recorte em {dados}.")
    linhas = []
    for f in arqs:
        z = np.load(f).astype(np.float64)
        s, t = slope_horn(z), tri_riley(z)
        linhas.append(dict(recorte=f.stem.replace("recorte_", ""), min_m=float(z.min()),
                           max_m=float(z.max()), relevo_m=float(z.max() - z.min()),
                           declividade_mediana_graus=float(np.median(s)),
                           tri_mediano_m=float(np.median(t)),
                           frac_declividade_zero=float(np.mean(s == 0))))
    Path(saida).mkdir(exist_ok=True)
    cab = list(linhas[0].keys())
    with open(Path(saida) / "tabela_recortes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cab)
        w.writeheader()
        for L in linhas:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in L.items()})

    print(f"{'recorte':8} {'min':>7} {'max':>7} {'relevo':>7} {'decl.med.':>10} {'TRI med.':>9} {'% decl.=0':>10}")
    for L in linhas:
        print(f"{L['recorte']:8} {L['min_m']:7.0f} {L['max_m']:7.0f} {L['relevo_m']:7.0f} "
              f"{L['declividade_mediana_graus']:10.1f} {L['tri_mediano_m']:9.1f} "
              f"{L['frac_declividade_zero'] * 100:10.2f}")
    print("\nSalvo em", Path(saida) / "tabela_recortes.csv")


if __name__ == "__main__":
    main()
