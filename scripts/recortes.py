"""Gera recortes de relevo real a partir de um tile SRTM de 1 arco-segundo.

Uso (dentro da pasta do projeto, com o ambiente ativo):
    python scripts/recortes.py
    python scripts/recortes.py --min-relief 0          # só para ver a distribuição
    python scripts/recortes.py --min-relief 400 --n 8

Saídas:
    data/recortes/recorte_XX.npy   mapas em metros (float32, 513x513)
    data/recortes/resumo.csv       uma linha por janela candidata, com o motivo
    data/recortes/resumo.json      parâmetros usados e amplitude mediana dos aceitos
    data/recortes/visao_geral.png  mapa do tile com as janelas aceitas/rejeitadas
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import maximum_filter, minimum_filter

VAZIO = -32768  # valor de "sem dado" no SRTM


def avaliar_janela(w, min_relief, max_flat):
    """Devolve (motivo_de_rejeicao | None, estatisticas)."""
    vazios = int((w == VAZIO).sum())
    estat = {"min": float(w.min()), "max": float(w.max())}
    estat["relevo"] = estat["max"] - estat["min"]

    # fração de células cuja vizinhança 3x3 é perfeitamente constante
    # (corpos d'água aparecem como platôs planos no SRTM)
    wf = w.astype(np.int32)
    plano = (maximum_filter(wf, size=3) == minimum_filter(wf, size=3)).mean()
    estat["frac_plana"] = float(plano)

    if vazios > 0:
        return "vazios", estat
    if (w <= 0).any():
        return "oceano", estat
    if plano > max_flat:
        return "agua_plana", estat
    if estat["relevo"] < min_relief:
        return "pouco_relevo", estat
    return None, estat


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tile", default="data/srtm/S24W047.hgt")
    p.add_argument("--out", default="data/recortes")
    p.add_argument("--size", type=int, default=513, help="lado do recorte (amostras)")
    p.add_argument("--n", type=int, default=10, help="máximo de recortes a salvar")
    p.add_argument("--min-relief", type=float, default=300.0,
                   help="amplitude mínima (máx - mín) em metros")
    p.add_argument("--max-flat", type=float, default=0.05,
                   help="fração máxima de células em platô perfeitamente plano")
    p.add_argument("--seed", type=int, default=42,
                   help="semente da escolha entre as janelas válidas")
    args = p.parse_args()

    tile = Path(args.tile)
    out = Path(args.out)
    if not tile.exists():
        sys.exit(f"Tile não encontrado: {tile}")
    out.mkdir(parents=True, exist_ok=True)
    # remove recortes de rodadas anteriores, para não sobrarem arquivos antigos
    antigos = sorted(out.glob("recorte_*.npy"))
    for f in antigos:
        f.unlink()
    if antigos:
        print(f"Removidos {len(antigos)} recortes da rodada anterior em {out}/")

    with rasterio.open(tile) as src:
        dem = src.read(1)
    H, W = dem.shape
    s = args.size
    nlin, ncol = H // s, W // s
    print(f"Tile {tile.name}: {H}x{W}. Grade de janelas {s}x{s} sem sobreposição: "
          f"{nlin}x{ncol} = {nlin * ncol} candidatas.")

    linhas = []
    for i in range(nlin):
        for j in range(ncol):
            r0, c0 = i * s, j * s
            w = dem[r0:r0 + s, c0:c0 + s]
            motivo, est = avaliar_janela(w, args.min_relief, args.max_flat)
            linhas.append({"i": i, "j": j, "linha0": r0, "col0": c0,
                           "motivo": motivo or "valida", **est})

    validas = [l for l in linhas if l["motivo"] == "valida"]
    base = np.array([l["frac_plana"] for l in linhas
                     if l["motivo"] not in ("vazios", "oceano")])
    if base.size:
        print(f"\nFração plana (janelas sem vazios/oceano): mediana "
              f"{np.median(base):.3f} | máx {base.max():.3f} | limite --max-flat "
              f"{args.max_flat}")
        print("  Se a mediana estiver perto do limite, o limite está pegando "
              "terreno suave, não água: aumente --max-flat.")
    print("\nMotivos de rejeição:")
    for m in ("vazios", "oceano", "agua_plana", "pouco_relevo"):
        print(f"  {m:13s}: {sum(l['motivo'] == m for l in linhas)}")
    print(f"  {'validas':13s}: {len(validas)}")

    if not validas:
        print("\nNenhuma janela válida. Tente --min-relief menor (veja resumo.csv).")
    else:
        rel = np.array([l["relevo"] for l in validas])
        print(f"\nRelevo das válidas (m): mín {rel.min():.0f} | mediana "
              f"{np.median(rel):.0f} | máx {rel.max():.0f}")

    # escolha reprodutível entre as válidas
    rng = np.random.default_rng(args.seed)
    k = min(args.n, len(validas))
    escolhidas = sorted(rng.choice(len(validas), size=k, replace=False)) if k else []
    aceitas = [validas[x] for x in escolhidas]
    for n_, l in enumerate(aceitas):
        l["motivo"] = "aceita"
        l["arquivo"] = f"recorte_{n_:02d}.npy"
        w = dem[l["linha0"]:l["linha0"] + s, l["col0"]:l["col0"] + s]
        np.save(out / l["arquivo"], w.astype(np.float32))

    campos = ["i", "j", "linha0", "col0", "motivo", "min", "max", "relevo",
              "frac_plana", "arquivo"]
    with open(out / "resumo.csv", "w", newline="", encoding="utf-8") as f:
        cw = csv.DictWriter(f, fieldnames=campos)
        cw.writeheader()
        for l in linhas:
            cw.writerow({c: l.get(c, "") for c in campos})

    mediana = float(np.median([l["relevo"] for l in aceitas])) if aceitas else None
    with open(out / "resumo.json", "w", encoding="utf-8") as f:
        json.dump({"tile": tile.name, "tamanho": s, "n_aceitas": len(aceitas),
                   "min_relief": args.min_relief, "max_flat": args.max_flat,
                   "seed": args.seed, "relevo_mediano_aceitas_m": mediana},
                  f, indent=2, ensure_ascii=False)

    # figura de conferência
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(9, 9))
    vis = np.where(dem == VAZIO, np.nan, dem).astype(float)
    ax.imshow(vis, cmap="terrain", interpolation="nearest")
    cores = {"aceita": "lime", "valida": "yellow", "vazios": "magenta",
             "oceano": "cyan", "agua_plana": "blue", "pouco_relevo": "white"}
    for l in linhas:
        ax.add_patch(Rectangle((l["col0"], l["linha0"]), s, s, fill=False,
                               edgecolor=cores[l["motivo"]], lw=1.5))
        ax.text(l["col0"] + 8, l["linha0"] + 40, l["motivo"][:6],
                color=cores[l["motivo"]], fontsize=7)
    ax.set_title(f"{tile.name}: verde = aceita, amarelo = válida não sorteada, "
                 f"demais = rejeitadas")
    fig.tight_layout()
    fig.savefig(out / "visao_geral.png", dpi=110)

    print(f"\nSalvos {len(aceitas)} recortes em {out}/")
    if mediana is not None:
        print(f"Relevo mediano dos aceitos: {mediana:.0f} m  "
              f"(será a amplitude dos mapas sintéticos)")
    print("Confira visao_geral.png antes de seguir.")


if __name__ == "__main__":
    main()
