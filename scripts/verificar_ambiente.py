"""Verifica se o ambiente do projeto de geração procedural de terrenos está pronto.

Uso:  python verificar_ambiente.py [caminho/para/tile.hgt]
O argumento é opcional; se for passado, o script também testa a leitura do SRTM.
"""
import platform
import sys
import time


def ok(msg):
    print(f"[ok]   {msg}")


def falha(msg):
    print(f"[ERRO] {msg}")


def main():
    print(f"Python  : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    print(f"CPU     : {platform.processor() or 'n/d'}")
    problemas = 0

    try:
        import numpy as np
        ok(f"numpy {np.__version__}")
    except ImportError:
        falha("numpy não instalado")
        return 1

    try:
        import numba
        from numba import njit
        ok(f"numba {numba.__version__}")
    except ImportError:
        falha("numba não instalado")
        problemas += 1
    else:
        @njit(cache=False)
        def soma(n):
            t = 0.0
            for i in range(n):
                t += i * 0.5
            return t

        t0 = time.perf_counter()
        soma(10)
        t_compila = time.perf_counter() - t0
        t0 = time.perf_counter()
        r = soma(10_000_000)
        t_roda = time.perf_counter() - t0
        if abs(r - 0.5 * (10_000_000 * (10_000_000 - 1) / 2)) < 1e-3 * r:
            ok(f"numba compila e executa (1ª chamada {t_compila*1e3:.0f} ms, "
               f"2ª chamada {t_roda*1e3:.1f} ms)")
        else:
            falha("numba retornou resultado inesperado")
            problemas += 1

    try:
        import scipy
        from scipy.stats import ks_2samp
        rng = np.random.default_rng(0)
        d = ks_2samp(rng.normal(size=5000), rng.normal(size=5000)).statistic
        ok(f"scipy {scipy.__version__} (ks_2samp D={d:.3f} para amostras iguais)")
    except ImportError:
        falha("scipy não instalado")
        problemas += 1

    try:
        import matplotlib
        ok(f"matplotlib {matplotlib.__version__}")
    except ImportError:
        falha("matplotlib não instalado")
        problemas += 1

    try:
        import rasterio
        ok(f"rasterio {rasterio.__version__} (GDAL {rasterio.__gdal_version__})")
    except ImportError:
        falha("rasterio não instalado")
        problemas += 1
    else:
        if len(sys.argv) > 1:
            caminho = sys.argv[1]
            try:
                with rasterio.open(caminho) as src:
                    a = src.read(1)
                ok(f"SRTM lido: {a.shape}, min={a.min()} m, max={a.max()} m, "
                   f"dtype={a.dtype}")
                if a.shape != (3601, 3601):
                    print("[aviso] esperado 3601x3601 para SRTM de 1 arco-segundo")
                if (a == -32768).any():
                    print("[aviso] o tile contém vazios (-32768)")
            except Exception as e:
                falha(f"não foi possível ler {caminho}: {e}")
                problemas += 1

    print()
    print("Ambiente pronto." if problemas == 0 else f"{problemas} problema(s) encontrado(s).")
    return 1 if problemas else 0


if __name__ == "__main__":
    sys.exit(main())
