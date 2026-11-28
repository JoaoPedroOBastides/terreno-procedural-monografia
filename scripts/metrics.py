"""Métricas de terreno: declividade (Horn), TRI (Riley) e distância KS.

Todas as funções recebem um mapa de altura 2D em metros e devolvem um mapa
das células INTERNAS (sem a borda de 1 célula): shape (N-2, N-2).

Rode `python scripts/metrics.py` para executar os testes analíticos.
"""
import numpy as np
from scipy.stats import ks_2samp

DX = 30.0  # espaçamento horizontal adotado (m), igual para reais e sintéticos


def slope_horn(z, dx=DX, dy=None):
    """Declividade em graus pelo método de Horn (1981), janela 3x3."""
    dy = dx if dy is None else dy
    z = np.asarray(z, dtype=np.float64)
    a, b, c = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
    d, f = z[1:-1, :-2], z[1:-1, 2:]
    g, h, i = z[2:, :-2], z[2:, 1:-1], z[2:, 2:]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8.0 * dx)
    dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8.0 * dy)
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy)))


def tri_riley(z):
    """TRI de Riley et al. (1999): raiz da soma dos quadrados das diferenças
    entre a célula e seus 8 vizinhos. Unidade: metros."""
    z = np.asarray(z, dtype=np.float64)
    H, W = z.shape
    e = z[1:-1, 1:-1]
    s = np.zeros_like(e)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            viz = z[1 + di:H - 1 + di, 1 + dj:W - 1 + dj]
            s += (viz - e) ** 2
    return np.sqrt(s)


def ks_distance(a, b):
    """Estatística D de Kolmogorov-Smirnov entre duas amostras (0 a 1).
    Usada como distância entre distribuições, não como teste de significância."""
    return float(ks_2samp(np.ravel(a), np.ravel(b)).statistic)


def _testes():
    # plano inclinado: z = 10 m por coluna, células de 30 m
    j = np.arange(41, dtype=float)
    z = np.tile(10.0 * j, (41, 1))
    esp = np.degrees(np.arctan(10.0 / 30.0))
    s = slope_horn(z, dx=30.0)
    assert s.shape == (39, 39)
    assert np.allclose(s, esp), (s.min(), s.max(), esp)
    # mesmo plano girado 90 graus: declividade igual
    assert np.allclose(slope_horn(z.T, dx=30.0), esp)
    # TRI do plano: 6 vizinhos com |dif| = 10 -> sqrt(6*100)
    assert np.allclose(tri_riley(z), np.sqrt(600.0))
    # terreno plano: declividade e TRI zero
    plano = np.full((20, 20), 123.0)
    assert np.allclose(slope_horn(plano), 0) and np.allclose(tri_riley(plano), 0)
    # um pico isolado de 100 m: TRI no pico = sqrt(8*100^2)
    pico = np.zeros((9, 9))
    pico[4, 4] = 100.0
    assert np.isclose(tri_riley(pico)[3, 3], np.sqrt(8) * 100.0)
    # KS: amostras iguais -> 0; totalmente separadas -> 1
    x = np.linspace(0, 1, 1000)
    assert ks_distance(x, x) == 0.0
    assert ks_distance(x, x + 10) == 1.0
    print("Todos os testes analíticos passaram.")


if __name__ == "__main__":
    _testes()
