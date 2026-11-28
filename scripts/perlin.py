"""perlin.py - Metodo A: ruido de Perlin (gradiente, 2D) com soma fBm.

Implementacao propria em NumPy + Numba, sem paralelismo e sem bibliotecas de ruido.

Convencao: a primeira oitava tem `freq_base` celulas de reticulado ao longo do
mapa; cada oitava seguinte multiplica a frequencia por `lacunaridade` (2) e a
amplitude por `ganho` (0.5). Assim o numero de oitavas k e fixo e o custo
cresce com N^2 * k. O ganho padrao (0.6) vem da calibracao em sens_fbm.py.

Criterio de Nyquist: a oitava mais fina tem freq_base * lacunaridade^(k-1)
celulas de reticulado ao longo do mapa e precisa de pelo menos 2 amostras por
celula, isto e, freq_base * lac^(k-1) <= N/2. Com freq_base=4 e k=5 isso vale
ate N=129 (4*16 = 64 <= 64.5).
"""
import numpy as np
from numba import njit

# 8 direcoes unitarias para os gradientes
_G = np.array([[1, 0], [-1, 0], [0, 1], [0, -1],
               [0.70710678, 0.70710678], [-0.70710678, 0.70710678],
               [0.70710678, -0.70710678], [-0.70710678, -0.70710678]])


def tabela_permutacao(seed):
    """Tabela de permutacao 0..255 (duplicada) determinada pela semente."""
    p = np.random.default_rng(seed).permutation(256).astype(np.int64)
    return np.concatenate([p, p])


@njit(cache=True, fastmath=False)
def _perlin_camada(out, perm, g, freq, amp, n):
    """Soma amp * Perlin(x*freq, y*freq) em `out` (n x n), sem alocar nada."""
    escala = freq / n
    for i in range(n):
        y = i * escala
        iy = int(np.floor(y))
        fy = y - iy
        v = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
        iy &= 255
        for j in range(n):
            x = j * escala
            ix = int(np.floor(x))
            fx = x - ix
            u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
            ix &= 255
            aa = perm[perm[ix] + iy] & 7
            ba = perm[perm[ix + 1] + iy] & 7
            ab = perm[perm[ix] + iy + 1] & 7
            bb = perm[perm[ix + 1] + iy + 1] & 7
            n00 = g[aa, 0] * fx + g[aa, 1] * fy
            n10 = g[ba, 0] * (fx - 1.0) + g[ba, 1] * fy
            n01 = g[ab, 0] * fx + g[ab, 1] * (fy - 1.0)
            n11 = g[bb, 0] * (fx - 1.0) + g[bb, 1] * (fy - 1.0)
            a = n00 + u * (n10 - n00)
            b = n01 + u * (n11 - n01)
            out[i, j] += amp * (a + v * (b - a))


@njit(cache=True)
def _fbm(n, perm, g, freq_base, oitavas, lac, ganho):
    out = np.zeros((n, n))
    freq = freq_base
    amp = 1.0
    for _ in range(oitavas):
        _perlin_camada(out, perm, g, freq, amp, n)
        freq *= lac
        amp *= ganho
    return out


# Ganho calibrado contra recortes reais de TREINO (sens_fbm.py): 0.6 (H = -log2(0.6) ~ 0.74).
# O valor convencional 0.5 (H = 1) gera um terreno liso demais frente ao SRTM do planalto.
GANHO_PADRAO = 0.6


def fbm(n, seed, freq_base=4.0, oitavas=5, lacunaridade=2.0, ganho=GANHO_PADRAO):
    """Mapa fBm n x n (float64), normalizado para [0, 1]."""
    perm = tabela_permutacao(seed)
    z = _fbm(n, perm, _G, float(freq_base), int(oitavas),
             float(lacunaridade), float(ganho))
    zmin, zmax = z.min(), z.max()
    return (z - zmin) / (zmax - zmin)


def fbm_metros(n, seed, amplitude=449.0, **kw):
    """fBm normalizado e escalado para `amplitude` metros (min=0, max=amplitude)."""
    return fbm(n, seed, **kw) * amplitude


def _testes():
    # determinismo e dependencia da semente
    a, b = fbm(129, 1), fbm(129, 1)
    assert np.array_equal(a, b), "mesma semente deve dar o mesmo mapa"
    assert not np.array_equal(a, fbm(129, 2)), "sementes diferentes devem diferir"
    assert a.min() == 0.0 and a.max() == 1.0 and np.isfinite(a).all()
    # Perlin vale 0 nos pontos do reticulado: oitava unica, freq inteira
    perm = tabela_permutacao(0)
    z = _fbm(64, perm, _G, 4.0, 1, 2.0, 0.5)
    assert abs(z[0, 0]) < 1e-12 and abs(z[16, 16]) < 1e-12, "Perlin deve ser 0 no reticulado"
    # criterio de Nyquist usado nos padroes
    assert 4 * 2 ** (5 - 1) <= 129 / 2 + 0.5
    # continuidade: sem saltos entre amostras vizinhas numa oitava unica
    z = _fbm(513, perm, _G, 4.0, 1, 2.0, 0.5)
    assert np.abs(np.diff(z, axis=1)).max() < 0.1
    print("perlin.py: testes OK")


if __name__ == "__main__":
    _testes()
