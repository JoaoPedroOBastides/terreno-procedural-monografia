"""erosion.py - Metodo B (parte 2): erosao hidraulica por particulas (gotas).

Segue a formulacao de Beyer (2015), na versao popularizada pelo Erodr: cada gota
nasce em posicao aleatoria, desce o terreno com inercia, carrega sedimento ate a
capacidade, e deposita ou erode. Implementacao propria, NumPy + Numba, sem
paralelismo.

Unidades: alturas em METROS, posicao em celulas, `dx` = espacamento da malha
em metros (30 m). O gradiente e a declividade sao fisicos (m/m), de modo que os
parametros do Erodr (adimensionais) se aplicam a um terreno com escala real.
Os padroes abaixo sao os do Erodr; os adotados no trabalho saem do piloto.
"""
import numpy as np
from numba import njit

PADROES = dict(
    inercia=0.1, capacidade=10.0, evaporacao=0.1, erosao=0.1,
    deposicao=1.0, gravidade=4.0, declive_min=0.0001, raio=2, vida=30,
)


def _pincel(raio):
    """Deslocamentos e pesos (decaimento linear com a distancia) do raio de erosao."""
    off, w = [], []
    for dy in range(-raio, raio + 1):
        for dx_ in range(-raio, raio + 1):
            d = np.hypot(dx_, dy)
            if d < raio:
                off.append((dy, dx_))
                w.append(raio - d)
    return np.array(off, dtype=np.int64), np.array(w, dtype=np.float64)


@njit(cache=True)
def _erodir(h, n_gotas, seed, dx, inercia, capacidade, evaporacao, erosao,
            deposicao, gravidade, declive_min, vida, off, pesos):
    np.random.seed(seed)
    n = h.shape[0]
    removido = 0.0
    depositado = 0.0
    for _ in range(n_gotas):
        px = np.random.uniform(0.0, n - 1.001)
        py = np.random.uniform(0.0, n - 1.001)
        dirx = 0.0
        diry = 0.0
        vel = 1.0
        agua = 1.0
        sed = 0.0
        for _p in range(vida):
            ix = int(px)
            iy = int(py)
            fx = px - ix
            fy = py - iy
            h00 = h[iy, ix]
            h10 = h[iy, ix + 1]
            h01 = h[iy + 1, ix]
            h11 = h[iy + 1, ix + 1]
            h_atual = h00 * (1 - fx) * (1 - fy) + h10 * fx * (1 - fy) \
                + h01 * (1 - fx) * fy + h11 * fx * fy
            gx = ((h10 - h00) * (1 - fy) + (h11 - h01) * fy) / dx
            gy = ((h01 - h00) * (1 - fx) + (h11 - h10) * fx) / dx
            # direcao com inercia (desce o gradiente)
            dirx = dirx * inercia - gx * (1 - inercia)
            diry = diry * inercia - gy * (1 - inercia)
            norma = np.sqrt(dirx * dirx + diry * diry)
            if norma < 1e-12:
                ang = np.random.uniform(0.0, 2 * np.pi)
                dirx = np.cos(ang)
                diry = np.sin(ang)
            else:
                dirx /= norma
                diry /= norma
            nx = px + dirx
            ny = py + diry
            if nx < 0.0 or nx >= n - 1.001 or ny < 0.0 or ny >= n - 1.001:
                break
            jx = int(nx)
            jy = int(ny)
            gx2 = nx - jx
            gy2 = ny - jy
            h_novo = h[jy, jx] * (1 - gx2) * (1 - gy2) + h[jy, jx + 1] * gx2 * (1 - gy2) \
                + h[jy + 1, jx] * (1 - gx2) * gy2 + h[jy + 1, jx + 1] * gx2 * gy2
            dh = h_novo - h_atual            # metros; negativo = descendo
            cap = max(-dh / dx, declive_min) * vel * agua * capacidade
            if sed > cap or dh > 0.0:
                if dh > 0.0:
                    qtd = min(dh, sed)       # sobe: preenche ate o nivel do novo ponto
                else:
                    qtd = (sed - cap) * deposicao
                sed -= qtd
                depositado += qtd
                h[iy, ix] += qtd * (1 - fx) * (1 - fy)
                h[iy, ix + 1] += qtd * fx * (1 - fy)
                h[iy + 1, ix] += qtd * (1 - fx) * fy
                h[iy + 1, ix + 1] += qtd * fx * fy
            else:
                qtd = min((cap - sed) * erosao, -dh)
                # pincel centrado na celula mais proxima; pesos renormalizados na borda
                cx = int(px + 0.5)
                cy = int(py + 0.5)
                soma = 0.0
                for k in range(off.shape[0]):
                    yy = cy + off[k, 0]
                    xx = cx + off[k, 1]
                    if 0 <= yy < n and 0 <= xx < n:
                        soma += pesos[k]
                for k in range(off.shape[0]):
                    yy = cy + off[k, 0]
                    xx = cx + off[k, 1]
                    if 0 <= yy < n and 0 <= xx < n:
                        h[yy, xx] -= qtd * pesos[k] / soma
                sed += qtd
                removido += qtd
            vel = np.sqrt(max(vel * vel - dh / dx * gravidade, 0.0))
            agua *= (1 - evaporacao)
            px = nx
            py = ny
    return removido, depositado


def erodir(z, n_gotas, seed, dx=30.0, **kw):
    """Aplica erosao por gotas a uma copia de `z` (metros). Retorna (z_erodido, info)."""
    p = {**PADROES, **kw}
    off, pesos = _pincel(int(p["raio"]))
    h = np.ascontiguousarray(z, dtype=np.float64).copy()
    rem, dep = _erodir(h, int(n_gotas), int(seed), float(dx), p["inercia"],
                       p["capacidade"], p["evaporacao"], p["erosao"],
                       p["deposicao"], p["gravidade"], p["declive_min"],
                       int(p["vida"]), off, pesos)
    return h, dict(removido_m=rem, depositado_m=dep)


def gotas_por_rho(n, rho):
    """Numero de gotas G = rho * N^2 (rho = gotas por celula, constante entre resolucoes)."""
    return int(round(rho * n * n))


def _testes():
    from perlin import fbm_metros
    z = fbm_metros(129, 3)
    a, ia = erodir(z, 5000, 7)
    b, _ = erodir(z, 5000, 7)
    assert np.array_equal(a, b), "mesma semente deve dar o mesmo resultado"
    assert np.isfinite(a).all()
    assert not np.array_equal(a, z) and z.min() == 0.0, "entrada nao deve ser alterada"
    # conservacao de massa: variacao total = -(removido - depositado) (sedimento em
    # transito que sai do mapa ou fica na gota ao fim da vida nao e devolvido)
    var = a.sum() - z.sum()
    esperado = -(ia["removido_m"] - ia["depositado_m"])
    assert abs(var - esperado) < 1e-6 * z.sum(), (var, esperado)
    # plano inclinado: a erosao nao deve gerar NaN nem inverter a inclinacao media
    rampa = np.tile(np.linspace(0, 400, 129), (129, 1))
    r, _ = erodir(rampa, 3000, 1)
    assert np.isfinite(r).all() and r[:, -1].mean() > r[:, 0].mean()
    # terreno plano: nada acontece
    plano = np.full((65, 65), 100.0)
    p, ip = erodir(plano, 500, 1)
    assert np.array_equal(p, plano) or abs(p.sum() - plano.sum()) < 1e-6
    print("erosion.py: testes OK")


if __name__ == "__main__":
    _testes()
