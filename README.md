# Geração procedural de terreno: fBm de Perlin vs. fBm + erosão hidráulica

Código da monografia de João Bastides.

## Ambiente
Python X.Y, NumPy X, Numba X, SciPy X, Matplotlib X (ver requirements.txt).

## Reprodução (PowerShell, na raiz, com o ambiente virtual ativado)
    pip install -r requirements.txt
    python scripts\perlin.py
    python scripts\erosion.py
    python scripts\metrics.py
    python scripts\sens_fbm.py
    python scripts\bench.py
    python scripts\realismo.py

## Dados
Recortes do SRTM em data\recortes\recorte_*.npy (alturas em metros, malha de 30 m).
