"""
dct_frame.py
Transformada discreta del coseno (DCT) de un frame del video x.

  1. Lee un frame de x en gris.
  2. Arma la matriz de cosenos C y calcula la DCT 2D:  X = C_filas . x . C_columnas^T
  3. Cuenta cuantos coeficientes quedan casi en 0.
  4. Vuelve a la imagen quedandose solo con los coeficientes mas grandes.

Solo usa numpy, matplotlib y Pillow.
Va dentro de scripts/.   Uso:  python dct_frame.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # guardar figuras en archivo, sin abrir ventanas
import matplotlib.pyplot as plt
from PIL import Image

# ======================= Parametros (editar aqui) =======================
VIDEO = "pingpong_7"          # cualquier video del dataset
FRAME = 382                   # que frame de x se transforma
QUEDARSE = [10, 5, 1]         # porcentajes de coeficientes que se guardan al volver
# ========================================================================

PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHIVO = f"{PROYECTO}/data/nfs/{VIDEO}/240/{VIDEO}/{FRAME:05d}.jpg"
SALIDA = f"{PROYECTO}/results/dct/{VIDEO}"
if not os.path.exists(ARCHIVO):
    raise SystemExit(f"No encuentro {ARCHIVO}")


def matriz_dct(N):
    """Matriz de cosenos de N x N. La fila k es un coseno de frecuencia k:
       C[k, n] = a_k * cos(pi * (2n + 1) * k / (2N)),   a_0 = raiz(1/N),  a_k = raiz(2/N)"""
    n = np.arange(N)
    k = n[:, None]
    C = np.cos(np.pi * (2 * n + 1) * k / (2 * N))
    C[0] *= np.sqrt(1 / N)
    C[1:] *= np.sqrt(2 / N)
    return C


# ---------- 1. Un frame de x ----------
x = np.array(Image.open(ARCHIVO).convert("L"), dtype=np.float64)
alto, ancho = x.shape
os.makedirs(SALIDA, exist_ok=True)

# ---------- 2. DCT 2D ----------
# Primero se compara cada columna con los cosenos (C_filas), luego cada fila (C_columnas).
C_filas, C_columnas = matriz_dct(alto), matriz_dct(ancho)
X = C_filas @ x @ C_columnas.T

# La DCT se deshace exacto, porque C^T C = I (no se pierde nada, solo cambia la forma de escribir)
x_vuelta = C_filas.T @ X @ C_columnas
print(f"Frame {FRAME}: {alto} x {ancho} pixeles  ->  {alto} x {ancho} coeficientes")
print(f"Ida y vuelta sin quitar nada: diferencia maxima {np.abs(x_vuelta - x).max():.1e}")

# ---------- 3. Cuantos coeficientes son casi 0 ----------
magnitud = np.abs(X)
ordenados = np.sort(magnitud.flatten())[::-1]                 # del mas grande al mas chico
energia = np.cumsum(ordenados ** 2) / np.sum(ordenados ** 2)  # energia acumulada (0 a 1)
for objetivo in (0.99, 0.999):
    cuantos = np.searchsorted(energia, objetivo) + 1
    print(f"El {100 * objetivo:.1f}% de la energia esta en el {100 * cuantos / X.size:.2f}% de los coeficientes")

# ---------- 4. Volver a la imagen con pocos coeficientes ----------
reconstrucciones = []
for p in QUEDARSE:
    umbral = ordenados[int(X.size * p / 100) - 1]
    X_pocos = np.where(magnitud >= umbral, X, 0)              # los demas se ponen en 0
    x_pocos = C_filas.T @ X_pocos @ C_columnas                # DCT inversa
    error = np.abs(x_pocos - x).mean()
    reconstrucciones.append((p, x_pocos, error))
    print(f"Guardando el {p}% de los coeficientes: error promedio {error:.1f} (de 0 a 255)")

# ---------- Figura 1: el frame y su DCT, lado a lado ----------
fig, ejes = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [1.78, 1.78, 1]})
ejes[0].imshow(x, cmap="gray", vmin=0, vmax=255)
ejes[0].set_title(f"Frame {FRAME} de x")
dibujo = ejes[1].imshow(np.log10(1 + magnitud), cmap="magma")
ejes[1].set_title("Su DCT  (log10 de |coeficiente|)")
plt.colorbar(dibujo, ax=ejes[1], fraction=0.03)
ejes[2].imshow(np.log10(1 + magnitud[:40, :40]), cmap="magma", vmin=0, vmax=np.log10(1 + magnitud.max()))
ejes[2].set_title("Esquina superior izquierda\n(frecuencias bajas)")
for eje in ejes:
    eje.axis("off")
plt.tight_layout()
plt.savefig(f"{SALIDA}/frame_vs_dct.png", dpi=110)
plt.close(fig)

# ---------- Figura 2: la mayoria de los coeficientes son casi 0 ----------
fig, eje = plt.subplots(figsize=(8, 4))
eje.semilogy(np.linspace(0, 100, X.size), ordenados + 1e-3)
eje.set_xlabel("% de coeficientes (ordenados de mayor a menor)")
eje.set_ylabel("|coeficiente|")
eje.set_title("Pocos coeficientes grandes, la mayoria casi 0")
plt.tight_layout()
plt.savefig(f"{SALIDA}/coeficientes_ordenados.png", dpi=110)
plt.close(fig)

# ---------- Figura 3: la imagen con pocos coeficientes ----------
fig, ejes = plt.subplots(1, len(QUEDARSE) + 1, figsize=(4.2 * (len(QUEDARSE) + 1), 2.8))
ejes[0].imshow(x, cmap="gray", vmin=0, vmax=255)
ejes[0].set_title("Original (100%)")
for eje, (p, imagen, error) in zip(ejes[1:], reconstrucciones):
    eje.imshow(imagen, cmap="gray", vmin=0, vmax=255)
    eje.set_title(f"Con el {p}% de los coeficientes")
for eje in ejes:
    eje.axis("off")
plt.tight_layout()
plt.savefig(f"{SALIDA}/con_pocos_coeficientes.png", dpi=110)
plt.close(fig)

print("Resultados en:", SALIDA)
