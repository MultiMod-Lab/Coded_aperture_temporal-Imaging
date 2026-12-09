"""
cacti_y.py
Calcula la medicion de CACTI (en el paper se llama g; aqui la llamamos y)
para cualquier video del dataset NfS, siguiendo el paper de Llull et al. (2013):

  Ec. 7:  T_k = Rand(sqrt(N), sqrt(N), s_k)
          Un solo patron aleatorio de 0 y 1 (mitad y mitad), corrido s_k pixeles hacia abajo.
  Ec. 8:  s_k = C * Tri[k / 2*Dt]
          Onda triangular: en una foto la mascara baja C pixeles y en la siguiente sube C.
  Ec. 9:  N_F = C / d
          Con d = 1 (avanza 1 pixel por frame), C = N_F.
  Ec. 3:  g_ij = sum_k T_ijk * f_ijk + n_ij
          Cada pixel suma sus N_F frames, cada uno multiplicado por su 0 o 1, mas ruido.

Uso:  python cacti_y.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # guardar figuras en archivo, sin abrir ventanas
import matplotlib.pyplot as plt
from PIL import Image

# ======================= Parametros (editar aqui) =======================
VIDEO = "pingpong_7"                           # cualquier carpeta del dataset
INICIO = 1                                     # primer frame que se usa
N_F = 20                                       # frames por foto
d = 1                                          # pixeles que avanza la mascara por frame
NUM_FOTOS = 3                                  # cuantas fotos y se calculan (1 o mas)
RUIDO = 0.0                                    # ruido n (desviacion estandar; 0 = sin ruido)
# ========================================================================

PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # carpeta del repositorio
DATASET = f"{PROYECTO}/data/nfs"                 # carpeta del dataset
SALIDA = f"{PROYECTO}/results/cacti_y/{VIDEO}"   # carpeta donde se guardan los resultados
CARPETA = f"{DATASET}/{VIDEO}/240/{VIDEO}"     # se usa la version de 240 FPS
C = N_F * d                                    # Ec. 9: recorrido de la mascara en una foto


def leer_frame(numero):
    """Frame f_k en escala de grises (la camara del paper es en blanco y negro)."""
    imagen = Image.open(f"{CARPETA}/{numero:05d}.jpg").convert("L")
    return np.array(imagen, dtype=np.float32)


# ---------- Revisar que el video tenga suficientes frames ----------
ultimo = INICIO + NUM_FOTOS * N_F - 1
if not os.path.exists(f"{CARPETA}/{ultimo:05d}.jpg"):
    total = len([a for a in os.listdir(CARPETA) if a.endswith(".jpg")])
    raise SystemExit(f"{VIDEO} tiene {total} frames; se necesitan hasta el {ultimo}.")

alto, ancho = leer_frame(INICIO).shape

# ---------- Ec. 7: un solo patron aleatorio, fijo ----------
# Es mas alto que la imagen para poder correrlo hacia abajo hasta C pixeles.
rng = np.random.default_rng(0)                 # semilla fija: siempre el mismo patron
patron = rng.integers(0, 2, size=(alto + C, ancho)).astype(np.float32)


def mascara(s):
    """T_k: la parte del patron que cae sobre el sensor cuando esta corrido s pixeles."""
    return patron[s:s + alto]


def posiciones(foto):
    """Ec. 8 (onda triangular): en las fotos impares la mascara baja; en las pares, sube."""
    bajando = [k * d for k in range(N_F)]      # 0, 1, 2, ..., N_F-1
    return bajando if foto % 2 == 1 else bajando[::-1]


# ---------- Ec. 3: calcular cada foto y ----------
os.makedirs(SALIDA, exist_ok=True)
fotos_y = []
for foto in range(1, NUM_FOTOS + 1):
    s = posiciones(foto)
    primer_frame = INICIO + (foto - 1) * N_F
    y = np.zeros((alto, ancho), dtype=np.float32)
    for k in range(N_F):
        f_k = leer_frame(primer_frame + k)
        y += mascara(s[k]) * f_k                    # sumar T_k * f_k
    y += RUIDO * rng.standard_normal(y.shape)       # + n
    np.save(f"{SALIDA}/y_{foto}.npy", y)
    fotos_y.append(y)
    print(f"y_{foto}: frames {primer_frame}-{primer_frame + N_F - 1}, "
          f"mascara {'baja' if foto % 2 == 1 else 'sube'} de {s[0]} a {s[-1]} px")

# ---------- Figura 1: como se forma y_1 ----------
mostrar = [0, 1, N_F - 1]                           # primer, segundo y ultimo frame
s = posiciones(1)
fig, ejes = plt.subplots(3, 4, figsize=(16, 7))
for columna, k in enumerate(mostrar):
    f_k = leer_frame(INICIO + k)
    ejes[0, columna].imshow(f_k, cmap="gray")
    ejes[0, columna].set_title(f"f_{k + 1} (frame {INICIO + k})")
    ejes[1, columna].imshow(mascara(s[k]), cmap="gray")
    ejes[1, columna].set_title(f"T_{k + 1}: mascara corrida {s[k]} px")
    ejes[2, columna].imshow(mascara(s[k]) * f_k, cmap="gray")
    ejes[2, columna].set_title(f"T_{k + 1} * f_{k + 1}")
ejes[1, 3].imshow(fotos_y[0], cmap="gray")
ejes[1, 3].set_title(f"y_1 = suma de los {N_F} frames")
for eje in ejes.flat:
    eje.axis("off")
plt.tight_layout()
plt.savefig(f"{SALIDA}/como_se_forma_y1.png", dpi=100)

# ---------- Figura 2: todas las fotos y ----------
fig, ejes = plt.subplots(1, NUM_FOTOS, figsize=(6 * NUM_FOTOS, 4), squeeze=False)
for i, y in enumerate(fotos_y):
    ejes[0, i].imshow(y, cmap="gray")
    ejes[0, i].set_title(f"y_{i + 1} (frames {INICIO + i * N_F}-{INICIO + (i + 1) * N_F - 1})")
    ejes[0, i].axis("off")
plt.tight_layout()
plt.savefig(f"{SALIDA}/todas_las_y.png", dpi=100)

print(f"Resultados en: {os.path.abspath(SALIDA)}")
