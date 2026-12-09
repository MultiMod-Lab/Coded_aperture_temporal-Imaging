"""
cacti_pinv.py
Intenta recuperar el video x desde la foto codificada y (CACTI), usando PyTorch.

  1. y = H x               la camara junta N_F frames en una sola foto (igual que cacti_y.py)
  2. H y H^T               se arman en una zona chica de la imagen, para verlas
  3. torch.linalg.pinv     pseudo inversa de H  ->  x_pinv = pinv(H) y
  4. Metodo iterativo      x <- x + paso * H^T (y - H x), empezando en x = 0
                           (llega a la misma respuesta que la pseudo inversa)

Corre en la GPU si PyTorch la ve; si no, en el procesador (da el mismo resultado).
Va dentro de scripts/.   Uso:   python cacti_pinv.py
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")                      # guardar figuras en archivo, sin abrir ventanas
import matplotlib.pyplot as plt
from PIL import Image

# ======================= Parametros (editar aqui) =======================
VIDEO = "pingpong_7"          # cualquier video del dataset
INICIO = 382                  # primer frame que se usa (en pingpong_7, la pelota se mueve aqui)
N_F = 20                      # frames que se juntan en una foto
d = 1                         # pixeles que avanza la mascara por frame
ITERACIONES = 100             # vueltas del metodo iterativo
ZONA = 8                      # lado (en pixeles) de la zona donde se arma H para verla
# ========================================================================

# Carpeta del repositorio: la que contiene a scripts/, data/ y results/
PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = f"{PROYECTO}/data/nfs"
CARPETA = f"{DATASET}/{VIDEO}/240/{VIDEO}"
SALIDA = f"{PROYECTO}/results/cacti_pinv/{VIDEO}"
if not os.path.isdir(CARPETA):
    raise SystemExit(f"No encuentro los frames en {CARPETA}")
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
print("Calculando en:", dispositivo)


def leer_frame(numero):
    imagen = Image.open(f"{CARPETA}/{numero:05d}.jpg").convert("L")   # gris, 0 a 255
    return torch.tensor(np.array(imagen), dtype=torch.float32)


def aplicar_H(x):
    """y = H x : cada frame por su mascara, y se suman."""
    return (T * x).sum(dim=0)


def aplicar_Ht(y):
    """H^T y : el valor de y vuelve a cada frame donde la mascara estaba abierta."""
    return T * y


def centro_del_objeto(frame):
    """Centro de la caja anotada del objeto (archivo .txt del dataset), para el zoom."""
    for linea in open(f"{DATASET}/{VIDEO}/240/{VIDEO}.txt"):
        p = linea.split()
        if int(p[5]) == frame:
            return int((float(p[2]) + float(p[4])) / 2), int((float(p[1]) + float(p[3])) / 2)
    return alto // 2, ancho // 2


def guardar_gif(cuadros, nombre, ms):
    """cuadros: lista de figuras de matplotlib -> un GIF animado."""
    imagenes = []
    for fig in cuadros:
        fig.canvas.draw()
        imagenes.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]).convert("L"))
        plt.close(fig)
    imagenes[0].save(f"{SALIDA}/{nombre}", save_all=True, append_images=imagenes[1:], duration=ms, loop=0)


# ---------- 1. y = H x ----------
x = torch.stack([leer_frame(INICIO + k) for k in range(N_F)]).to(dispositivo)   # (N_F, alto, ancho)
_, alto, ancho = x.shape

rng = np.random.default_rng(0)                                 # mismo patron que cacti_y.py
patron = rng.integers(0, 2, size=(alto + N_F * d, ancho))
T = torch.tensor(np.stack([patron[k * d:k * d + alto] for k in range(N_F)]),
                 dtype=torch.float32, device=dispositivo)      # mascara de cada frame

y = aplicar_H(x)
os.makedirs(SALIDA, exist_ok=True)
print(f"x: {N_F} frames de {alto}x{ancho}   ->   y: 1 foto de {alto}x{ancho}")

# ---------- 2. H y H^T en una zona chica ----------
# En la zona hay ZONA x ZONA pixeles. H tiene una fila por pixel y una columna por
# (pixel, frame): H = [H_1 H_2 ... H_NF], cada bloque con la mascara en la diagonal.
f0, c0 = alto // 2, ancho // 2
T_zona = T[:, f0:f0 + ZONA, c0:c0 + ZONA]
H = torch.cat([torch.diag(T_zona[k].flatten()) for k in range(N_F)], dim=1)
Ht = H.T
print(f"H de la zona: {H.shape[0]} x {H.shape[1]}   H^T: {Ht.shape[0]} x {Ht.shape[1]}")
print(f"H^T H tiene rango {torch.linalg.matrix_rank(Ht @ H).item()} de {H.shape[1]}: "
      f"no tiene inversa, por eso se usa la pseudo inversa")

# ---------- 3. Pseudo inversa con torch.linalg.pinv ----------
# H completa no cabe en memoria, pero cada pixel de y solo depende de sus propios
# N_F valores. Entonces pinv(H) se calcula pixel por pixel: cada pixel es una
# H chiquita de 1 x N_F (su fila). torch.linalg.pinv las resuelve todas juntas.
filas = T.reshape(N_F, -1).T.unsqueeze(1)          # (pixeles, 1, N_F)
x_pinv = torch.zeros(alto * ancho, N_F, device=dispositivo)
for i in range(0, alto * ancho, 100_000):          # de a 100.000 pixeles, para no llenar la GPU
    pinv = torch.linalg.pinv(filas[i:i + 100_000])                     # (lote, N_F, 1)
    x_pinv[i:i + 100_000] = pinv[:, :, 0] * y.flatten()[i:i + 100_000, None]
x_pinv = x_pinv.T.reshape(N_F, alto, ancho)

# Comprobacion: en la zona, la pinv de H armada da lo mismo que pixel por pixel
x_zona = (torch.linalg.pinv(H) @ y[f0:f0 + ZONA, c0:c0 + ZONA].flatten()).reshape(N_F, ZONA, ZONA)
print(f"pinv(H) armada vs pixel por pixel: diferencia "
      f"{(x_zona - x_pinv[:, f0:f0 + ZONA, c0:c0 + ZONA]).abs().max():.4f}")

# ---------- 4. Metodo iterativo ----------
paso = 1 / T.sum(dim=0).max()                      # paso chico, para que no se pase
x_iter = torch.zeros_like(x)
diferencias, vueltas = [], []
for vuelta in range(ITERACIONES + 1):
    if vuelta > 0:
        falta = y - aplicar_H(x_iter)              # lo que todavia no se explica de y
        x_iter = x_iter + paso * aplicar_Ht(falta) # repartir esa diferencia
    diferencias.append((x_iter - x_pinv).abs().max().item())
    if vuelta in (0, 1, 2, 3, 5, 10, 20, 50, ITERACIONES):
        vueltas.append((vuelta, x_iter[N_F // 2].cpu()))
print(f"Iterativo, {ITERACIONES} vueltas: diferencia con pinv {diferencias[-1]:.4f}")
print(f"Error promedio de la reconstruccion vs el video real: {(x_pinv - x).abs().mean():.1f} (de 0 a 255)")

# ---------- Figuras ----------
x, x_pinv, H, Ht = x.cpu(), x_pinv.cpu(), H.cpu(), Ht.cpu()
n = ZONA * ZONA

# H y H^T (solo los primeros 4 bloques, para que se vean las diagonales)
fig, ejes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [4, 1]})
ejes[0].imshow(H[:, :4 * n], cmap="gray_r", interpolation="nearest")
ejes[0].set_title(f"H: bloques H_1 a H_4 (de {N_F}). Negro = 1")
for b in range(1, 4):
    ejes[0].axvline(b * n - 0.5, color="tab:orange")
ejes[1].imshow(Ht[:4 * n], cmap="gray_r", interpolation="nearest")
ejes[1].set_title("H^T (H acostada)")
for eje in ejes:
    eje.set_xticks([]); eje.set_yticks([])
plt.tight_layout()
plt.savefig(f"{SALIDA}/H_y_Ht.png", dpi=100)
plt.close(fig)

# El iterativo se acerca a la pseudo inversa
fig, eje = plt.subplots(figsize=(8, 4))
eje.semilogy(np.maximum(diferencias, 1e-4))
eje.set_xlabel("vuelta"); eje.set_ylabel("diferencia con torch.linalg.pinv")
plt.tight_layout()
plt.savefig(f"{SALIDA}/iterativo_vs_pinv.png", dpi=100)
plt.close(fig)

# GIF 1: frame real vs reconstruido, frame por frame (imagen completa y zoom al objeto)
cf, cc = centro_del_objeto(INICIO + N_F // 2)
zf = min(max(cf - 100, 0), alto - 200)
zc = min(max(cc - 100, 0), ancho - 200)
cuadros = []
for k in range(N_F):
    fig, ejes = plt.subplots(1, 4, figsize=(11, 2.5), gridspec_kw={"width_ratios": [1.78, 1.78, 1, 1]})
    paneles = [(x[k], f"Real, frame {k + 1}"), (x_pinv[k], "Pseudo inversa"),
               (x[k, zf:zf + 200, zc:zc + 200], "Real (zoom)"),
               (x_pinv[k, zf:zf + 200, zc:zc + 200], "Pseudo inversa (zoom)")]
    for eje, (imagen, titulo) in zip(ejes, paneles):
        eje.imshow(imagen, cmap="gray", vmin=0, vmax=255)
        eje.set_title(titulo); eje.axis("off")
    plt.tight_layout()
    cuadros.append(fig)
guardar_gif(cuadros, "reconstruccion.gif", 300)

# GIF 2: el metodo iterativo, vuelta por vuelta (frame del medio)
cuadros = []
for vuelta, imagen in vueltas:
    fig, ejes = plt.subplots(1, 2, figsize=(9, 3))
    ejes[0].imshow(imagen, cmap="gray", vmin=0, vmax=255); ejes[0].set_title(f"Iterativo, vuelta {vuelta}")
    ejes[1].imshow(x_pinv[N_F // 2], cmap="gray", vmin=0, vmax=255); ejes[1].set_title("torch.linalg.pinv")
    for eje in ejes:
        eje.axis("off")
    plt.tight_layout()
    cuadros.append(fig)
guardar_gif(cuadros, "iterativo.gif", 600)

print("Resultados en:", os.path.abspath(SALIDA))
