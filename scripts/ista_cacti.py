"""
ista_cacti.py
Recupera el video x desde la foto codificada y con ISTA, usando la DCT como pista.

  1. Preparar      lee el video real, simula la foto y = H x, calcula L
  2. Pseudo inversa  solo para comparar al final
  3. ISTA          por cada lambda: empieza con theta = 0 y repite
                     a) corregir: que el video explique la foto  (paso de gradiente, tamano 1/L)
                     b) limpiar:  coeficientes DCT chicos -> 0    (umbral suave, lambda/L)
                   hasta que theta casi no cambie. El video es x = DCT inversa de theta.
  4. Resultados    tabla de lambdas, curva de error, GIF real | pseudo inversa | ISTA

Variables principales
  x       video real (N_F, alto, ancho). Solo para simular y y para medir el error.
  T       mascara de cada frame, 0 = tapado, 1 = abierto (N_F, alto, ancho)
  y       la foto codificada (alto, ancho). Es lo unico que usa ISTA.
  theta   coeficientes DCT del video que se busca (mismo tamano que x)
  L       tamano del paso = 1/L. Automatico: maximo de instantes abiertos por pixel
  lambda  que tan fuerte limpia. El umbral del paso b) es lambda / L

Corre en la GPU si PyTorch la ve; si no, en el procesador (da el mismo resultado).
Va dentro de scripts/.   Uso:   python ista_cacti.py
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
INICIO = 382                  # primer frame que se usa
N_F = 20                      # frames que se juntan en una foto
d = 1                         # pixeles que avanza la mascara por frame
ZONA = None                    # lado de la zona alrededor del objeto donde se prueba
                              # (None = imagen completa: mucho mas lento)
LAMBDAS = [30]     # se prueba cada uno; gana el de menor error
L = None                      # None = automatico (lo recomendado). Un numero = manual
ITERACIONES = 600            # maximo de vueltas por lambda
TOLERANCIA = 1e-4             # parar si theta cambia menos que esto (relativo)
# ========================================================================

PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = f"{PROYECTO}/data/nfs"
CARPETA = f"{DATASET}/{VIDEO}/240/{VIDEO}"
SALIDA = f"{PROYECTO}/results/ista/{VIDEO}"
if not os.path.isdir(CARPETA):
    raise SystemExit(f"No encuentro los frames en {CARPETA}")
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
print("Calculando en:", dispositivo)


# ---------- Funciones ----------
def leer_frame(numero):
    imagen = Image.open(f"{CARPETA}/{numero:05d}.jpg").convert("L")   # gris, 0 a 255
    return torch.tensor(np.array(imagen), dtype=torch.float32)


def centro_del_objeto(frame, alto, ancho):
    """Centro de la caja anotada del objeto (archivo .txt del dataset). Si no hay, el centro."""
    archivo = f"{DATASET}/{VIDEO}/240/{VIDEO}.txt"
    if os.path.exists(archivo):
        for linea in open(archivo):
            p = linea.split()
            if int(p[5]) == frame:
                return int((float(p[2]) + float(p[4])) / 2), int((float(p[1]) + float(p[3])) / 2)
    return alto // 2, ancho // 2


def aplicar_H(video):
    """La camara. Recibe un video (N_F, alto, ancho), devuelve una foto (alto, ancho):
       cada pixel suma los frames donde la mascara estaba abierta."""
    return (T * video).sum(dim=0)


def aplicar_Ht(foto):
    """La camara al reves. Recibe una foto, devuelve un video:
       el valor de cada pixel se copia en los frames donde estaba abierto (0 en los tapados)."""
    return T * foto


def matriz_dct(N):
    """Matriz de cosenos C de N x N. La fila k es la onda k (k = 0 es el promedio)."""
    n = torch.arange(N, dtype=torch.float64)
    k = n[:, None]
    C = torch.cos(torch.pi * (2 * n + 1) * k / (2 * N))
    C[0] *= (1 / N) ** 0.5
    C[1:] *= (2 / N) ** 0.5
    return C.float().to(dispositivo)


def dct(video):
    """Recibe un video, devuelve sus coeficientes (mismo tamano). DCT 2D de cada frame: C x C^T"""
    return C_filas @ video @ C_columnas.T


def idct(coeficientes):
    """Recibe coeficientes, devuelve el video. Es la vuelta exacta: C^T theta C"""
    return C_filas.T @ coeficientes @ C_columnas


def soft(coeficientes, umbral):
    """Umbral suave: lo que esta entre -umbral y umbral pasa a 0; a lo demas se le resta el umbral."""
    return torch.sign(coeficientes) * torch.clamp(coeficientes.abs() - umbral, min=0)


def error_promedio(video):
    """Diferencia promedio con el video real, de 0 a 255."""
    return (video - x).abs().mean().item()


def psnr(video):
    """PSNR en dB: mas alto = mas parecido al real (medida comun en reconstruccion)."""
    mse = ((video.clamp(0, 255) - x) ** 2).mean().item()
    return 10 * np.log10(255 ** 2 / mse)


def ista(lam):
    """Recibe lambda. Devuelve el video reconstruido, el error en cada vuelta y cuantas vueltas dio."""
    theta = torch.zeros_like(x)                    # se empieza sin saber nada
    errores = []
    for vuelta in range(1, ITERACIONES + 1):
        x_actual = idct(theta)                     # el video que tengo ahora
        errores.append(error_promedio(x_actual))
        error_foto = aplicar_H(x_actual) - y       # cuanto se equivoca su foto
        grad = dct(aplicar_Ht(error_foto))         # ese error, repartido y escrito como coeficientes
        z = theta - grad / L                       # a) corregir
        theta_nuevo = soft(z, lam / L)             # b) limpiar
        cambio = (theta_nuevo - theta).norm() / (theta_nuevo.norm() + 1e-12)
        theta = theta_nuevo
        if cambio < TOLERANCIA:                    # convergencia: ya casi no cambia
            break
    x_final = idct(theta)
    errores.append(error_promedio(x_final))
    return x_final, errores, vuelta


def guardar_gif(cuadros, nombre, ms):
    """cuadros: lista de figuras de matplotlib -> un GIF animado."""
    imagenes = []
    for fig in cuadros:
        fig.canvas.draw()
        imagenes.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]).convert("L"))
        plt.close(fig)
    imagenes[0].save(f"{SALIDA}/{nombre}", save_all=True, append_images=imagenes[1:], duration=ms, loop=0)


# ---------- 1. Preparar: video real, mascara, foto y, L ----------
x = torch.stack([leer_frame(INICIO + k) for k in range(N_F)])       # (N_F, alto, ancho)
_, alto, ancho = x.shape

rng = np.random.default_rng(0)                                      # mismo patron que cacti_pinv.py
patron = rng.integers(0, 2, size=(alto + N_F * d, ancho))
T = torch.tensor(np.stack([patron[k * d:k * d + alto] for k in range(N_F)]), dtype=torch.float32)

if ZONA is not None and ZONA < min(alto, ancho):                    # recortar alrededor del objeto
    cf, cc = centro_del_objeto(INICIO + N_F // 2, alto, ancho)
    f0 = min(max(cf - ZONA // 2, 0), alto - ZONA)
    c0 = min(max(cc - ZONA // 2, 0), ancho - ZONA)
    x, T = x[:, f0:f0 + ZONA, c0:c0 + ZONA], T[:, f0:f0 + ZONA, c0:c0 + ZONA]
    print(f"Zona de {ZONA}x{ZONA} desde la fila {f0}, columna {c0}")
x, T = x.to(dispositivo), T.to(dispositivo)
_, alto, ancho = x.shape

y = aplicar_H(x)                                                    # la foto codificada
abiertos = T.sum(dim=0)                                             # instantes abiertos por pixel
if L is None:
    L = abiertos.max().item()
C_filas, C_columnas = matriz_dct(alto), matriz_dct(ancho)
os.makedirs(SALIDA, exist_ok=True)
print(f"x: {N_F} frames de {alto}x{ancho}  ->  y: 1 foto de {alto}x{ancho}.   L = {L:g}")

# ---------- 2. Pseudo inversa (solo para comparar) ----------
# Lo mismo que torch.linalg.pinv pixel por pixel (cacti_pinv.py): el valor de y
# se reparte en partes iguales entre los instantes abiertos de ese pixel.
x_pinv = aplicar_Ht(y / abiertos.clamp(min=1))
print(f"Pseudo inversa: error {error_promedio(x_pinv):.2f}   PSNR {psnr(x_pinv):.1f} dB")

# ---------- 3. ISTA con cada lambda ----------
resultados = []
for lam in LAMBDAS:
    x_ista, errores, vueltas = ista(lam)
    resultados.append((lam, x_ista, errores, vueltas))
    print(f"ISTA lambda = {lam:<6g} vueltas {vueltas:<5d} error {errores[-1]:.2f}   PSNR {psnr(x_ista):.1f} dB")
mejor = min(resultados, key=lambda r: r[2][-1])
lam_mejor, x_ista = mejor[0], mejor[1]
print(f"Mejor lambda: {lam_mejor:g}")

# ---------- 4. Resultados ----------
x, x_pinv, x_ista, y = x.cpu(), x_pinv.cpu(), x_ista.clamp(0, 255).cpu(), y.cpu()

# Error en cada vuelta (izquierda) y error final segun lambda (derecha)
fig, ejes = plt.subplots(1, 2, figsize=(13, 4.2))
for lam, _, errores, _ in resultados:
    ejes[0].plot(errores, label=f"lambda = {lam:g}")
ejes[0].axhline(error_promedio(x_pinv), color="gray", ls="--", label="pseudo inversa")
ejes[0].set_xlabel("vuelta"); ejes[0].set_ylabel("error promedio (0 a 255)")
ejes[0].set_title("Error de ISTA en cada vuelta"); ejes[0].legend()
ejes[1].plot(LAMBDAS, [r[2][-1] for r in resultados], "o-")
ejes[1].set_xscale("log"); ejes[1].set_xlabel("lambda"); ejes[1].set_ylabel("error final")
ejes[1].set_title("Error final segun lambda")
plt.tight_layout()
plt.savefig(f"{SALIDA}/error_ista.png", dpi=100)
plt.close(fig)

# Una figura fija (frame del medio): foto | real | pseudo inversa | ISTA
k = N_F // 2
fig, ejes = plt.subplots(1, 4, figsize=(16, 4.3))
paneles = [(y / abiertos.cpu().clamp(min=1), "Foto y (/ instantes abiertos)"), (x[k], f"Real, frame {k + 1}"),
           (x_pinv[k], f"Pseudo inversa (error {error_promedio(x_pinv):.1f})"),
           (x_ista[k], f"ISTA, lambda {lam_mejor:g} (error {mejor[2][-1]:.1f})")]
for eje, (imagen, titulo) in zip(ejes, paneles):
    eje.imshow(imagen, cmap="gray", vmin=0, vmax=255)
    eje.set_title(titulo); eje.axis("off")
plt.tight_layout()
plt.savefig(f"{SALIDA}/comparacion.png", dpi=100)
plt.close(fig)

# GIF: real | pseudo inversa | ISTA, frame por frame
cuadros = []
for k in range(N_F):
    fig, ejes = plt.subplots(1, 3, figsize=(12, 4.3))
    for eje, (imagen, titulo) in zip(ejes, [(x[k], f"Real, frame {k + 1}"), (x_pinv[k], "Pseudo inversa"),
                                            (x_ista[k], f"ISTA (lambda {lam_mejor:g})")]):
        eje.imshow(imagen, cmap="gray", vmin=0, vmax=255)
        eje.set_title(titulo); eje.axis("off")
    plt.tight_layout()
    cuadros.append(fig)
guardar_gif(cuadros, "reconstruccion_ista.gif", 300)

print("Resultados en:", os.path.abspath(SALIDA))
