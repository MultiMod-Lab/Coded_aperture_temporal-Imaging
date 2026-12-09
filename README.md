# Imagen temporal compresiva con apertura codificada (CACTI)

Simulación de una cámara de **apertura codificada** que guarda **20 cuadros de video en una sola fotografía**, y reconstrucción de esos cuadros con **pseudoinversa** e **ISTA + DCT**.

<p align="center">
  <img src="docs/img/real_pinv_ista.gif" alt="Video real, reconstrucción con pseudoinversa y reconstrucción con ISTA" width="100%">
</p>

| Método | MAE (0–255) ↓ | PSNR (dB) ↑ |
|---|:---:|:---:|
| Pseudoinversa | 35,2 | 12,9 |
| **ISTA + DCT (λ = 30)** | **2,6** | **34,8** |

<sub>Video `pingpong_7` del dataset Need for Speed, 20 cuadros de 720 × 1280 a 240 fps, simulación sin ruido.</sub>

---

## Contenido

- [La idea](#la-idea)
- [Modelo de la cámara](#modelo-de-la-cámara)
- [Reconstrucción](#reconstrucción)
  - [1. Pseudoinversa](#1-pseudoinversa)
  - [2. Dispersión en la DCT](#2-dispersión-en-la-dct)
  - [3. ISTA](#3-ista)
- [Resultados](#resultados)
- [Cómo correrlo](#cómo-correrlo)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Trabajo futuro](#trabajo-futuro)
- [Referencias](#referencias)
- [Autores](#autores)

---

## La idea

Grabar fenómenos rápidos exige cámaras de alta velocidad, que son costosas y generan muchísimos datos. La **imagenología computacional** propone otro camino: codificar la escena durante la captura y recuperarla después con algoritmos.

En **CACTI** (*Coded Aperture Compressive Temporal Imaging*) [1], una máscara binaria aleatoria se desplaza frente al sensor durante una sola exposición. Cada píxel suma la luz únicamente en los instantes en que su posición de la máscara está abierta, de modo que **20 cuadros quedan comprimidos en una medición** (razón 20:1).

## Modelo de la cámara

$$
y = Hx = \sum_{k=1}^{N_F} T_k \odot x_k
$$

| Símbolo | Significado |
|---|---|
| $x_k$ | cuadro $k$ del video ($N_F = 20$ cuadros de 720 × 1280) |
| $T_k$ | máscara en el cuadro $k$: un mismo patrón aleatorio de 0 y 1 desplazado 1 píxel por cuadro |
| $\odot$ | producto píxel a píxel |
| $y$ | la medición codificada: una sola imagen de 720 × 1280 |

<p align="center">
  <img src="results/cacti_y/pingpong_7/como_se_forma_y1.png" alt="Cómo se forma la medición y" width="85%">
</p>

Hay 20 incógnitas por cada valor medido, así que infinitos videos producen la misma medición: es un **problema inverso mal planteado**.

## Reconstrucción

### 1. Pseudoinversa

Entre todos los videos consistentes con la medición, elige el de **norma mínima**:

$$
\hat{x} = H^{T}\left(HH^{T}\right)^{-1} y
$$

Como cada píxel del sensor depende solo de sus propios 20 valores, $HH^{T}$ es diagonal (el número de instantes abiertos de cada píxel) y la pseudoinversa se calcula **píxel por píxel** con `torch.linalg.pinv`. También se resuelve de forma iterativa (Landweber), que converge a la misma solución.

<p align="center">
  <img src="results/cacti_pinv/pingpong_7/H_y_Ht.png" alt="H, y y H transpuesta en una zona de 8 x 8" width="80%">
</p>

La pseudoinversa solo usa el modelo físico: asigna cero a los instantes bloqueados por la máscara y produce **ruido de patrón**.

### 2. Dispersión en la DCT

La transformada discreta del coseno (DCT 2D, ortonormal: $C^{-1} = C^{T}$) describe cada cuadro como una suma de ondas:

$$
\theta = Cx
$$

Las imágenes naturales son **dispersas** en este dominio: pocos coeficientes grandes y casi todos cercanos a cero. En un cuadro real de 720 × 1280, **el 99 % de la energía está en el 0,06 % de los coeficientes**, mientras que en la reconstrucción por pseudoinversa se necesita el 67 %.

<p align="center">
  <img src="results/dct/pingpong_7/frame_vs_dct.png" alt="Un cuadro y su DCT" width="90%">
</p>

| Coeficientes conservados | 10 % | 5 % | 1 % |
|---|:---:|:---:|:---:|
| MAE al reconstruir (0–255) | 0,5 | 0,8 | 1,8 |

### 3. ISTA

Se buscan los coeficientes DCT del video que expliquen la medición y que sean dispersos:

$$
\hat{\theta} = \arg\min_{\theta}\ \tfrac{1}{2}\lVert y - A\theta\rVert_2^2 + \lambda\lVert\theta\rVert_1, \qquad A = HC^{T}
$$

ISTA (*Iterative Shrinkage-Thresholding Algorithm*) [3] alterna un paso de gradiente y un umbral suave:

$$
\theta^{(k+1)} = \mathcal{S}_{\lambda/L}\left(\theta^{(k)} - \tfrac{1}{L}A^{T}\left(A\theta^{(k)} - y\right)\right),
\qquad
\mathcal{S}_{t}(z) = \operatorname{sign}(z)\max\left(|z| - t,\ 0\right)
$$

- $L = \lambda_{\max}(H^{T}H) = 19$: el máximo número de instantes abiertos por píxel (constante de Lipschitz del gradiente).
- $\lambda$: peso de la regularización, elegido experimentalmente.
- Parada: cambio relativo de $\theta$ menor a $10^{-4}$.
- El video final es $\hat{x} = C^{T}\hat{\theta}$.

$A$ nunca se construye como matriz: se aplica como DCT inversa seguida de la cámara, y $A^{T}$ como la cámara transpuesta seguida de la DCT.

## Resultados

**Video completo (720 × 1280 × 20 cuadros):** ISTA reduce el error unas 13 veces y converge en 293 iteraciones.

<p align="center">
  <img src="results/ista/pingpong_7/comparacion.png" alt="Medición, cuadro real, pseudoinversa e ISTA" width="100%">
</p>

<p align="center">
  <img src="results/ista/pingpong_7/error_ista.png" alt="Error de ISTA por iteración" width="48%">
</p>

**Elección de λ** (región de 256 × 256 alrededor de la pelota):

| | Pseudoinversa | λ = 3 | λ = 10 | λ = 30 | λ = 100 |
|---|:---:|:---:|:---:|:---:|:---:|
| MAE (0–255) | 33,8 | 10,7 | 7,4 | **7,3** | 7,8 |

<p align="center">
  <img src="results/ista/zona_256/error_ista.png" alt="Error según lambda en la región de la pelota" width="90%">
</p>

Las regiones estáticas se recuperan con alta fidelidad; el objeto que se mueve rápido presenta desenfoque, porque la DCT 2D trata cada cuadro por separado y no aprovecha la correlación temporal.

## Cómo correrlo

1. Instala las dependencias:

   ```bash
   pip install -r requirements.txt
   ```

2. Descarga el dataset [Need for Speed](https://ci2cv.net/nfs/index.html) [2] y colócalo así:

   ```
   data/nfs/pingpong_7/240/pingpong_7/00001.jpg ...
   data/nfs/pingpong_7/240/pingpong_7.txt
   ```

3. Corre los scripts desde cualquier carpeta:

   ```bash
   python scripts/cacti_y.py       # simula la medición y = Hx
   python scripts/cacti_pinv.py    # pseudoinversa (directa e iterativa)
   python scripts/dct_frame.py     # DCT de un cuadro y su dispersión
   python scripts/ista_cacti.py    # ISTA con barrido de λ
   ```

   Los parámetros (video, cuadro inicial, número de cuadros, λ, iteraciones) están al inicio de cada script. Los resultados se guardan en `results/`. Si PyTorch detecta una GPU con CUDA, la usa automáticamente.

## Estructura del repositorio

```
scripts/
  cacti_y.py         simulación de la medición codificada
  cacti_pinv.py      pseudoinversa: H y Hᵀ, torch.linalg.pinv y método iterativo
  dct_frame.py       DCT 2D de un cuadro y concentración de energía
  ista_cacti.py      reconstrucción con ISTA + DCT
results/             figuras y animaciones de cada etapa
docs/
  poster.pdf         póster del Primer Simposio del Multimodal Imaging Laboratory
```

## Trabajo futuro

- **Experimentos:** ruido de medición, otras escenas, distinto número de cuadros, FISTA [4] y DCT 3D (espacio-tiempo).
- **Máscaras variables:** códigos no fijos con arreglos de microespejos (DMD) y su diseño optimizado.
- **Aprendizaje automático:** reconstrucción con redes neuronales y diseño conjunto de máscara y red.
- **Seguimiento de objetos:** estimar la trayectoria directamente desde la medición codificada, sin reconstruir el video.

## Referencias

1. P. Llull, X. Liao, X. Yuan, J. Yang, D. Kittle, L. Carin, G. Sapiro y D. J. Brady, "Coded aperture compressive temporal imaging", *Optics Express*, 21(9), 2013.
2. H. Kiani Galoogahi, A. Fagg, C. Huang, D. Ramanan y S. Lucey, "Need for Speed: A benchmark for higher frame rate object tracking", *ICCV*, 2017.
3. I. Daubechies, M. Defrise y C. De Mol, "An iterative thresholding algorithm for linear inverse problems with a sparsity constraint", *Communications on Pure and Applied Mathematics*, 57(11), 2004.
4. A. Beck y M. Teboulle, "A fast iterative shrinkage-thresholding algorithm for linear inverse problems", *SIAM Journal on Imaging Sciences*, 2(1), 2009.
5. N. Ahmed, T. Natarajan y K. R. Rao, "Discrete cosine transform", *IEEE Transactions on Computers*, C-23(1), 1974.

## Autores

**Peter Uriel Terán Bedregal** — peterteran1@upb.edu<br>
**Edgar Eduardo Salazar Florez** — edgarsalazar@upb.edu<br>

Multimodal Imaging Laboratory · Universidad Privada Boliviana
