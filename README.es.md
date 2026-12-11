# Strix Halo engine lab

[English](README.md) · [Español](README.es.md)

Strix ejecuta inferencia en un nodo AMD Strix Halo o en dos nodos unidos por USB4, con rutas opcionales para
NVIDIA RTX. La asignación usa la memoria y el ancho de banda declarados o medidos. El catálogo incluye
un perfil Gorgon Halo de 192 GiB pendiente de calibración. [Topología y reparto por rango](docs/engine/topology.md).
Ejecuta Qwen3.8-Flash-Next, DeepSeek V4.1 Flash, MiniMax M3.1 Flash y GLM-5.3 Flash en producción.
También incluye compilaciones opcionales de Qwen3.8-27B, Hy4-flash, Nemotron 3.5 Bolt E4B,
MiniMax H3 (audio + vídeo) y MiniMax-H3-Image (texto a imagen).
Los modelos especifican el pase hacia adelante, los tensores, el estado y los predictores sobre un núcleo
compartido. La decodificación especulativa voraz se activa automáticamente en las rutas compatibles de CLI,
servidor, par y RTX. Los modelos conectados al decodificador compartido atienden varias peticiones con
estado independiente y precisión KV resuelta según el perfil.
[Especificaciones de modelo](docs/model-specification.md) · [Servidor](docs/engine/serving/serving.md#drafter-selection-in-serving) ·
[Estado KV](docs/architecture/07-state-kv-and-recurrence.md#shared-kv-and-tier-policy).

Qwen3.8-27B y Hy4-flash pueden repartir el prefill por capas en el par y mantener la decodificación con
paralelismo tensorial. El contrato de baja precisión conecta los formatos y las capacidades del dispositivo
con los kernels. EXACT conserva los bits de la referencia declarada. FAST activa las mejoras que superan la
validación v2. FAST es el perfil predeterminado en producción. `--profile turbo` selecciona TURBO y añade sus mejoras
medidas. Cada perfil activa automáticamente las mejoras que cumplen sus condiciones de ejecución.
Los controles individuales solo sirven para desactivarlas.
[Prefill en par](docs/engine/prefill/pair-prefill.md#layer-split-prefill-before-tensor-parallel-decode) ·
[Baja precisión](docs/architecture/06-quantization-and-numerics.md#shared-low-precision-operations) ·
[Perfiles y validación v2](docs/methodology.es.md#perfiles-y-validación-v2).

## Resultados

Strix Halo es un Ryzen AI Max+ 395 con Radeon 8060S y 128 GB por nodo, con el límite de potencia de
fábrica. Un par usa dos nodos por USB4. Se indica el build de cada medición. Consulta la
[metodología](docs/methodology.es.md) y el [registro de rendimiento](docs/records/best_on_record.md).

### Strix Halo (HIP)

#### Decodificación HTTP con una petición

Medido en `697e0a9296`, 2026-11-30. FAST con sus ajustes por defecto. Una petición HTTP (C1), hasta 256
tokens de salida en modo voraz, tras el calentamiento. La tasa excluye el tiempo hasta el primer token
(TTFT). Cada triplete sigue el orden de los tamaños de prompt.

| Modelo | Hardware | Contenido | Especulación | Prompt (tokens) | Por defecto (tok/s) | Plano (tok/s) |
| --- | --- | --- | --- | --- | ---: | ---: |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.es.md) | Par USB4 | Código | DSpark | 1,796 / 6,348 / 21,249 | 60.2 / 54.4 / 59.1 | 24.6 / 24.6 / 24.6 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.es.md) | Par USB4 | Prosa | DSpark | 1,745 / 6,260 / 24,151 | 50.7 / 52.6 / 54.2 | 24.7 / 24.4 / 24.5 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.es.md) | Par USB4 | Chat | DSpark | 1,716 / 6,601 / 24,778 | 31.8 / 31.7† / 35.4 | 24.7 / 24.7† / 24.7 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4 | Código | MTP | 1,695 / 6,062 / 19,829 | 42.6 / 38.5 / 39.3 | 25.9 / 25.5 / 25.2 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4 | Prosa | MTP | 1,813 / 6,377 / 24,390 | 45.7 / 41.2 / 42.9 | 25.8 / 25.5 / 25.1 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4 | Chat | MTP | 1,781 / 6,717 / 25,017 | 39.5 / 36.5 / 32.8 | 25.9 / 25.5 / 25.2 |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4 | Código | DSpark | 1,879 / 6,281 / 20,385 | 28.1 / 29.3 / 24.1 | 26.9 / 29.0 / — |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4 | Prosa | DSpark | 1,877 / 6,294 / 23,731 | 39.0 / 27.2 / 26.1 | 28.0 / 27.2 / — |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4 | Chat | DSpark | 1,852 / 6,635 / 24,360 | 27.7 / 23.2 / 22.3 | 25.6 / 23.3 / — |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | 1 nodo | Código | MTP | 1,879 / 6,486 / 21,153 | 34.8 / 55.8 / 45.9 | — / — / — |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | 1 nodo | Prosa | MTP | 1,951 / 6,631 / 25,155 | 42.2 / 51.6 / 39.6 | — / — / — |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | 1 nodo | Chat | MTP | 1,921 / 7,000 / 25,835 | 37.8 / 37.0 / 37.3 | — / — / — |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 nodo | Código | Auto | 2,074 / 7,974 / 27,121 | 38.5 / 39.7 / 37.0 | 36.9 / 35.5 / 32.2 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 nodo | Prosa | Auto | 2,030 / 7,180 / 27,498 | 43.1 / 42.8 / 40.5 | 36.9 / 35.6 / 32.1 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 nodo | Chat | Auto | 1,990 / 7,575 / 28,229 | 35.9 / 34.4 / 34.0 | 36.9 / 35.6 / 32.0 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | Código | MTP | 1,998 / 7,036 / 23,454 | — / — / 65.4 | — / — / 35.5 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | Prosa | MTP | 1,872 / 6,534 / 24,856 | 132.4 / 119.3 / 99.9 | 72.7 / 65.0 / 63.2 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | Chat | MTP | 1,849 / 6,902 / 25,535 | 71.9† / 63.4 / 44.2† | 48.9† / 42.2 / 30.9† |

† DeepSeek chat de 6,601 tokens: 245 tokens de salida. Nemotron chat de 1,849 / 25,535 tokens: 228 / 245
tokens de salida. El código de 1,998 / 7,036 tokens terminó tras 120 / 12 tokens de salida. El brazo
plano usó `--draft off`.

#### Decodificación por CLI

Medido en `697e0a9296`, 2026-11-30. CLI en FAST con sus ajustes por defecto, una petición y hasta 256
tokens de salida. Hy4 usa BASE como referencia. Prompts de prosa.

| Modelo | Hardware | Especulación | Prompt (tokens) | Por defecto (tok/s) | Plano (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | 1 nodo | MTP | 2,048 / 8,192 / 32,500 | 40.6 / 48.0 / — | 23.3 / 23.8 / 23.6 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | 1 nodo | MTP | 2,048 / 8,192 / 32,500 | 51.2 / 39.0 / 39.0 | 14.2 / 13.9 / 13.1 |
| [Hy4-flash](docs/models/hy4-flash/README.es.md) | 1 nodo | Draft | 2,048 / 8,192 / 32,500 | 24.9 / 25.3 / 26.8 | 17.0 / 17.0 / 16.9 |

Medido en `42fd3c3f7e`, 2026-11-30. CLI en FAST con sus ajustes por defecto, una petición y hasta 128
tokens de salida. Hy4 usa BASE como referencia.

| Modelo | Hardware | Especulación | Prompt (tokens) | Por defecto (tok/s) | Plano (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | 1 nodo | MTP | 2,048 / 8,192 | 36.6 / 38.0 | 14.2 / 13.9 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | Par USB4 | MTP | 2,048 / 8,192 | 43.8 / 42.1 | — |
| [Hy4-flash](docs/models/hy4-flash/README.es.md) | 1 nodo | Draft | 2,048 / 8,192 | 23.9 / 24.1 | 17.0 / 17.0 |
| [Hy4-flash](docs/models/hy4-flash/README.es.md) | Par USB4 | Draft | 2,048 / 8,192 | 31.1 / 28.6 | — |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4 | MTP | 2,048 / 8,192 | 40.0 / 34.6 | — |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4 | DSpark | 2,048 / 8,192 | 52.0 / 44.4 | — |

Escalado del par frente a un nodo con el draft por defecto, en el orden de los prompts. Qwen3.8-27B 1.20× / 1.11×. Hy4-flash 1.30× / 1.19×.

#### Prefill en Strix Halo

Medido en `42fd3c3f7e`, 2026-11-30. FAST con sus ajustes por defecto salvo donde figura TURBO. Los pares
medidos usaron transporte USB4 host-only en la configuración 2bq. Las filas CLI de 32,500 tokens proceden
de una sola ejecución. En HTTP se descartó el calentamiento.

| Modelo | Hardware | Ruta | Perfil | Prompt (tokens) | Prefill (tok/s) |
| --- | --- | --- | --- | --- | ---: |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 / 32,500 | 322.5 / 1,202.2 (variable) · 1,895.5 / 1,897.1 · 1,566.6 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 / 32,500 | 707.2 / 646.5 / 557.7 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | Par USB4 | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 908.0 / 1,057.4 / 968.5 |
| [Hy4-flash](docs/models/hy4-flash/README.es.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 / 32,500 | 822.3 / 782.3 / 735.5 |
| [Hy4-flash](docs/models/hy4-flash/README.es.md) | Par USB4 | CLI (capas) | FAST | 2,048 / 8,192 / 32,500 | 818.0 / 1,354.1 / 1,326.3 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.es.md) | Par USB4 | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 785.7 / 1,681.7 / 1,522.3 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4 | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 721.1 / 913.3 / 634.0 |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4 | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 319.0 / 720.1 / 720.7 |
| [ERNIE 5.5 Flash Preview](docs/models/ernie-5.5-flash-preview/device-pair.md) | Par USB4 | CLI (capas) | FAST | 2,048 / 8,192 / 32,500 | 368.4 / 566.4 / 594.8 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 / 32,500 | 3,969.6 / 3,888.9 / 3,487.1 |
| [Ruta Gemma 4](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 | 5,068.3 / 4,950.7 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 nodo | HTTP | FAST | 2,280 / 9,116 / 35,170 | 1,859.6 / 2,251.9 / 1,920.9 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 nodo | HTTP | TURBO | 2,280 / 9,116 / 35,170 | 2,131.9 / 2,441.8 / 2,076.9 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | 1 nodo | HTTP | FAST | 2,136 | 929.0 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.es.md) | Par USB4 | HTTP | FAST | 1,971 | 695.7 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4 | HTTP | FAST | 2,037 | 698.0 |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4 | HTTP | FAST | 1,923 | 307.1 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | HTTP | FAST | 2,118 | 3,634.9 |

Escalado del par frente a un nodo, en el orden de los tamaños de prompt de la tabla. Qwen3.8-27B 1.28× / 1.64× / 1.74×. Hy4-flash 0.99× / 1.73× / 1.80×.

ERNIE usó prompts sintéticos de tokens repetidos.

La fila CLI de Qwen Flash muestra las repeticiones por longitud de prompt. A 2,048 tokens, la tasa varió
según el estado de la caché de páginas. Para el par se requiere una medición con el despliegue admitido.

#### Resultados HIP adicionales

Mediciones del 2026-11-30 con HIP en los nodos Strix Halo y con los límites de potencia de fábrica indicados arriba.
[Cargas y detalles de validación](docs/performance.md#hip-results-from-2026-11-30).

| Modelo o ruta | Resultado | Revisión |
| --- | --- | --- |
| Nemotron 3.5 Bolt E4B (motor Gemma 4), prefill FAST | 1,33× / 1,64× / 1,70× en par frente a un nodo con 2.048 / 8.192 / 32.500 tokens. Coincidieron todos los IDs de salida. | `32002058e6` |
| Inkling 2 Mini, prefill EXACT | 1,53× / 1,54× en par frente a un nodo con 9.116 / 35.170 tokens y el mismo tamaño de bloque. Coincidieron los IDs y los logits. | `50bac8809f` |
| GLM-5.3 Flash, verificación KDA en par | +3,3 % de rendimiento de decode MTP, de 40,24 a 41,59 tok/s con 2.048 tokens de entrada en FAST. KDA conserva el orden de reducción EXACT. | `a069b7a8ec` |
| ERNIE 5.5 Flash Preview, decode EXACT en par | De 72,1 a 65,4 ms/token a 2K con `--tp` explícito y sin borrador. El prefill a 2K tardó 29,8 s con reparto por capas y 46,3 s con `--tp`. | `d05c49dba7` |
| KV paginada de contexto largo, HIP | Identidad PASS para lecturas paginadas y anchos de partición del decode hasta la posición 131.071. | `c53a627c10` |
| Qwen3.8-27B, prefill solo K/V | Identidad PASS en las rutas ancha, estrecha, flash attention y MTP probadas. | `2995761a3b` |
| USB4 GPU-direct, ruta por tamaño | `usb4gpu` selecciona el host hasta 64 KiB, dos anillos de GPU hasta 1 MiB, el host hasta su capacidad y después ambas rutas. Se aplica si el host ofrece más de 1 MiB. | `ce629ec233` (valor predeterminado), `42fd3c3f7e` (A/B) |

#### Cohortes HTTP en Strix Halo

Medido en `42fd3c3f7e`, 2026-11-30. FAST con sus ajustes por defecto. C indica clientes concurrentes.
Tasas agregadas en tok/s de pared, incluido TTFT, con hasta 128 tokens por petición tras el
calentamiento. Se usaron prompts cortos y las plazas indicadas.

| Modelo | Hardware | Servidor | C1 | C2 | C4 | C8 | C16 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | 1 nodo | `--http-batch 8` | 31.8 | 45.7 | 62.1 | 75.7 | 59.9 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 nodo | Plazas automáticas, contexto de 8,192 | 29.4 | 31.5 | 38.0 | 44.3 | 50.6 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | Ruta por cohortes | 130.3 | 122.9 | 186.7 | 214.9 | 219.3 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.es.md) | Par USB4 | 8 plazas, contexto de 8,192 | 37.5 | 44.7 | 48.9 | 67.0 | 67.4 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4 | Ruta por cohortes | 27.9 | 33.3 | 36.8 | 40.5 | 40.5 |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4 | 8 plazas | 20.4 | 29.4 | 41.8 | 57.6 | 58.3 |
| [ERNIE 5.5 Flash Preview](docs/models/ernie-5.5-flash-preview/device-pair.md) | Par USB4 | 1 plaza, serializado | — | — | — | 16.7 | — |

### RTX PRO 6000 (CUDA)

#### Decodificación HTTP con una petición

Medido en `697e0a9296`, 2026-11-30. RTX PRO 6000, límite de potencia de 522 W. FAST con sus ajustes por
defecto, HTTP C1, una plaza, contexto máximo de 34,816 tokens y 256 tokens voraces por petición tras el
calentamiento. El decode excluye TTFT. Inkling usó el ejecutable compilado en `4598ff4edc`, con el mismo código
CUDA que `697e0a9296`. Qwen Flash usó el paquete de pesos GSQ-RCO-IQ3_S.

| Modelo | Contenido | Especulación | Prompt (tokens) | Por defecto (tok/s) | Plano (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | Código | Auto | 2,074 / 7,974 / 27,121 | 87.6 / 88.7 / 61.0 | 88.4 / 78.3 / 56.9 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | Prosa | Auto | 2,030 / 7,180 / 27,498 | 96.4 / 85.2 / 60.1 | 88.5 / 79.4 / 56.6 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | Chat | Auto | 1,990 / 7,575 / 28,229 | 90.7 / 80.7 / 58.9 | 88.6 / 78.8 / 55.8 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | Código | MTP | 1,879 / 6,486 / 21,153 | 134.1 / 127.9 / 130.2 | 90.9 / 93.5 / 94.7 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | Prosa | MTP | 1,951 / 6,631 / 25,155 | 147.4 / 155.1 / 142.9 | 99.4 / 104.0 / 85.4 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | Chat | MTP | 1,921 / 7,000 / 25,835 | 138.9 / 128.7 / 121.4 | 92.0 / 88.3 / 80.3 |

#### Decodificación por CLI de Qwen3.8-27B

Medido en `4598ff4edc`, 2026-11-30. Qwen3.8-27B, CLI en una RTX PRO 6000, límite de 522 W. FAST con sus
ajustes por defecto, una petición, prompts de 129 tokens y 256 tokens voraces de salida. Las dos
repeticiones MTP conservaron la salida serial.

| Contenido | Serial (tok/s) | MTP por defecto (tok/s) |
| --- | ---: | ---: |
| Código | 84.9 | 269.3 / 276.0 |
| Prosa | 85.9 | 159.4 / 160.9 |
| Razonamiento | 85.9 | 238.1 / 241.5 |

Medido en `bfc66c472d`, 2026-11-30. Qwen3.8-27B, CLI C1 en una RTX PRO 6000 a 522 W, 256 tokens de
salida. Las celdas con dos valores son repeticiones. Los modos se indican por columna.

| Perfil | Contenido | MTP + wide (tok/s) | Serial (tok/s) | MTP (tok/s) |
| --- | --- | ---: | ---: | ---: |
| FAST | Código | 287.25 / 288.62 | — | — |
| FAST | Prosa | 171.07 / 171.48 | — | — |
| FAST | Razonamiento | 267.44 / 267.81 | — | — |
| FAST | JSON | 590.77 / 595.22 | 84.36 | 399.02 / 397.74 |
| FAST | Edición | 838.57 / 834.97 | 85.76 | 733.10 / 729.17 |
| EXACT | Código | — | 84.07 | 276.10 / 273.92 |
| EXACT | Prosa | — | 86.79 | 159.76 / 162.83 |

#### Decodificación por CLI de Inkling 2 Mini

Medido en `bfc66c472d`, 2026-11-30. Inkling 2 Mini por CLI en una RTX PRO 6000 a 522 W.
EXACT, una petición y 256 tokens voraces de salida. Las dos repeticiones usaron `STRIX_MOE_TAIL=1`.

| Contenido | Prompt (tokens) | Draft activo (tok/s) | Draft desactivado (tok/s) |
| --- | ---: | ---: | ---: |
| Código | 656 | 178.6 / 178.5 | 102.6 / 102.4 |
| Prosa | 42 | 117.1 / 117.5 | 122.3 / 122.0 |

#### Prefill en RTX

Medido en `bfc66c472d`, 2026-11-30. Qwen3.8-27B en una RTX PRO 6000 a 522 W. CLI FAST4 con la ruta de
prefill `large`. Última repetición en caliente.

| Prompt (tokens) | Prefill (tok/s) | Tiempo (s) |
| --- | ---: | ---: |
| 2,048 | 13,505.6 | 0.152 |
| 8,192 | 13,747.0 | 0.596 |
| 32,768 | 11,897.9 | 2.754 |

Medido en `bfc66c472d`, 2026-11-30. Qwen3.8-Flash-Next en una RTX PRO 6000 a 522 W. HTTP FAST en caliente
con cuatro plazas y el paquete GSQ-RCO-IQ3_S.

| Prompt (tokens) | Prefill (ms) | Prefill (tok/s) | TTFT del cliente (s) |
| --- | ---: | ---: | ---: |
| 2,048 | 457.3 | 4,478 | 0.490 |
| 8,192 | 1,427.8 | 5,738 | 1.458 |
| 32,768 | 5,603.8 | 5,847 | 5.663 |

#### Cohortes HTTP de Qwen Flash

Medido en `bfc66c472d`, 2026-11-30. Qwen3.8-Flash-Next, una RTX PRO 6000 a 522 W, HTTP con cuatro plazas,
contexto máximo de 34,816 tokens y hasta 128 tokens de salida. Prosa en caliente con la ruta por defecto
de cada perfil. C1 es la media de decode con prompts de 1,024 tokens y C8 es la tasa agregada desde el
primer token del último cliente.

| Perfil | C1 (tok/s) | C8 (tok/s) |
| --- | ---: | ---: |
| EXACT | 76.8 | 294.6 |
| FAST | 132.2 | 610.0 |
| TURBO | 138.4 | 611.2 |

<details>
<summary>Evaluación histórica de perfiles en Strix Halo</summary>

Mediciones del 2026-11-25 sobre `main` en la revisión `ca2de6ae8`, en AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S,
128 GB por nodo), con un build HIP Release por nodo (GCC 15.2, HIP clang 24.0, ROCm 10.1, Linux 7.4 con el `amdgpu` del
kernel). Un par son dos nodos unidos por USB4 que ejecutan el mismo binario. Los límites de potencia son los de fábrica del
nodo; el reloj y la potencia de la GPU se muestrearon en cada petición: los prefills largos fueron a 1,950–2,900 MHz y
120–150 W por nodo.
No se fijó ninguna palanca a mano: decide `--profile exact|fast|turbo`, y cada ejecución imprimió su configuración efectiva.
Los prompts son texto real en inglés (un conjunto de documentos cortos más un documento del proyecto). El número de tokens
depende del tokenizador y se indica por fila. Cada motor y tier se cargó una vez; "a / b" son dos repeticiones sobre ese
servidor residente (o dos procesos CLI). Cada petición larga empezó por debajo de 70 °C. Un segundo valor más bajo se debe a
que un nodo mantiene un reloj de GPU menor tras unos dos minutos de carga sostenida; los recibos dan el reloj por petición.
El decode es una petición (B1), voraz, en el modo de decode por defecto del motor, 128 tokens tras un prompt de chat corto
salvo que se indique otra cosa. Las ejecuciones EXACT repitieron los mismos ids; las filas FAST y TURBO indican lo que imprime
su perfil (estado de calificación o las identidades FAST que aplica). Consulte las condiciones en
[metodología](docs/methodology.es.md).

| Modelo | Hardware | Ruta | Modo de decode | Perfil | Prompt (tokens) | Decode (tok/s) | Prefill (tok/s) | Main |
|---|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | par | HTTP servido | DSpark (por defecto) | EXACT | 1,971 / 7,994 / 30,975; decode tras 344 | 57.2 / 57.7 | 2K 782 / 739, 8K 1,101 / 1,111, 32K 1,273 / 1,245 | `ca2de6ae8` |
| DeepSeek V4.1 Flash | par | HTTP servido | DSpark (por defecto) | FAST | igual | 53.4 / 53.7 | 2K 969 / 922, 8K 1,425 / 1,588, 32K 1,689 / 1,708 | `ca2de6ae8` |
| DeepSeek V4.1 Flash | par | HTTP servido | DSpark (por defecto) | TURBO (= palancas FAST) | igual | — | 8K 1,444 / 1,591, 32K 1,683 / 1,710 | `ca2de6ae8` |
| MiniMax M3.1 Flash | par | HTTP servido | plain | EXACT | 1,102 / 7,791 / 30,179; decode tras 508 | 27.0 / 26.9 (tras 1,102: 32.6 / 28.7) | 1K 417 / 451, 8K 667 / 587, 32K 590 / 565 | `ca2de6ae8` |
| MiniMax M3.1 Flash | par | HTTP servido | plain | FAST | igual | 27.1 / 26.9 | 1K 415 / 457, 8K 709 / 660, 32K 640 / 611 | `ca2de6ae8` |
| MiniMax M3.1 Flash | par | HTTP servido | plain | TURBO | igual | 26.7 / 26.6 | 1K 422 / 459, 8K 709 / 662, 32K 674 / 624 | `ca2de6ae8` |
| GLM-5.3 Flash | par | HTTP servido | por defecto | EXACT | 2,037 / 8,108 / 31,258; decode tras 362 | 40.2 / 42.8 | 2K 531, 8K 629 / 604, 32K 578 / 552 | `ca2de6ae8` |
| GLM-5.3 Flash | par | HTTP servido | por defecto | FAST (prefill exacto en esta ejecución) | igual | 41.1 / 41.1 | 2K 530, 8K 628 / 596, 32K 568 / 545 | `ca2de6ae8` |
| GLM-5.3 Flash | par | HTTP servido | por defecto | TURBO (prefill WMMA FP16) | igual | 41.3 / 41.3 | 2K 718, 8K 949 / 941, 32K 879 / 854 | `ca2de6ae8` |
| Qwen3.8-Flash-Next | 1 nodo | CLI | plain (sin bundle del drafter MTP en nuestros nodos) | EXACT | 2,048 / 8,192 / 32,500 | 20.6–22.1 | 2K 1,435, 8K 1,667 / 1,840, 32K 1,669 / 1,677 | `ca2de6ae8` |
| Qwen3.8-Flash-Next | 1 nodo | CLI | plain | FAST | igual | 21.6–21.9 | 2K 1,673, 8K 1,865 / 1,880, 32K 1,681 / 1,663 | `ca2de6ae8` |
| Qwen3.8-Flash-Next | 1 nodo | CLI | plain | TURBO (= palancas FAST) | igual | 21.5–21.8 | 2K 1,188 (una ejecución), 8K 1,915, 32K 1,665 | `ca2de6ae8` |
| Qwen3.8-27B | 1 nodo | CLI | MTP (por defecto) | EXACT | 2,048 / 8,192 | 2K 35.2 / 35.3, 8K 25.8 / 25.0 | 2K 187–199, 8K 115–117 | `ca2de6ae8` |
| Qwen3.8-27B | 1 nodo | CLI | plain (`--no-mtp`) | EXACT | 2,048 / 8,192 | 2K 14.05, 8K 13.22 | 2K 195, 8K 121 | `ca2de6ae8` |
| Qwen3.8-27B | 1 nodo | CLI | MTP (por defecto) | FAST (TURBO = FAST) | 2,048 / 8,192 | 2K 35.2, 8K 25.0–25.1 | 2K 188–196, 8K 115–117 | `ca2de6ae8` |
| Qwen3.8-27B | par (TP) | CLI | MTP (por defecto) | EXACT / FAST | 2,048 | 45.4 / 45.5 | — | `ca2de6ae8` |
| Qwen3.8-27B | par (TP) | CLI | plain | EXACT | 2,048 | 20.22 | — | `ca2de6ae8` |
| Hy4-flash | par (reparto por capas) | CLI | plain | FAST (el par siempre usa prompt por lotes) | 4,096 / 8,192 / 32,500 | 12.3–14.0 | 4K 1,265 / 1,216, 8K 1,327 / 1,387, 32K 1,328 (una ejecución) | `ca2de6ae8` |
| Hy4-flash | par (TP) | CLI | plain | FAST / `exact` | 1,024 | 22.64 / 22.42 | — | `ca2de6ae8` |
| Inkling 2 Mini | 1 nodo | HTTP servido | plain | EXACT | 2,280 / 9,116 / 35,170; decode tras 396 | 23.6 / 23.6 (tras 35,170: 20.9) | 2K 591 / 591, 8K 601 / 595, 32K 578 / 568 | `ca2de6ae8` |

</details>

<a id="hardware"></a>

## Otro hardware

El planificador reserva la memoria medida del dispositivo para KV del contexto
solicitado, workspace y formatos/topologías compatibles antes de cargar. Consulte
[despliegue en otro hardware](docs/deployment.es.md) para inspección, ejemplos TOML,
API de orquestación y límites actuales, incluidos los runtimes INT4 pendientes.

## Inicio rápido

Un nodo. Necesita el toolchain de ROCm, el GGUF del modelo y un fichero `prompt.ids` generado con el tokenizador.

```bash
git clone https://github.com/hyukudan/strix-halo-engine-lab.git
cd strix-halo-engine-lab
export PATH=/opt/rocm/core-10.1/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.1/bin/amdclang++ \
  -DSTRIX_ENABLE_HIP_RUNTIME=ON \
  -DSTRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME=ON \
  -DSTRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE=ON \
  -DSTRIX_USE_OPENSSL_SHA256=ON -DBUILD_TESTING=ON
ninja -C build strix-hip-decode-token
./build/strix-hip-decode-token Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf $(cat prompt.ids) --generate 256
```

La ejecución imprime un recibo JSON con los IDs de token y los tiempos. Añada `--print-effective-config` para ver la
configuración resuelta antes de cualquier trabajo en el dispositivo.
Con el [paquete del borrador](docs/engine/speculative/mtp-native-cli.md#default-mtp-drafter-bundle) junto al modelo,
el comando usa MTP. Sin el paquete, o con `--no-mtp` / `STRIX_MTP=0`, genera los mismos tokens uno a uno.

Par (DeepSeek). Dos nodos de 128 GB y dos cables USB4. Ejecute en ambos nodos, con `--rank 1` y la otra dirección en
el segundo:

```bash
scripts/pair/ds41-pair init --rank 0 --peer user@node-b --model-dir /path/to/models
scripts/pair/ds41-pair check && scripts/pair/ds41-pair driver && scripts/pair/ds41-pair build && scripts/pair/ds41-pair fetch
scripts/pair/ds41-pair run --both    # solo rank 0
scripts/pair/ds41-pair smoke         # solo rank 0
```

El script imprime los pasos de root y nunca los ejecuta en silencio. Detalles: [configuración del par](docs/pair-setup.es.md).
La compilación y el lanzamiento de cada motor: [primeros pasos](docs/getting-started/README.es.md).

<a id="models"></a>

## Matriz de modelos

`fast` selecciona las opciones cualificadas para el régimen. `quality` usa un pack de mayor precisión donde existe.

| Modelo | Uno / par | Perfiles | Memoria | Pesos |
|---|---|---|---|---|
| Qwen3.8-Flash-Next (UD-Q4_K_XL) | uno, dos réplicas detrás de un router o prefill en par opcional | MTP con el paquete del borrador; prefill automático; `fast` | 111 GB de pesos en un nodo de 128 GB | [GGUF UD-Q4_K_XL](https://huggingface.co/hyukudan/Qwen3.8-Flash-Next-GGUF-mirror) (réplica de `unsloth`, leído tal cual se publica); [cabeza de draft MTP Q8_0 destilada](https://huggingface.co/hyukudan/Qwen3.8-Flash-Next-MTP-distillG-Q8_0) |
| Qwen3.8-27B (IU4 GGUF) | uno o par TP, compilación HIP opcional | EXACT por defecto y FAST opcional en un nodo | 128 GB por nodo | [contrato GGUF](docs/models/qwen3.8-27b/README.md) |
| Hy4-flash (Q4_K_M GGUF) | uno o par USB4, compilación HIP experimental | FAST por defecto; referencia BASE | 128 GB por nodo | [GGUF en dos partes](docs/models/hy4-flash/README.es.md#pack) |
| DeepSeek V4.1 Flash (expertos de 2 bits, denso trellis de 6.5 bits) | par por USB4 | exacto por defecto; `fast` | 2 x 128 GB | [GGUF de expertos](https://huggingface.co/hyukudan/deepseek-v4.1-flash-gguf-mirror), [capa densa](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1017-strix-dense-U6), [packs trellis](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1017-strix-trellis-EXL3) |
| MiniMax M3.1 Flash (EXL3 3.06 bpw) | par TP2 | exacto | 2 x 128 GB | [EXL3 3.06 bpw](https://huggingface.co/hyukudan/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw-mirror) (réplica de `Mia-AiLab`, con nuestro draft EXL3); [origen del draft](https://huggingface.co/hyukudan/MiniMax-M3.1-Flash-DFlash2-mirror) |
| GLM-5.3 Flash (EXL3 4.05 bpw) | par TP2 | exacto; prefill WMMA opcional | 2 x 128 GB | [EXL3 4.05 bpw](https://huggingface.co/hyukudan/GLM-5.3-Flash-exl3-mirror) (réplica de `turboderp`) |
| Nemotron 3.5 Bolt E4B (Q4_K_M; EXL3 para `quality`) | uno, compilación opcional; prefill en par opcional (`STRIX_G4_PAIR=1`) | exacto por defecto; `fast`; `quality` | 128 GB por nodo | GGUF Q4_K_M oficial (no lo replicamos); [pack EXL3](https://huggingface.co/hyukudan/Nemotron-3.5-Bolt-E4B-EXL3); [drafter MTP](https://huggingface.co/hyukudan/Nemotron-3.5-Bolt-E4B-MTP-Drafter) |
| MiniMax H3 (audio + vídeo) | uno o par, compilación opcional | referencia densa; palancas FAST, cada una con su flag | 128 GB por nodo | no publicado por nosotros; origen [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/54472221d27c695fca9621b0c3ed52f06c4af707) ([ficheros](docs/models/minimax-h3/README.es.md#instalación-y-ejecución)) |
| MiniMax-H3-Image (int8 o W4A8) | uno o par (`strix-h3-image`), compilación opcional | VAE en GPU; `--parallel sequence` para una imagen, `request` para varias | 128 GB por nodo | no publicado por nosotros; origen [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/0bb149f51e3156ed4b90dd45d5620346bfe1df8f) |

Nuestros pesos en Hugging Face: [huggingface.co/hyukudan](https://huggingface.co/hyukudan). Las réplicas conservan los ficheros de origen; revisiones, nombres de fichero y licencias: [modelos y procedencia](docs/reproduce.md#models-and-provenance).

<a id="discrete-gpu"></a>

Rutas opcionales con RTX PRO 6000 (96 GB): DeepSeek independiente, DeepSeek RTX + par, descarga del prefill de Qwen,
servicio de Qwen y GLM en una tarjeta (borrador). Vea [uso de una GPU discreta](docs/discrete-gpu.es.md).

Cada interruptor, su valor por defecto y cuándo otro hardware quiere otro valor: [toggles](docs/toggles.es.md).

## Entrada de imágenes

DeepSeek V4.1 en el par de dos nodos acepta imágenes en chat completions al estilo OpenAI. Añada una parte `image_url`
a un mensaje de usuario. Está desactivada por defecto: arranque el servidor con `--vision <GGUF de visión>` en el rank 0,
junto con `--prefill-path device`.

```bash
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Describe this image."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]}]}'
```

Límites: solo PNG y JPEG; se rechazan las imágenes que superan el presupuesto de filas, el vídeo y las peticiones con
imagen y `session_id`. Los demás modelos aún no admiten imágenes. Detalles: [entrada de imágenes](docs/engine/vision.es.md).

## Cómo funciona

- Un núcleo de kernels compartido: lectores GGUF y EXL3, kernels de matrices cuantizadas, atención, el planificador de
  memoria y los recibos. El núcleo no conoce ningún modelo.
- Cada familia de modelos es un módulo con su propio contrato, recorrido de capas, plan y compuertas
  ([familias de modelos](docs/models/model-families.md)).
- El motor elige kernels según el número de filas en vuelo. El decode de una fila lee los pesos más pequeños.
  La verificación ancha y el prefill usan las rutas de matrix cores y de enteros ([regla de régimen](docs/toggles.es.md#la-regla-de-régimen)).
- La decodificación especulativa (MTP, DSpark) mantiene el contrato exacto.
- El par usa USB4 directo para el paralelismo de tensores (TP2) o el reparto por etapas según el motor ([par](docs/pair.es.md)).
- Cada valor por defecto tiene una ganancia medida y un interruptor de apagado ([optimizaciones](docs/optimizations.md)).
- Añadir un modelo: [docs/engine/adding-a-model.es.md](docs/engine/adding-a-model.es.md).
- Mapa de los núcleos compartidos y qué modelo usa cada uno: [docs/engine/shared-cores.es.md](docs/engine/shared-cores.es.md).
- Formato de pesos de pocos bits propio para Strix Halo: [rot-lut4 / rot-lut6](docs/formats/rot-lut.es.md) (filas rotadas,
  tabla de niveles por matriz, tiers de cuarto de octava, packs ligados al checkpoint). Las herramientas de packs y los
  kernels ya están; faltan el enlace con los motores y la compuerta de calidad.

La especulación verificada incluye un selector de drafter por régimen en las rutas
compatibles. Consulta el [selector](docs/architecture/09-speculative-decoding.md#per-regime-drafter-selector)
y los [perfiles por modelo](docs/toggles.md#profiles-and-automatic-admission).

## Documentación

| Tema | Documentos |
|---|---|
| Inicio | [primeros pasos](docs/getting-started/README.es.md) · [referencia del motor](docs/getting-started/engine-reference.md) · [reproducir](docs/reproduce.md) |
| Modelos | [Qwen Flash-Next](docs/models/qwen3.8/README.es.md) · [Qwen 27B](docs/models/qwen3.8-27b/README.md) · [Hy4-flash](docs/models/hy4-flash/README.es.md) · [DeepSeek](docs/models/deepseek-v4.1/README.es.md) · [MiniMax](docs/models/minimax-m3.1/README.es.md) · [GLM](docs/models/glm-5.3/README.es.md) · [Nemotron](docs/models/nemotron-3.5-bolt-e4b/README.es.md) · [MiniMax H3](docs/models/minimax-h3/README.es.md) · [familias](docs/models/model-families.md) |
| Par y servicio | [par](docs/pair.es.md) · [configuración del par](docs/pair-setup.es.md) · [servicio](docs/serving.es.md) · [GPU discreta](docs/discrete-gpu.es.md) |
| Formatos de pesos | [rot-lut4 / rot-lut6](docs/formats/rot-lut.es.md) · [formatos de pesos](docs/engine/weight-formats.md) · [códec trellis (EXL3)](docs/engine/kernels/trellis-codec.md) · [packs calibrados de pocos bits](docs/engine/lowbit-calibration.md) |
| Interruptores | [toggles](docs/toggles.es.md) · [optimizaciones](docs/optimizations.md) ([JSON](docs/optimizations.json)) |
| Números | [rendimiento](docs/performance.md) · [ganancias medidas](docs/measured-gains.es.md) · [metodología](docs/methodology.es.md) |
| Internos | [arquitectura](docs/architecture/README.md) · [núcleos compartidos](docs/engine/shared-cores.es.md) · [registro de decisiones](docs/decisions/decision-register.md) · [estado de implementación](docs/reference/implementation-status.md) · [fuentes](docs/reference/sources-ledger.md) |
| Índice | [índice completo de la documentación](docs/README.md) · [AGENTS.md](AGENTS.md) |

<a id="related-repositories"></a>

## Repositorios relacionados

- [strix-halo-usb4-driver](https://github.com/hyukudan/strix-halo-usb4-driver): la serie de parches de Linux que convierte
  los controladores USB4 de Strix Halo en el enlace directo entre los dos nodos.
- [strix-trellis](https://github.com/hyukudan/strix-trellis): la biblioteca de cuantización trellis (estilo EXL3)
  usada para los pesos densos de DeepSeek y la inferencia de MiniMax.
- [TensorMeld](https://github.com/hyukudan/tensormeld): colocación y enrutamiento entre nodos y GPU; su router
  sirve las réplicas de Qwen.
- [tierstream](https://github.com/hyukudan/tierstream): streaming de expertos por niveles entre VRAM, memoria de host fijada
  y NVMe, usado por la ruta de DeepSeek en RTX independiente.

<a id="license"></a>

## Licencia

El código fuente del motor se distribuye bajo la **[Apache License 2.0](LICENSE)**, excepto el módulo del kernel de Linux
en `lab/direct_gpu_stream/kernel/`, que es **GPL-2.0-only** como debe serlo el código del kernel de Linux (sus textos
de licencia se conservan en ese directorio). El código adoptado de otros proyectos conserva su licencia y avisos originales. Los pesos
de los modelos se distribuyen bajo sus propias licencias. **Built with MiniMax M3.1-Flash**; la licencia de su modelo
es no comercial por defecto. Conserve los avisos del modelo y de la conversión y revise los términos aplicables. Las referencias de terceros usadas para los formatos y la semántica de los modelos
se enumeran con sus licencias en [docs/reference/sources-ledger.md](docs/reference/sources-ledger.md).
