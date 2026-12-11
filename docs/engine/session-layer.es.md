# Guía breve de sesiones compartidas

Esta guía describe la implementación actual de sesiones y servicio compartidos.
No implica que todas las familias ni todos los backends estén migrados.

`strix-serve` selecciona una entrada del registro y la fábrica de familia enlazada.
Las fábricas se registran con `strix_serve_register_engine` en CMake y se instalan en
`src/serve/run.cpp`. El lanzador gestiona el arranque y cierre del listener. Pasa el
modelo elegido y el perfil resuelto a la familia, que enlaza la ejecución y aporta
un runtime de sesión. Cada backend puede enlazar un programa del catálogo compartido
o una ruta compilada existente. [Especificación del modelo](../model-specification.es.md)

## Responsabilidades

La familia conserva tokenización, plantilla de chat, políticas de parada,
aritmética y planificación de cómputo. `session::Engine` ofrece prefill/decode,
capacidades efectivas y recibos; puede añadir avance mixto o hooks de carriles
cuando su adaptador los implementa. Gemma4 usa avance mixto con su planificación
agrupada nativa, sin convertirla en llamadas escalares.

`SessionRuntime` compartido posee la admisión de `GenerationQueue`, los leases de
`KvStore`, la admisión de prefijos, el recuento y publicación de resultados y el
cierre de solicitudes. El planificador de cada familia mantiene su agrupación,
aritmética y semántica. Véanse el [contrato en inglés](session-layer.md), los
[backends](backends.md) y el contrato de [estado recurrente](recurrent-state.md).

## Selección, inspección y ejecución

`models/registry.toml` y `models/*.toml` describen modelos seleccionables; los
metadatos no implementan kernels ni garantizan que exista un adaptador ejecutable.
El registro descriptivo y el registro de admisión GGUF (`ModelFamily`) son
distintos. `--model` acepta un ID/nombre del registro o un alias de familia si
selecciona una única entrada.

Ejemplos con placeholders relativos para los assets locales:

```sh
strix-serve --list-models
strix-serve --model gemma4 --inspect
strix-serve --model gemma4 --family-inspect
strix-serve --model nemotron_3_5_bolt_e4b -- MODEL.gguf --rope-tables TABLE_DIR --tokenizer tokenizer.json
```

`--inspect` carga registro y descripción, e informa si hay una fábrica compartida
enlazada. No carga assets de la familia ni inicializa dispositivos. En cambio,
`--family-inspect` valida con la fábrica enlazada y usa su inspección diferida;
también termina antes de construir el servicio o iniciar trabajo de dispositivo.
La inspección de familia depende de una fábrica compilada. Una familia conocida
sin adaptador compartido no puede ejecutarse mediante este shell.

En el comando de servicio, `--` separa opciones del shell de los argumentos de
Gemma4. Se requieren un checkpoint y assets compatibles. El ejemplo indica la
forma del comando; no promete que cualquier archivo con esas extensiones sea
admisible.

## Construcción y replay de host

El replay de Gemma4 puede compilarse como proyecto host independiente, sin SDK de
acelerador ni descarga de tokenizer oficial:

```sh
cmake -S tests/gemma4_session -B build/gemma4-session-p5
cmake --build build/gemma4-session-p5 --config Debug
ctest --test-dir build/gemma4-session-p5 -C Debug --output-on-failure
cmake --build build/gemma4-session-p5 --config Release
ctest --test-dir build/gemma4-session-p5 -C Release --output-on-failure
```

El proyecto crea el fixture sintético que necesita el replay. Ese fixture sirve
para contratos y control de flujo; no acredita fidelidad del modelo. El backend
CPU es una referencia ejecutable para pruebas de recursos/operaciones, no un
ejecutor capaz de cargar cualquier modelo.

El replay congelado compara casos sintéticos con una captura independiente de la
implementación original. Las dos aplicaciones de servicio actuales usan el
código migrado; no son dos lados independientes de una comparación antigua/nueva.
Las suites host independientes Debug y Release pasaron 15 pruebas cada una; la
suite Debug raíz pasó 17, con dos omisiones por falta de tokenizer oficial. Esto
demuestra únicamente los casos host descritos, no paridad GPU, fidelidad con
modelos reales, rendimiento nativo ni portabilidad universal.

## Estado y límites de adopción

- Gemma4 es la primera fábrica de servicio real conectada a `SessionRuntime`.
  El shell compartido y el ejecutable legado de Gemma4 usan el mismo propietario
  compartido.
- MiniMax dispone de fábrica real enlazada explícitamente, preparación host,
  Runner y recursos nativos extraídos. La entrada de compatibilidad usa el mismo
  shell y conserva `--model-id`. El líder devuelve `Lead::runtime()`; el shell
  inicia un único propietario. Rank 1 ejecuta `follow()` sin runtime de líder
  ni listener. La auditoría combinada de fuentes, selectores y valores por
  defecto incluye ahora los contratos compartidos de sesión, los propietarios
  de cola/almacenamiento, el runtime y su registro de compilación. Quedan filas
  obsoletas del recibo sin resolver y el control sigue cerrándose ante ellas.
  Esta auditoría no califica comportamiento numérico ni
  ejecución nativa.
- Gemma4, MiniMax, Qwen HIP, Hy4, ERNIE e Inkling 2 Mini tienen enlaces de
  registro. `strix-serve --list-models` muestra las entradas del registro y las
  fábricas disponibles en esa compilación. DeepSeek y GLM conservan ejecutables
  propios por rango.
- El lanzador compartido, las bibliotecas de familia y las pruebas existen con
  `-DSTRIX_LEGACY_MAINS=OFF`. Con la separación de targets de compatibilidad,
  los ejecutables antiguos de Gemma4 y MiniMax se pueden compilar por nombre y
  quedan fuera de los paquetes con `OFF`. Usa `STRIX_LEGACY_MAINS=ON` para
  incluirlos en la compilación por defecto.
- La selección TOML no prueba admisión GGUF, y la fábrica de servicio no migra
  los registros principales de cada familia.

## Estado, caché y snapshots

`KvStore` administra handles con generación y estado por rank. Cada snapshot
sellado vincula payload, dominio/esquema, orden de ranks, frontera y propósito.
Un snapshot de reutilización de prompt contiene filas consumidas coherentes y
contexto oculto admitido; al restaurarlo se crea un sampler y drafter nuevos.
Un snapshot completo de reanudación preserva el token pendiente y cursores de
RNG, draft, selección y política en todos los ranks. No se debe convertir uno en
otro modificando metadatos.

Truncar la longitud de atención no restaura por sí solo recurrencia, draft ni
cursores. `PrefixCache` exige identidad compatible del modelo, perfil numérico,
formato de estado y topología de ranks; la coincidencia de tokens no autoriza a
interpretar payloads opacos. Los fallos de validación/restauración deben rechazar
la reutilización antes de exponer estado parcial.

La interfaz `RecurrentStateOps` describe snapshot, fork, append, rollback,
densify y serialización. La referencia host de carriles usa COW real de páginas
`KvPages`, pero los logs de factores no vacíos y la matemática productiva de
importación/serialización no están implementados. Gemma4 no anuncia fork de
carriles, COW de prefijo compartido, append externo ni reanudación de carriles.
Una copia de estado no debe etiquetarse como COW nativo. La captura física
completa puede rechazarse si no se puede clonar todo el estado del drafter/rank.

## Exactitud y rendimiento nativos

El replay host no sustituye la calificación del dispositivo. Antes de afirmar
exactitud o ausencia de regresión hay que compilar y ejecutar en el hardware
objetivo y comparar IDs completos, logits sin procesar, estado físico y recibos
por fase bajo la misma identidad numérica, perfil, contexto y capacidad. También
se deben ejercitar los fallos de caché/drafter, cancelación y reutilización de
slots, y medir cargas completas intercaladas. Hasta pasar esas barreras, no se
afirma paridad acelerador ni ausencia de ralentización.

## Servicio MiniMax

```sh
strix-serve --model minimax --inspect
strix-serve --model minimax -- MODEL_DIR --print-effective-config
strix-serve --model minimax -- MODEL_DIR --rank 0 --transport usb4-auto
strix-serve --model minimax -- MODEL_DIR --rank 1 --transport usb4-auto
```

`session_service.*` conserva MinimaxApi, Observer, sesiones, métricas y admin;
`serve_runtime.*` retiene recursos y votos de ambos ranks antes del listener;
`serve_runner.*` conserva comandos, orden de confirmación y pruebas de resume.
Las salidas de sesión CLI/check-only usan el resultado de arranque tipado.
READY muestra el puerto enlazado. Los fallos cierran tareas/cola/HTTP y unen el
propietario antes de destruir recursos. Temperatura positiva conserva greedy y
su nota. Los modelos y tokenizers deben estar presentes; no hay descargas.

La fábrica host rechaza ejecución nativa si el motor no está compilado. Las
[pruebas de servicio](../../tests/minimax_service/README.md) usan esa fábrica y
el servicio real con recursos sintéticos. No certifican ejecución acelerada ni
sustituyen replay del propietario, revisión de recibos o pruebas de ambos ranks.
No se admite COW nativo, fork/resume, append externo ni captura genérica de
estado emparejado. Los resultados host no acreditan fidelidad del modelo ni
rendimiento nativo.
El ejecutable antiguo de MiniMax requiere HIP incluso con `STRIX_LEGACY_MAINS=ON`.
El lanzador compartido conserva la biblioteca y las pruebas de host con esa
opción desactivada.

El censo MiniMax incluye fuentes recursivas de la familia, bibliotecas MoE,
drafter y transporte enlazadas, contratos compartidos de sesión y la API e
implementación de `GenerationQueue`, propietarios de almacenamiento/backend/
prefijo y la implementación de `SessionRuntime`,
el registro de CMake raíz y `cmake/StrixSession.cmake`. Un archivo nuevo en ese
ámbito queda sin revisar y falla cerrado. HTTP, tokenización/registro y el
transporte mantienen sus controles separados; Gemma4 y sus pruebas anidadas
pertenecen a otro control. Siete huellas antiguas de dispositivo/defaults/core
están identificadas en el historial, pero esos archivos cambiaron después. Los
cambios actuales aún no se han contrastado con sus gates de selectores y las
filas siguen sin resolver y fallan cerrado. El censo no califica exactitud ni
ejecución GPU.

La prueba ejecutable del observador compila el wrapper `Borrowed` extraído y el
helper de controles con transporte falso. Comprueba votos de inicio, exclusión
de controles ordinarios, IDs, tamaños de logits/estado, rechazo de sesión antes
del follower y finalización de una solicitud. La ruta histórica se ejecuta si
el objeto está disponible; su ausencia no se considera equivalencia.

## Retención al completar un turno

La política de biblioteca `completed_turns` está desactivada por defecto. Usa
el PrefixCache existente, identidad de conversación/plantilla/topología, LRU
con RAM finita y nombres protegidos dentro del mismo límite. La operación
`commit_pending` consume el último token publicado sin seleccionar otro ni
avanzar RNG; la restauración inicia el muestreo de la nueva petición. Los fallos
de caché conservan la respuesta y su recibo. Véase el [contrato](conversation-cache.md).
`turn_checkpoint` admite antes del commit. El hook opcional final `turn_snapshot`
prepara el candidato después del commit y de validar la frontera, antes de
capturarlo. `false` rechaza la caché; una excepción cuenta como fallo de caché.
Se comprueba cancelación después del commit, después de preparar y antes de
admitir. La ausencia del hook conserva los productores anteriores. Un límite de
bytes cero se rechaza antes del trabajo; uno positivo insuficiente falla tras
capturar, sin cambiar la respuesta ni el recibo.

La suite compartida independiente pasa 11/11 en Debug/Release con legacy ON/OFF.
Las pruebas reales Gemma de continuación, commit y caché están registradas contra
el motor de producción. Su integración raíz y anidada sigue pendiente/Not Run:
la generación falla mientras falta la fuente obligatoria de integración. Las
pruebas simuladas no certifican estado nativo, COW, sesiones distribuidas,
rendimiento ni fidelidad numérica.

## Estado MiniMax acotado

La [ruta de estado por pareja](minimax-paired-state.md), desactivada por defecto,
conecta capture/restore y vistas del rango real mediante planes neutrales y el
follower de producción. El perfil explícito excluye drafter configurado, lookup,
actividad con nombre y prefill parcial/aparcado. Conserva copias host inmutables
y usa el rollback por rango de KvStore. El servicio ordinario sigue desactivado
para esta ruta. No habilita COW físico, continuación genérica, caché de turnos ni
calificación numérica nativa. La sonda nativa está implementada, sin compilar ni
ejecutar en esta tarea. Gemma4 ya tiene integración host de turnos completos;
su validación independiente y los controles nativos siguen separados.


## Estado final y orden de migracion

La meta completa exige UN propietario de peticiones y slots, UN `ApiService`
con `/v1/messages`, `/v1/responses` y `/tokenize` para todas las familias, y UN
cache/checkpoint/escritor durable con payloads del pool existente. El orden es
Gemma4, MiniMax, Qwen, DS41, GLM. Dos launchers migrados no completan la meta.
Las implementaciones adicionales siguen pendientes. El
[inventario exacto de eliminaciones](session-layer.md#consolidation-end-state-and-migration-order)
indica los archivos por familia y los gates de aritmetica, alineacion y formatos
en disco. `PrefixCache` y `NamedStateCache` ya delegan la retencion RAM al almacen/pool
existente; cada familia elimina su antigua politica e IO al migrar. Backends de
recursos, estado recurrente, parallel jobs y paginas quedan retenidos hasta tener
adoptante de produccion, conservando los contratos fanout congelados.

MiniMax negocia `STRIX_MM_SERVE_PREFIX=1` en ambos rangos y la misma alineacion.
El unico indice residente vive en `PrefixStateCache`; `session::PrefixCache` valida y consulta, con leases de
`SessionRuntime`/`KvStore`; no es un snapshot inmutable ni una copia host.
Reutiliza el mayor prefijo de slots libres, alineado, dejando el ultimo token.
Drafter/nesting quedan frios; decode no amplia la frontera segura. Cancelacion
parcial conserva solo el prefijo seguro anterior. Admin, reset, poison y nueva
generacion invalidan antes de mutar; no-store no retiene otra entrada. Los
perfiles genericos de estado/input siguen separados y desactivados por defecto.
Los gates nativos de compilacion, IDs/logits/estado por rango, capacidad y
rendimiento completo siguen pendientes; las pruebas host no los sustituyen.


La consolidacion RAM elimina las listas/mapas propietarios y los bucles de
victimas de ambas fachadas. Gemma4 usa el propietario comun desde su
`SessionRuntime`; MiniMax inyecta la misma instancia en los prefijos residentes
y checkpoints codificados con nombre. Un presupuesto de servicio contiene las
cuotas; leases y reservas siguen contabilizados despues de expulsar una entrada.
Los snapshots de dispositivo conservan su tipo y propiedad inmutable; un
certificado residente cobra solo metadatos. Los buffers host usan el pool sin
una segunda copia. Las excepciones antiguas de indice/oversize son explicitas y
no pueden eludir el limite estricto de turnos completos, desactivados por defecto.

Los adaptadores de sesiones Qwen/MiniMax y prefijos del pool usan el IO host
comun para lock, lectura y publicacion. El sobre compartido conserva codecs y
formatos antiguos; Gemma4 sigue con estado RAM tipado. La biblioteca comun es
independiente de HTTP/core y cada TU tiene un solo propietario. Las pruebas se
registran solo con fuentes y adaptadores reales; faltantes quedan pendientes.
Ver [almacenamiento de checkpoints](checkpoint-storage.md). Aun se migran y eliminan
politicas/IO en orden Gemma4 -> MiniMax -> Qwen -> DS41 -> GLM. La meta de UN
propietario/frontend/cache/checkpoint/escritor no esta completa; los componentes
sin adoptante quedan HELD y los gates nativos siguen pendientes.
