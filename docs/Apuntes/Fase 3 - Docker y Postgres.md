# Fase 3 · Docker y Postgres + pgvector

> Apuntes de estudio del proyecto *RAG sobre el RITE*. Fase terminada (11/11 tareas, 12 h).
> Commits: `8c4377a` (lockfile y Dockerfile), `919a62f` (Ollama, compose, Postgres), `d7fab27` (pgvector, ADR-010, README). Decisión: ADR-010.
> Código: `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `requirements.lock`, `src/rag_normainst/pgstore.py`, `src/rag_normainst/retrieve.py`.
> Guion para vídeo: `Fase 3 del RAG Docker y Postgres (guion para vídeo).md` (en esta carpeta).
> Recursos: vídeo «DOCKER De NOVATO a PRO!» (en español) · curso escrito de Luis Llamas: https://www.luisllamas.es/curso-docker/ · itinerario oficial: https://docs.docker.com/learn/paths/get-started-with-docker-containers/

---

## 0. Objetivo de la fase

Que el sistema funcione **en cualquier máquina con una orden**, `docker compose up`, y con **los mismos resultados** de evaluación que antes.

Dos cambios, uno detrás de otro, nunca a la vez:

```
  Antes                                Después
  ─────                                ───────
  portátil con conda                   ┌──────────── docker compose ─────────────┐
  ├─ 121 librerías instaladas          │  ui    (Streamlit, :8501)               │
  ├─ modelo e5 en caché                │  app   (línea de órdenes, ingesta, eval)│
  ├─ carpeta chroma/                   │  db    (Postgres 18 + pgvector)  ──┐    │
  └─ Ollama en localhost               │  pgadmin (opcional, :5050)         │    │
                                       └────────────────────────────────────┼────┘
                                          volumen pgdata (los datos) ◄──────┘
                                          Ollama + GPU en Windows (host.docker.internal)

  Paso A: meter el RAG TAL CUAL en Docker (con Chroma) y comprobar que da lo mismo.
  Paso B: solo entonces, cambiar el almacén a pgvector y volver a comprobarlo.
```

Si cambian el empaquetado y la base de datos a la vez y algo sale distinto, no se sabe cuál de los dos ha sido. Es la misma regla de experimento controlado de la 2B.

---

## 1. Por qué un contenedor

El RAG funcionaba porque en el portátil coincidían muchas cosas: Python 3.12, versiones exactas de librerías, el modelo descargado, el índice y Ollama. Cualquier versión distinta puede cambiar los vectores y dejar la evaluación sin valor.

Un **contenedor** empaqueta el entorno entero junto al código. «En mi máquina funciona» pasa a «funciona en cualquier máquina con Docker».

**Por qué importa más en IA:** las librerías son sensibles a las versiones, y torch existe con y sin CUDA. La versión equivocada añade gigas o cambia resultados.

---

## 2. Conceptos de Docker

| Concepto | Qué es | Analogía |
| --- | --- | --- |
| Imagen | Plantilla de solo lectura: sistema, Python, librerías, modelo y código | Receta / molde |
| Contenedor | Una imagen en marcha, con una capa propia donde escribir | Plato cocinado / galleta |
| Capas y caché | Cada instrucción del Dockerfile es una capa; si no cambia, se reutiliza | Tarta de pisos |
| Volumen | Almacenamiento fuera del contenedor; sobrevive a borrarlo | Trastero |
| Bind mount | Una carpeta de tu disco montada dentro del contenedor | Puerta a tu despacho |
| Red | Los servicios de un compose se llaman por su nombre (`db`) | Centralita interna |
| Puerto | `PC:contenedor` abre un servicio hacia tu ordenador | Ventanilla a la calle |
| Variables de entorno | Configuración desde fuera, sin tocar el código | Termostato |

**Lo que se pierde al borrar un contenedor:** todo lo que escribió en su capa. **Lo que no:** la imagen y los volúmenes.

### 2.1 WSL2 en Windows

Un contenedor no es una máquina virtual: es un proceso aislado por el núcleo (*kernel*) con *namespaces* y *cgroups*. Ese núcleo tiene que ser **Linux**. Docker Desktop usa **WSL2**, una VM ligera de Linux que gestiona Windows, y dentro corre el motor `dockerd`. `docker.exe` es solo el cliente.

Consecuencias prácticas:
- Leer ficheros de `F:\` desde un contenedor cruza una frontera Windows↔Linux: más lento. Los datos de Postgres van en un **volumen con nombre**, nunca en una carpeta de `F:`.
- Imágenes y volúmenes viven en un disco virtual (`ext4.vhdx`) que crece y no encoge solo.
- `host.docker.internal` es el nombre con el que la VM encuentra a Windows.

### 2.2 `localhost` depende de dónde estés

```
  Desde...                 llega a Postgres como     llega a Ollama como
  ────────────────────     ─────────────────────     ──────────────────────────
  contenedor app / ui      db:5432                   host.docker.internal:11434
  contenedor pgadmin       db:5432                   —
  Windows (DBeaver, conda) localhost:5432            localhost:11434
```

Dentro de un contenedor, `localhost` es **el propio contenedor**. Casi todos los errores de la fase fueron este, con distintas caras (también al revés: Streamlit tuvo que escuchar en `0.0.0.0` para aceptar conexiones de fuera del contenedor).

---

## 3. El lockfile

`pyproject.toml` dice **qué** necesita el proyecto (rangos amplios). `requirements.lock` fija **qué se instala**: 121 paquetes con versión exacta, también las dependencias indirectas.

**Cómo se generó:** `pip-compile` (pip-tools) **dentro de un contenedor `python:3.12-slim`**, para resolver para Linux, con el `pip freeze` de Windows como ***constraints***: un fichero de restricciones no añade paquetes, solo dice «si necesitas este, usa esta versión».

```
pyproject.toml ──► qué paquetes        ┐
pip freeze (Windows) ──► qué versiones ├─► pip-compile en Linux ─► requirements.lock
python:3.12-slim ──► para qué sistema  ┘
```

Resultado: mismas versiones que la baseline, `torch==2.15.0+cpu` (índice de CPU de PyTorch, sin paquetes de NVIDIA). Solo cambia `uvloop` (exclusivo de Linux).

- Actualizar un paquete: `pip-compile --upgrade-package X` (respeta el resto del lock).
- Trampa de Windows: en PowerShell, `>` escribe el fichero en **UTF-16**.
- **Cuándo NO:** en una librería que publicas para otros (ahí van rangos). El lock es para **aplicaciones** que despliegas.

---

## 4. El Dockerfile

Capas ordenadas **de lo que menos cambia a lo que más**:

```
  ┌────────────────────────────────────────┐
  │ COPY src/ y demo/        (cambia mucho)│  ← cambiar el código rehace solo esto: segundos
  ├────────────────────────────────────────┤
  │ modelo e5 (1,1 GB), HF_HUB_OFFLINE=1   │
  ├────────────────────────────────────────┤
  │ pip install -r requirements.lock       │  ← la lenta: minutos
  ├────────────────────────────────────────┤
  │ usuario app, WORKDIR /app              │
  ├────────────────────────────────────────┤
  │ python:3.12-slim fijada por digest     │  (cambia casi nunca)
  └────────────────────────────────────────┘
```

Decisiones:
- **Base por digest** (`@sha256:…`): el tag se mueve, el digest no. El lockfile del sistema operativo.
- **`slim` y no `alpine`:** alpine usa musl, y torch, pymupdf u onnxruntime no publican wheels para ella.
- **El modelo dentro de la imagen:** arranque inmediato, sin internet, reproducible. Coste: +1,1 GB.
- **Usuario sin privilegios (`app`)** y código copiado por root: la app lo lee pero no lo modifica.
- **`.dockerignore` con lista blanca:** se excluye todo (`*`) y se permite `requirements.lock`, `src/` y `demo/`. En un repo público, nada sensible entra por descuido.
- **`PYTHONPATH=/app/src`** en lugar de `pip install .`: la capa del código es una simple copia.
- `EXPOSE` solo **documenta** un puerto; lo publica `ports` en el compose.

**Comprobación:** `retrieve --compare` con la misma pregunta dentro y fuera de Docker: mismos 5 chunks y mismas puntuaciones.

---

## 5. Configuración por entorno: Ollama en el host

Ollama se quedó **fuera de Docker**, en Windows, para usar la GTX 1650 sin meter drivers de NVIDIA en el contenedor. `generate.py` lee `LLM_BASE_URL` (y `LLM_API_KEY`):

```python
def llm_base_url() -> str:
    return os.environ.get("LLM_BASE_URL") or OLLAMA_BASE_URL
```

Dos trampas evitadas:
- **`or` y no `get(..., default)`:** una variable definida pero vacía (`LLM_BASE_URL=` en un `.env`) devolvería `""`.
- **Se resuelve al crear el cliente**, no como valor por defecto del argumento: los valores por defecto se evalúan una sola vez, al importar.

En Docker: `LLM_BASE_URL=http://host.docker.internal:11434/v1`, más `extra_hosts: host.docker.internal:host-gateway` para que el mismo compose funcione en un Linux de verdad.

---

## 6. Docker compose

Un fichero describe el sistema; `docker compose up` lo levanta.

| Servicio | Imagen | Para qué | Detalles |
| --- | --- | --- | --- |
| `ui` | `rag-normainst:dev` | Demo de Streamlit | puerto 8501, `--server.address=0.0.0.0`, sin montajes |
| `app` | `rag-normainst:dev` | CLI, ingesta, evaluación | perfil `cli`; monta `chroma/`, `eval/`, `data/` |
| `db` | `pgvector/pgvector:0.8.7-pg18` | Postgres + pgvector | volumen `pgdata`, `127.0.0.1:5432`, healthcheck |
| `pgadmin` | `dpage/pgadmin4:9` | Visor web de la base | perfil `tools`, `127.0.0.1:5050` |

Herramientas de compose que aparecieron:
- **Bloque común `x-rag-env` con `&` y `*`**: la configuración compartida se escribe una vez.
- **`depends_on` con `condition: service_healthy`**: la app espera a que Postgres **responda**, no a que el contenedor exista.
- **Perfiles (`profiles`)**: un servicio con perfil no arranca con `up`; sí al nombrarlo (`docker compose run app`, `up -d pgadmin`).
- **`configs` con `content`**: un fichero generado por compose con variables del `.env` (el `servers.json` de pgAdmin).
- **Rutas relativas** (`./chroma`): igual en cmd y en PowerShell.
- `down` borra contenedores y red; **los volúmenes no** (salvo `down -v`). Tampoco para servicios con perfil: `docker compose --profile tools down`.

Órdenes: `build` · `up` / `up -d` · `run --rm app <orden>` · `exec db psql …` · `ps` · `logs` · `down`.

---

## 7. Postgres + pgvector

- **Imagen de terceros:** no hay Dockerfile, se configura con variables (`POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`).
- **Esas variables solo actúan la primera vez**, con el volumen vacío. Cambiar el usuario después en el `.env` no cambia nada.
- **Secretos en `.env`** (en `.gitignore`), con `${POSTGRES_PASSWORD:?mensaje}`: si falta, compose se para en lugar de arrancar sin contraseña.
- **Postgres 18 cambió la ruta del volumen** a `/var/lib/postgresql` (antes `.../data`). Con la ruta antigua el contenedor no arranca.
- **Puerto solo en `127.0.0.1`:** accesible desde tu PC, no desde tu red local.
- **Healthcheck** con `pg_isready` cada 5 s (`$$` para que la variable la lea el shell del contenedor y no compose).

Comprobado: extensión `vector` 0.8.7; la app resuelve `db` por DNS; una tabla de prueba sobrevive a `down` y `up`.

### 7.1 Chroma frente a Postgres

| | Chroma embebido | Postgres + pgvector |
| --- | --- | --- |
| Qué es | Librería dentro de tu proceso, como SQLite | Servidor; los demás le hablan por la red |
| Metadatos | Sin nulos ni listas, filtros básicos | Columnas de verdad, SQL completo |
| Acceso | Cada proceso abre la carpeta | Varios servicios a la vez, transacciones, permisos |
| Encaja en | Prototipos, una sola app, datos regenerables | Empresa con Postgres, filtros SQL, búsqueda híbrida |

---

## 8. La migración

`pgstore.py`:

- **Tabla `chunks_e5_base`**, una por modelo, con `embedding vector(768) NOT NULL`: Postgres **rechaza** vectores de otra dimensión, así que no se pueden mezclar modelos.
- **Metadatos como columnas** (`doc`, `part`, `unit`, `page_start`, `refs text[]`…). Se deshacen las limitaciones de Chroma: `-1` → `NULL`, `""` → `NULL`, `"a,b"` → array.
- **`migrate`** copia los vectores de Chroma **sin recalcularlos**, en **una transacción** (`TRUNCATE` + `executemany`) e **idempotente**.
- **Búsqueda exacta, sin índice HNSW:**

```sql
SELECT id, unit, title, page_start, text, 1 - (embedding <=> %(q)s) AS score
FROM chunks_e5_base
ORDER BY embedding <=> %(q)s
LIMIT %(k)s;
```

`<=>` es la distancia coseno de pgvector; similitud = 1 − distancia, como en Chroma. Con 417 filas, escaneo completo en milisegundos, **exacto y determinista**. Con cientos de miles se añadiría `CREATE INDEX … USING hnsw (embedding vector_cosine_ops)`.

- **Conexión por las variables de libpq** (`PGHOST`, `PGUSER`, `PGPASSWORD`, `PGDATABASE`): `psycopg.connect()` sin argumentos. Sin contraseñas en el código y sin URL que se rompa con `@` o `:`.
- **Nombre de tabla con `sql.Identifier`**: los valores van como parámetros (`%s`); un nombre de tabla no puede, y pegarlo con un f-string abre la puerta a la inyección SQL.
- **Misma interfaz:** `BaseRetriever` (modelo, `embed_query`, `search_with_lookup`) y dos implementaciones, `Retriever` (Chroma) y `PgRetriever`. `make_retriever()` elige con `VECTOR_STORE`. Pipeline, demo y evaluación no saben cuál tienen delante. Es lo que LangChain llama `VectorStore`, visto por dentro.

---

## 9. Resultados

| Medida (9/12/2026, mismo día, mismo índice) | Chroma (HNSW) | pgvector (exacta), en Docker |
| --- | --- | --- |
| `pgstore check`: listas iguales a NumPy (top 5) | — | 42/42, diferencia máx. 2,1·10⁻⁷ |
| Listas idénticas hasta k = 10 | — | 42/42 |
| hit@5 · recall@5 · MRR | 0,89 · 0,88 · 0,72 | 0,89 · 0,88 · 0,72 |
| Generación: correctas · completas | — | 0,79 · 0,76 (baseline v0: 0,76 · 0,74) |
| Inventa cuando no hay respuesta | — | 0/6 |

- La diferencia 2,1·10⁻⁷ viene de pasar de `float64` (Chroma) a `float32` (pgvector): ocho órdenes de magnitud menor que la distancia más pequeña entre dos chunks seguidos.
- Frente al 1/12, **solo cambia q07** (la definición de «met»), que HNSW encontraba unos días y otros no. Con búsqueda exacta ya no puede desaparecer. **La métrica sube porque es estable, no porque el sistema sea mejor.**
- 32/42 respuestas idénticas palabra por palabra a la baseline; el resto, ruido de redacción de Ollama.
- **Comprobado como un clon nuevo:** ingesta completa dentro de Docker desde el PDF (417 chunks, embeddings recalculados en Linux) y las mismas 42 listas.

---

## 10. Decisión (ADR-010)

**Postgres + pgvector con búsqueda exacta; Chroma queda como alternativa** (`VECTOR_STORE=chroma`, por defecto fuera de Docker) y como referencia de `pgstore check`.

### Cuándo SÍ

- La organización ya usa Postgres.
- La búsqueda se combina con filtros y uniones en SQL (Fase 5: texto completo y metadatos).
- Varios servicios comparten los datos (app, interfaz, API de la Fase 4).

### Cuándo NO

- Unos cientos o miles de vectores consultados por un solo proceso: NumPy o Chroma embebido bastan.
- Decenas de millones de vectores con mucho tráfico: base vectorial especializada o servicio gestionado.

### Cómo sabremos si era un error

Si la búsqueda exacta deja de tardar milisegundos (habrá que medir a partir de unas decenas de miles de filas), se añade HNSW y se mide su recall contra la exacta. Si las fases 5 y 6 nunca usan SQL, el servidor habrá sido un coste sin beneficio.

---

## 11. Errores típicos (los que pasaron de verdad)

1. **`%cd%` en PowerShell** (o `${PWD}` en cmd): Docker lo tomó por el **nombre de un volumen**. A la izquierda de `-v`, una ruta = bind mount; un nombre = volumen con nombre.
2. **Orden partida al pegar** en dos líneas: continuación con `` ` `` (PowerShell) o `^` (cmd).
3. **`role "rag" does not exist`:** el `.env` decía otro usuario; `-U` debe coincidir con el que se creó la primera vez.
4. **Comillas pegadas en la interfaz:** 1 token más y similitudes distintas (0,892 frente a 0,896). En la terminal el shell quita las comillas; en la interfaz son texto. Apuntado para la Fase 5: normalizar la pregunta.
5. **83 s la primera respuesta:** arranque en frío de Ollama (descarga el modelo tras 5 min sin uso), no Docker. La segunda, 19 s.
6. **`Network … Resource is still in use` al hacer `down`:** pgAdmin (con perfil) seguía conectado a la red.
7. **El reloj del contenedor va en UTC:** se nota en los nombres de los ficheros de `eval/results/`.

Y los que se evitaron avisando antes: torch con CUDA, copiar el código antes que las dependencias, `localhost` fijo en el código, sin `.dockerignore`, ruta antigua de Postgres, contraseña en el compose.

---

## 12. Cómo sabría que funciona

1. **Una pregunta, dentro y fuera:** mismos chunks y mismas puntuaciones (`retrieve --compare`).
2. **El almacén, contra la búsqueda exacta:** `pgstore check` 42/42.
3. **La evaluación completa, el mismo día**, cambiando solo el almacén, mirando **qué preguntas** cambian y por qué.
4. **Persistencia:** un dato sobrevive a `docker compose down` y `up`.
5. **Como un clon nuevo:** reconstruir todo desde el PDF dentro de Docker y obtener lo mismo.

---

## 13. Glosario rápido

| Término | Significado |
| --- | --- |
| Imagen / contenedor | Plantilla de solo lectura / instancia en marcha |
| Capa | Resultado de una instrucción del Dockerfile, guardado en caché |
| Digest | Huella `sha256` que identifica una imagen exacta |
| Bind mount | Carpeta del anfitrión montada en el contenedor |
| Volumen con nombre | Almacenamiento gestionado por Docker que sobrevive al contenedor |
| WSL2 | VM ligera de Linux en Windows donde corre Docker Desktop |
| `host.docker.internal` | Nombre del anfitrión visto desde un contenedor |
| Lockfile | Versiones exactas de todo el árbol de dependencias |
| Constraints | Restricciones de versión que no añaden paquetes |
| Healthcheck | Comprobación periódica de que un servicio está listo |
| Perfil (compose) | Servicio que solo arranca si se pide |
| pgvector | Extensión de Postgres: tipo `vector` y operadores de distancia |
| `<=>` | Distancia coseno en pgvector |
| libpq | Librería cliente de Postgres; sus variables `PG*` configuran la conexión |
| Idempotente | Ejecutarlo dos veces deja el mismo resultado que una |

---

## 14. Preguntas de repaso

1. ¿Por qué se metió primero el RAG tal cual en Docker y solo después se cambió la base de datos?
2. ¿Qué se pierde al borrar un contenedor y qué no?
3. ¿Por qué Docker en Windows necesita WSL2?
4. ¿Qué aporta un lockfile frente a `pyproject.toml`, y por qué se generó dentro de un contenedor Linux?
5. ¿Qué capas se rehacen si cambias una línea de `generate.py`? ¿Y si cambias el lock?
6. ¿Por qué el modelo e5 va dentro de la imagen? ¿Qué se gana y qué cuesta?
7. Desde el contenedor `app`, ¿cómo se llega a Postgres y cómo a Ollama? ¿Por qué no sirve `localhost`?
8. ¿Para qué sirve el healthcheck si `depends_on` ya ordena el arranque?
9. ¿Por qué los datos de Postgres van en un volumen con nombre y no en una carpeta de `F:`?
10. ¿Por qué se copiaron los vectores de Chroma en lugar de recalcularlos?
11. ¿Por qué búsqueda exacta y no HNSW? ¿Cuándo cambiarías de opinión?
12. Chroma 0,861 el 1/12 y pgvector 0,889 hoy: ¿ha mejorado el sistema?
13. ¿Por qué el nombre de la tabla se compone con `sql.Identifier` y los valores con `%s`?
14. ¿Cuándo NO usarías Docker, ni compose, ni una base vectorial?

<details>
<summary>Respuestas breves</summary>

1. Un cambio cada vez: si algo sale distinto, se sabe qué lo causó.
2. Se pierde lo escrito en su capa; la imagen y los volúmenes se conservan.
3. Los contenedores comparten el núcleo, que debe ser Linux; WSL2 aporta ese núcleo en una VM ligera.
4. Versiones exactas de todo el árbol, para que la imagen sea reproducible; resuelto en Linux porque algunos paquetes cambian por plataforma (torch, uvloop).
5. Solo `COPY src/` (y las de después). Si cambia el lock: `pip install` y todas las siguientes, también la del modelo.
6. Arranque inmediato, sin internet y reproducible; cuesta 1,1 GB más de imagen.
7. `db:5432` (DNS de compose) y `host.docker.internal:11434`; `localhost` es el propio contenedor.
8. Arrancado no es lo mismo que listo: el healthcheck espera a que Postgres acepte conexiones.
9. Rendimiento (la frontera Windows↔Linux) y evitar problemas de permisos; además sobrevive a borrar el contenedor.
10. Para que solo cambiara el almacén y cualquier diferencia fuera culpa suya.
11. Con 417 filas es igual de rápida y determinista; cambiaría cuando el escaneo deje de tardar milisegundos, midiendo el recall de HNSW.
12. No: solo cambia q07, que HNSW perdía algunos días; la métrica es estable, no mejor.
13. Un identificador no puede ir como parámetro; componerlo con texto abriría la inyección SQL.
14. Docker: un script solo tuyo en tu máquina. Compose: un único contenedor ocasional. Base vectorial: pocos miles de vectores y un solo proceso (NumPy basta).

</details>
