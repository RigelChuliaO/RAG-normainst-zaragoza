# Fase 0 · Repositorio y esqueleto

> Apuntes de estudio del proyecto *RAG sobre el RITE*. Fase terminada (9/9 tareas, 2 h).
> Commits: `fb7c187`, `da61f7d`, `20eb566`. Decisiones: ADR-001, ADR-002, ADR-003.

---

## 0. Idea central de la fase

Antes de escribir una línea de RAG hay que decidir **dónde vive el código, cómo se instala y qué no debe salir nunca del ordenador**. Parece burocracia, pero tres errores de esta fase son de los que no tienen arreglo fácil después:

1. Subir un secreto (una clave de API) a un repositorio público.
2. Subir documentos con derechos de autor (normas UNE).
3. Montar un entorno que no se puede reproducir en otra máquina (ni en un contenedor).

```
            ┌──────────────── Lo que sí va al repositorio ────────────────┐
            │ código (src/), pruebas (tests/), pyproject.toml, README,    │
            │ registro de decisiones, .gitignore, .gitattributes, LICENSE │
            └─────────────────────────────────────────────────────────────┘
            ┌──────────────── Lo que NUNCA va al repositorio ─────────────┐
            │ .env (claves), PDFs de normativa (data/raw/*), índices       │
            │ generados (chroma/), modelos descargados                     │
            └─────────────────────────────────────────────────────────────┘
```

---

## 1. Secretos fuera del código: `.env` y `.gitignore`

**Concepto.** Las credenciales (claves de API, contraseñas, URLs privadas) se guardan en un fichero `.env` que lee el programa al arrancar, y ese fichero se declara en `.gitignore` para que Git lo ignore.

**Por qué desde el primer commit.** Git guarda **toda la historia**. Si un secreto entra en un commit y después se borra, sigue estando en la historia y cualquiera que clone el repositorio puede recuperarlo. Borrarlo de verdad exige reescribir la historia (y rotar la clave, porque hay que darla por comprometida). Es mucho más barato no dejarlo entrar nunca.

**En el proyecto:**

```gitignore
.env
data/raw/*
!data/raw/.gitkeep     # excepción: la carpeta existe en el repo, su contenido no
```

- `data/raw/*` ignora los PDFs de normativa.
- `!data/raw/.gitkeep` es una **excepción** (el `!` niega la regla): Git no guarda carpetas vacías, así que se mete un fichero vacío para que la carpeta exista al clonar.

**Truco de comprobación:** `git status -uall` muestra fichero a fichero lo que va a entrar en el commit. Revisarlo antes de cada commit es el hábito que evita sustos.

---

## 2. Derechos de autor del corpus

| Fuente | ¿Libre? | ¿Se sube al repo? |
| --- | --- | --- |
| Textos del BOE (RITE, REBT…) | Sí, acceso libre | No hace falta: se sube el código que lo descarga/ingiere |
| Documentos básicos del CTE | Sí | Igual que el BOE |
| Normas UNE | **No**: de pago y protegidas | **Nunca**, ni siquiera en el corpus |

El repositorio contiene el **código de ingesta**, no los documentos. Quien clone el proyecto descarga el PDF del BOE y ejecuta la ingesta. Así el proyecto es reproducible sin redistribuir nada.

---

## 3. Entornos de Python: el problema de «¿qué Python estoy usando?»

**Concepto.** Un *entorno* es un intérprete de Python con su propia carpeta de paquetes. Sirve para que cada proyecto tenga sus versiones sin pisar las de otro.

**Error vivido en el proyecto:** la primera instalación acabó en el Python 3.13 del sistema (que estaba en el PATH), no en el del proyecto. Se detectó así:

```bash
python -c "import sys; print(sys.executable)"   # ¿qué intérprete se está ejecutando?
python -m pip show sentence-transformers        # ¿dónde está instalado el paquete?
```

**Regla práctica:** instalar siempre con `python -m pip ...` en lugar de `pip ...`. Con `python -m pip`, el pip que se ejecuta es el **del mismo Python** que va a ejecutar el código. Con `pip` a secas, puede ser otro distinto que esté antes en el PATH.

### Opciones que se compararon (ADR-003)

| Opción | Ventaja | Inconveniente |
| --- | --- | --- |
| Entorno conda completo (`environment.yml`) | Gestiona binarios no-Python (CUDA) | Las imágenes Docker casi nunca usan conda → dependencias declaradas dos veces |
| venv/conda + pip + `pyproject.toml` | Es el estándar de Python y lo que usa un Dockerfile | Hace falta un intérprete de la versión correcta |
| uv + `pyproject.toml` + lockfile | Rápido y reproducible de serie | Otra herramienta que aprender en ese momento |

**Decisión:** conda **solo** pone el intérprete (Python 3.12); todas las dependencias van en `pyproject.toml` y se instalan con pip. Nunca `conda install` en este entorno.

**Por qué 3.12 y no la última:** las librerías de IA (torch, sentence-transformers, chromadb) tardan meses en dar soporte a cada versión nueva de Python.

**Por qué esta separación:** entre el portátil y el contenedor solo cambiará **de dónde sale el intérprete** (conda en local, la imagen `python:3.12-slim` en Docker). La lista de dependencias y la orden de instalación son las mismas. No hay nada que traducir.

---

## 4. `pyproject.toml`: el DNI del paquete

Es el fichero estándar (PEP 621) que describe un proyecto de Python: nombre, versión, versión de Python exigida, dependencias y dependencias opcionales.

```toml
[project]
name = "rag-normainst"
requires-python = ">=3.12"
dependencies = ["pymupdf", "sentence-transformers", "chromadb", "openai"]

[project.optional-dependencies]
dev = ["pytest"]                                   # solo para desarrollar
langchain = ["langchain-core", "langchain-chroma", "langchain-ollama"]   # Fase 2B
demo = ["streamlit"]                               # demo de chat
```

**Dependencias opcionales (*extras*).** Permiten instalar solo lo que hace falta:

```bash
python -m pip install -e ".[dev]"               # núcleo + pytest
python -m pip install -e ".[dev,langchain]"     # además, LangChain
```

### Rangos frente a versiones exactas (pendiente de la Fase 3)

`pyproject.toml` declara **rangos** («chromadb, la que sea compatible»). Eso significa que instalar hoy y dentro de tres meses puede dar versiones distintas. Para reproducir exactamente un entorno hace falta un **lockfile**: un fichero generado con la versión exacta de cada paquete, incluidas las dependencias de las dependencias. Se deja para la Fase 3, cuando haya una imagen Docker que reproducir.

> **Idea para recordar:** `pyproject.toml` dice *qué necesito*; el lockfile dice *qué tenía exactamente cuando funcionó*.

---

## 5. *src layout* e instalación editable

```
RAG/
├── src/
│   └── rag_normainst/      ← el paquete
│       ├── ingest/
│       ├── embeddings.py
│       └── ...
├── tests/
└── pyproject.toml
```

**Concepto.** En el *src layout* el paquete vive dentro de `src/`, no en la raíz. Consecuencia: desde la raíz del repo **no se puede importar** el paquete por accidente; hay que instalarlo.

**¿Por qué eso es bueno?** Porque obliga a que la instalación funcione. Si falta un fichero en el empaquetado o una dependencia en `pyproject.toml`, el error aparece **en tu portátil**, no dentro del contenedor el día de la demo.

**Instalación editable** (`pip install -e .`): pip no copia el código, sino que apunta a la carpeta `src/`. Los cambios en el código se ven al momento, sin reinstalar. Solo hay que reinstalar si cambian las **dependencias** de `pyproject.toml`.

---

## 6. `.gitattributes`: finales de línea

Windows termina las líneas con `CRLF` (`\r\n`) y Linux/macOS con `LF` (`\n`). Si no se fija, un mismo fichero puede aparecer «cambiado entero» al pasar de un sistema a otro, y los scripts de shell con `CRLF` fallan dentro de un contenedor Linux. `.gitattributes` obliga a guardar `LF` en el repositorio. Importará en la Fase 3 (Docker = Linux).

---

## 7. Licencia MIT

Un repositorio público sin licencia **no** es libre: por defecto, nadie tiene permiso para reutilizar el código. La MIT es la más permisiva habitual: cualquiera puede usarlo, también comercialmente, siempre que conserve el aviso de copyright. La licencia cubre **el código**, no la normativa.

---

## 8. Registro de decisiones (ADR)

**ADR = Architecture Decision Record.** Un fichero (`docs/decisions.md` y su versión en español) con una entrada por decisión importante. Formato usado en el proyecto:

```
## ADR-00X · Título de la decisión
Fecha · Estado (aceptada / sustituida…)
Contexto.     ¿Qué problema hay y qué restricciones?
Opciones.     Lo que se consideró, con sus compromisos.
Decisión.     Lo que se eligió.
Por qué.      El argumento.
Cómo sabremos si era un error.   ← la parte que casi nadie escribe
```

**Por qué es el diferenciador.** Un README dice *qué* hiciste. Un ADR dice *por qué*, *qué descartaste* y *qué evidencia te haría cambiar de opinión*. Eso es criterio de ingeniería, y es lo que se pregunta en una entrevista senior.

### Las tres decisiones de la Fase 0

| ADR | Decisión | Idea clave |
| --- | --- | --- |
| 001 | Python llano primero, LangChain después | Los valores por defecto del framework esconden justo lo que hay que entender (troceado, prompt real, cómo elige el retriever) |
| 002 | Modelo de 3-4B en Q4 por la GPU de 4 GB | Un 7B en Q4 (~4-5 GB) no cabe y Ollama reparte capas con la CPU → lento. Consecuencia: caben pocos fragmentos en el prompt y el juez LLM será débil |
| 003 | Conda solo para el intérprete; pip + `pyproject.toml` | Misma declaración de dependencias en local y en Docker |

---

## 9. La GPU condiciona la arquitectura (ADR-002)

**Hardware:** NVIDIA GTX 1650, 4 GB de VRAM, de los que el escritorio de Windows ya ocupa unos 2.

```
  VRAM total 4 GB
  ┌──────────────┬───────────────────────────────┐
  │ Escritorio   │  Libre ≈ 2 GB                 │
  │ ≈ 2 GB       │  → pesos del LLM + KV cache   │
  └──────────────┴───────────────────────────────┘
```

- **Cuantización Q4:** guardar cada peso con 4 bits en lugar de 16. Un modelo de 4B pasa de ~8 GB a ~2-3 GB, perdiendo algo de calidad.
- **KV cache:** memoria que el modelo usa para «recordar» el prompt mientras genera. Crece con la longitud del prompt. Más fragmentos en el prompt = más VRAM.
- **Consecuencia de diseño:** como caben pocos fragmentos, la calidad del troceado y (más adelante) el re-ranking importan más.

---

## 10. Errores típicos de la fase

| Error | Cómo se evita |
| --- | --- |
| Instalar en otro Python | `python -m pip` y comprobar `sys.executable` |
| `.env` añadido tarde al `.gitignore` | En el **primer** commit |
| Subir los PDFs | `data/raw/*` ignorado |
| Ejecutar scripts con argumentos con el botón ▶ de VS Code | Usar la terminal (`python -m ...`) o F5 con `launch.json` |
| Pensar que `pyproject.toml` fija versiones | Fija rangos: hace falta un lockfile |

---

## 11. Cuándo NO

- **Cuándo no hace falta un paquete instalable:** un script de un solo uso o un cuaderno exploratorio. En cuanto haya pruebas, varios módulos o un contenedor, sí.
- **Cuándo no basta pip:** si necesitas binarios que no son de Python y que pip no distribuye (ciertas versiones de CUDA, GDAL…). Ahí conda tiene sentido.
- **Cuándo no merece la pena un ADR:** decisiones reversibles en minutos (nombre de una variable). Sí para lo que cuesta deshacer o lo que alguien preguntará «¿por qué no X?».

---

## 12. Preguntas de repaso

1. ¿Por qué no basta con borrar un `.env` subido por error en el commit siguiente?
2. ¿Qué diferencia hay entre `pip install x` y `python -m pip install x`?
3. ¿Qué ventaja concreta da el *src layout* frente a tener el paquete en la raíz?
4. ¿Qué cambia entre el entorno local y el contenedor según la ADR-003, y qué no cambia?
5. ¿Para qué sirve un lockfile si ya existe `pyproject.toml`?
6. ¿Qué es la sección «Cómo sabremos si era un error» de un ADR y por qué es la más valiosa?
7. ¿Por qué la GPU de 4 GB hace que el troceado importe más?

<details>
<summary>Respuestas breves</summary>

1. Porque sigue en la historia de Git y cualquiera puede recuperarlo; hay que rotar la clave.
2. La segunda garantiza que pip instala en el mismo intérprete que ejecuta `python`.
3. Obliga a instalar el paquete, así que los errores de empaquetado salen en local.
4. Cambia de dónde sale el intérprete (conda frente a imagen Docker); no cambian la lista de dependencias ni la orden de instalación.
5. `pyproject.toml` da rangos; el lockfile, las versiones exactas que funcionaron.
6. Es la condición observable que haría revisar la decisión: la convierte en una hipótesis comprobable.
7. Caben pocos fragmentos en el prompt, así que cada uno tiene que ser justo la unidad correcta.

</details>
