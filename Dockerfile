# Dockerfile del proyecto RAG (Fase 3; dos destinos desde la Fase 4).
#
# MULTI-STAGE: un solo fichero con varias etapas ("FROM ... AS nombre"). Cada etapa
# puede partir de otra, y al construir se elige cuál con --target (o "target:" en el
# compose). Aquí salen DOS imágenes de una base común:
#   ui       la interfaz de Streamlit: solo Streamlit, httpx y el cliente de la API.
#            Sin torch ni el modelo e5: unos cientos de MB.
#   backend  el RAG completo (torch, e5, Postgres, Ollama): la API y la línea de órdenes.
#            Es la ÚLTIMA etapa: "docker build ." sin --target construye esta, como antes.
#
# Orden de las capas en cada etapa: de lo que menos cambia (sistema, librerías,
# modelo) a lo que más (código). Así, cambiar una línea de src/ solo rehace la última capa.

# ======================= Etapa base: común a las dos imágenes =======================
# Debian mínimo con Python 3.12, la misma con la que se generaron los lockfiles.
# Fijada por digest (versión exacta e inmutable), no solo por el tag, que se mueve.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base

# PYTHONDONTWRITEBYTECODE: no crear .pyc (no sirven en un contenedor).
# PYTHONUNBUFFERED: los print salen al momento en "docker logs", sin esperar a llenar el búfer.
# PIP_NO_CACHE_DIR / PIP_DISABLE_PIP_VERSION_CHECK: pip no guarda descargas en la imagen ni busca versiones nuevas.
# PYTHONPATH: dónde está nuestro paquete (src layout), sin necesidad de "pip install .".
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

# Usuario sin privilegios: la app no se ejecuta como root. --uid 1000 es el primer usuario normal.
RUN useradd --create-home --uid 1000 app
WORKDIR /app

# ======================= Etapa ui: la interfaz (ligera) =======================
FROM base AS ui

# Capa 1: dependencias. requirements-ui.lock es un subconjunto de requirements.lock
# con las MISMAS versiones (se genera con -c requirements.lock).
COPY requirements-ui.lock .
RUN pip install -r requirements-ui.lock

# Capa 2: código. De nuestro paquete, SOLO el cliente de la API: copiar src/ entero
# no rompería nada, pero dejaría en la imagen código que aquí no puede ejecutarse.
COPY src/rag_normainst/__init__.py src/rag_normainst/api_client.py ./src/rag_normainst/
COPY demo/ ./demo/

USER app
EXPOSE 8501
# --server.address=0.0.0.0: escucha en todas las interfaces (con el valor por defecto
#   solo aceptaría conexiones desde DENTRO del contenedor: la trampa de localhost).
# --server.headless=true: no intenta abrir un navegador. Sin estadísticas de uso.
CMD ["streamlit", "run", "demo/app.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]

# ======================= Etapa backend: el RAG completo =======================
FROM base AS backend

# HF_HOME: dónde guarda Hugging Face el modelo (fuera de la carpeta del usuario, para controlarlo).
ENV HF_HOME=/opt/hf
RUN mkdir -p /opt/hf && chown app:app /opt/hf

# Capa 1: dependencias (lenta, cambia poco). Se copia SOLO el lock: mientras no
# cambie, Docker reutiliza esta capa de la caché. El lock ya incluye
# --extra-index-url del índice CPU de PyTorch (torch==2.15.0+cpu, sin CUDA).
COPY requirements.lock .
RUN pip install -r requirements.lock

# Capa 2: modelo de embeddings (grande, cambia casi nunca). Se descarga una vez al
# construir, como usuario app (dueño de /opt/hf). Después, modo sin conexión: en
# ejecución nunca se consulta a Hugging Face.
USER app
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-base', device='cpu')"
ENV HF_HUB_OFFLINE=1

# Capa 3: código (rápida, cambia a menudo). Lo copia root (por defecto en COPY):
# el usuario app lo puede leer pero no modificar. La demo ya no va aquí: es de la imagen ui.
COPY src/ ./src/

# Puerto de la API. EXPOSE solo DOCUMENTA el puerto: quien lo abre hacia tu PC
# es "ports" en el compose (o -p en docker run).
EXPOSE 8000

# Orden por defecto: la API. --host 0.0.0.0 por la misma razón que Streamlit.
# La línea de órdenes sigue disponible sustituyendo la orden:
#   docker compose run --rm app python -m rag_normainst.pipeline "pregunta"
CMD ["uvicorn", "rag_normainst.api:app", "--host", "0.0.0.0", "--port", "8000"]
