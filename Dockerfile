# Dockerfile de la aplicación RAG (Fase 3).
# Orden de las capas: de lo que menos cambia (sistema, librerías, modelo) a lo que más (código).
# Así, cambiar una línea de src/ solo rehace la última capa.

# ---- Imagen base ----
# Debian mínimo con Python 3.12, la misma con la que se generó requirements.lock.
# Fijada por digest (versión exacta e inmutable), no solo por el tag, que se mueve.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# ---- Variables de entorno de la imagen ----
# PYTHONDONTWRITEBYTECODE: no crear .pyc (no sirven en un contenedor).
# PYTHONUNBUFFERED: los print salen al momento en "docker logs", sin esperar a llenar el búfer.
# PIP_NO_CACHE_DIR / PIP_DISABLE_PIP_VERSION_CHECK: pip no guarda descargas en la imagen ni busca versiones nuevas.
# HF_HOME: dónde guarda Hugging Face el modelo (fuera de la carpeta del usuario, para controlarlo).
# PYTHONPATH: dónde está nuestro paquete (src layout), sin necesidad de "pip install .".
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf \
    PYTHONPATH=/app/src

# ---- Usuario sin privilegios ----
# La app no se ejecuta como root. --uid 1000 es el primer usuario normal en Linux.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /opt/hf \
    && chown app:app /opt/hf

WORKDIR /app

# ---- Capa 1: dependencias (lenta, cambia poco) ----
# Se copia SOLO el lock: mientras no cambie, Docker reutiliza esta capa de la caché.
# El lock ya incluye --extra-index-url del índice CPU de PyTorch (torch==2.15.0+cpu, sin CUDA).
COPY requirements.lock .
RUN pip install -r requirements.lock

# ---- Capa 2: modelo de embeddings (grande, cambia casi nunca) ----
# Se descarga una vez al construir, como usuario app (dueño de /opt/hf).
# Después se activa el modo sin conexión: en ejecución nunca se consulta a Hugging Face.
USER app
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-base', device='cpu')"
ENV HF_HUB_OFFLINE=1

# ---- Capa 3: código (rápida, cambia a menudo) ----
# Lo copia root (por defecto en COPY): el usuario app lo puede leer pero no modificar.
COPY src/ ./src/
# La demo de Streamlit (servicio "ui" del compose). También es código: va en la última capa.
COPY demo/ ./demo/

# Puerto de Streamlit. EXPOSE solo DOCUMENTA el puerto: quien lo abre hacia tu PC
# es "ports" en el compose (o -p en docker run).
EXPOSE 8501

# ---- Orden por defecto ----
# Sin argumentos muestra la ayuda. Para preguntar:
#   docker run --rm -v "${PWD}/chroma:/app/chroma" rag-normainst:dev python -m rag_normainst.retrieve "pregunta"
CMD ["python", "-m", "rag_normainst.pipeline", "--help"]
