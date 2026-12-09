# Build context: repository root (see docker-compose.yml).
FROM python:3.12-slim

WORKDIR /app

# Pinned dependencies first: this layer is rebuilt only when the lockfile changes.
COPY requirements/ingestion.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# The chunker counts tokens with tiktoken, which downloads its vocabulary on
# first use. Fetch it at build time so a run needs no network for it.
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

# Unprivileged user. /app/data is the mount point of the sync state and the
# extraction cache: on Linux, the host folder must be writable by uid 1000.
RUN useradd --uid 1000 --create-home app && mkdir -p /app/data && chown app /app/data
USER app

ENV DATA_DIR=/app/data

ENTRYPOINT ["work-memory-ingest"]
