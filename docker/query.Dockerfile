# Build context: repository root (see docker-compose.yml).
FROM python:3.12-slim

WORKDIR /app

# Pinned dependencies first: this layer is rebuilt only when the lockfile changes.
COPY requirements/query.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

# Unprivileged user: the query service writes nothing to disk.
RUN useradd --uid 1000 --create-home app
USER app

# Inside a container the servers must listen on every interface. Publish the
# ports on 127.0.0.1 only (docker-compose.yml does).
ENV MCP_HOST=0.0.0.0 REST_HOST=0.0.0.0

CMD ["work-memory-query"]
