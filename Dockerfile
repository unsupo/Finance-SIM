FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    HOME=/home/appuser \
    PIP_NO_CACHE_DIR=1 \
    PATH="/home/appuser/.local/bin:${PATH}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /home/appuser \
    && chmod 777 /home/appuser \
    # Installs to $HOME/.local/bin (HOME is set above). docker-compose runs
    # this image as an arbitrary host UID:GID (bind-mount permission trick),
    # not the "appuser" this installs as, so keep it world-readable/executable.
    && curl -fsSL https://claude.ai/install.sh | bash \
    && chmod -R a+rX /home/appuser/.local

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ src/

RUN pip install --upgrade pip && pip install -e ".[dev]"

COPY . .

CMD ["python", "scripts/run_rounds.py"]
