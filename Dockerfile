# The phone game with a trained model and the dashboard, for a server. See docker/README.md.
# Finds out which release this is, from the git tag. Only the answer goes into the image.
FROM python:3.13-slim AS version
RUN apt-get update && apt-get install -y --no-install-recommends git
COPY src/scopai/version.py /repo/src/scopai/
# The pattern lets the build go on without a .git folder, as in a downloaded release.
COPY .gi[t] /repo/.git/
ARG VERSION=
RUN if [ -f /repo/.git/HEAD ]; then mkdir -p /repo/.git/refs; else rm -rf /repo/.git; fi; \
    SCOPAI_VERSION="$VERSION" python /repo/src/scopai/version.py | tee /VERSION

FROM python:3.13-slim

# A C compiler, because think.c is compiled for the processor it runs on.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

RUN useradd --uid 10001 --create-home scopone \
    && mkdir /data /cache \
    && chown scopone /data /cache

WORKDIR /app
COPY src src
COPY scripts/play.py scripts/dashboard.py scripts/
COPY models /models
COPY --from=version /VERSION VERSION

ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    JAX_PLATFORMS=cpu XDG_CACHE_HOME=/cache
USER scopone
VOLUME /data
EXPOSE 8421 8422
STOPSIGNAL SIGINT
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8421/icon.png', timeout=4)"]

ENTRYPOINT ["python", "scripts/play.py", "--no-browser", "--host=0.0.0.0", "--runs=/data"]
CMD ["--model=/models/mixed1"]
