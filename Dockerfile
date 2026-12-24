FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d

WORKDIR /app

COPY pyproject.toml README.md ./

# Install third-party dependencies before copying source so rebuilds reuse this layer.
RUN python -c 'import subprocess, sys, tomllib; deps = tomllib.load(open("pyproject.toml", "rb"))["project"]["dependencies"]; subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", *deps])'

COPY src ./src

RUN pip install --no-cache-dir --no-deps . \
    && useradd --system --uid 10001 --no-create-home appuser

USER appuser

EXPOSE 8099

ENTRYPOINT ["energy-advisor"]
CMD ["analyze", "--demo", "--no-llm"]
