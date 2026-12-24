FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d

WORKDIR /app

COPY pyproject.toml README.md ./

# Install third-party dependencies before copying source so rebuilds reuse this layer.
RUN python -c 'import subprocess, sys, tomllib; deps = tomllib.load(open("pyproject.toml", "rb"))["project"]["dependencies"]; subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", *deps])'

COPY src ./src
COPY home_energy_agent/run.sh /run.sh

RUN pip install --no-cache-dir --no-deps . \
    && chmod a+x /run.sh

EXPOSE 8099

CMD ["/run.sh"]
