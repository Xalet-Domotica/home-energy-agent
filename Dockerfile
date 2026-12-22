FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && useradd --system --uid 10001 --no-create-home appuser

USER appuser

ENTRYPOINT ["energy-advisor"]
CMD ["analyze", "--demo", "--no-llm"]
