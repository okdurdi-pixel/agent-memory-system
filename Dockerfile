FROM python:3.12-slim
WORKDIR /app
COPY recall ./recall
COPY tests ./tests
COPY demo.py README.md pyproject.toml ./
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
CMD ["python", "demo.py"]
