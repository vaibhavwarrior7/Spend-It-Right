FROM python:3.10-slim

WORKDIR /app

# Zero pip installs needed! app/server.py uses only Python's standard library
# and loads precomputed real-model snapshots from cache/ in < 1 second.
COPY app ./app
COPY cache ./cache
COPY results ./results
COPY data_summary.json ./

ENV HOST=0.0.0.0
ENV PORT=8000
EXPOSE 8000

CMD ["python", "-u", "app/server.py"]
