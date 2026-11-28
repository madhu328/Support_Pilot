FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY static static
RUN useradd -m support && mkdir /data && chown support /data
USER support
ENV SUPPORT_DB=/data/support.db
EXPOSE 7860
CMD ["sh","-c","exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]

