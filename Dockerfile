# AudioConverter container image.
# Base image already contains Python 3.11 + torch/torchaudio 2.5.1 built for CUDA 12.1.
# It also runs on machines without an NVIDIA GPU (on CPU, slower).
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    QTWEBENGINE_CHROMIUM_FLAGS=--no-sandbox

# ffmpeg: audio merge/encode; calibre: ebook-convert / ebook-meta for non-.txt inputs
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg calibre \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch/torchaudio come from the base image; install the rest
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -c "import nltk; nltk.download('punkt_tab', quiet=True)"

COPY . .

EXPOSE 7860
# Accept the XTTS-v2 model licence at run time: docker run -e COQUI_TOS_AGREED=1 ...
CMD ["python", "app.py"]
