ARG BASE_IMAGE=tensorflow/tensorflow:2.13.0-gpu-jupyter
FROM ${BASE_IMAGE}

# Build arguments for user permissions (passed from build.bash)
ARG UID=1000
ARG GID=1000

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsm6 \
    libxext6 \
    ffmpeg \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user matching host UID/GID
RUN groupadd -g ${GID} usergroup || true && \
    useradd -m -u ${UID} -g ${GID} -s /bin/bash user || true

WORKDIR /workspace
ENV PYTHONPATH=/workspace

COPY requirements.txt .

RUN pip install --no-cache-dir \
    notebook==6.5.4 \
    jupyter_http_over_ws \
    -r requirements.txt

RUN jupyter serverextension enable --py jupyter_http_over_ws

USER user

CMD ["jupyter", "notebook", \
     "--ip=0.0.0.0", \
     "--port=8888", \
     "--no-browser", \
     "--NotebookApp.allow_remote_access=True", \
     "--NotebookApp.allow_origin='https://colab.research.google.com'", \
     "--NotebookApp.port_retries=0"]
