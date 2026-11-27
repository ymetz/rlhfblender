ARG PARENT_IMAGE=mambaorg/micromamba:1.5-jammy
FROM $PARENT_IMAGE
ARG PYTORCH_DEPS=cpuonly
ARG PYTHON_VERSION=3.12
ARG MAMBA_DOCKERFILE_ACTIVATE=1  # (otherwise python will not be found)

# Install Python 3.12 only via micromamba; install torch (CPU wheel) and opencv once via pip
# instead of downloading Conda's 4GB pytorch/nvidia/opencv stack and then overwriting it with pip.
RUN micromamba install -n base -y python=$PYTHON_VERSION pip -c conda-forge && \
    micromamba clean --all --yes

# System libraries for MuJoCo OSMesa rendering, ffmpeg video encoding, and Playwright's node driver.
USER root
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ffmpeg libosmesa6 libgl1 libglib2.0-0 libglfw3 libglew2.2 libatomic1 && \
    rm -rf /var/lib/apt/lists/*
USER $MAMBA_USER

ENV CODE_DIR=/home/${MAMBA_USER}
ENV DISPLAY=:99
ENV MUJOCO_GL=osmesa
ENV PYOPENGL_PLATFORM=osmesa
# Disable numba JIT compilation as it causes problems in the docker container
ENV NUMBA_DISABLE_JIT=1
ENV PYTHONPATH=${CODE_DIR}/rlhfblender
ENV PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu

# 1. Install Playwright and its Chromium browser/deps FIRST so code edits never re-download Chromium
RUN pip install --no-cache-dir playwright
USER root
RUN python -m playwright install-deps chromium && \
    rm -rf /var/lib/apt/lists/*
USER $MAMBA_USER
RUN python -m playwright install --only-shell chromium

# 2. Copy only package metadata + bundled local dependencies to cache all third-party pip packages
COPY --chown=$MAMBA_USER:$MAMBA_USER ./setup.py ${CODE_DIR}/rlhfblender/setup.py
COPY --chown=$MAMBA_USER:$MAMBA_USER ./rlhfblender/version.txt ${CODE_DIR}/rlhfblender/rlhfblender/version.txt
COPY --chown=$MAMBA_USER:$MAMBA_USER ./rlhfblender/__init__.py ${CODE_DIR}/rlhfblender/rlhfblender/__init__.py
COPY --chown=$MAMBA_USER:$MAMBA_USER ./multi-type-feedback/setup.py ${CODE_DIR}/rlhfblender/multi-type-feedback/setup.py
COPY --chown=$MAMBA_USER:$MAMBA_USER ./multi-type-feedback/dependencies/ ${CODE_DIR}/rlhfblender/multi-type-feedback/dependencies/
COPY --chown=$MAMBA_USER:$MAMBA_USER ./multi-type-feedback/train_baselines/ ${CODE_DIR}/rlhfblender/multi-type-feedback/train_baselines/

RUN cd ${CODE_DIR}/rlhfblender && \
    pip install --no-cache-dir --only-binary=av -e . && \
    pip install --no-cache-dir opencv-python-headless google-auth-oauthlib

# Install Box2D and pygame for LunarLander / 2D Gym environments (placed after main pip
# layer so existing Kaniko layer cache for Playwright and PyTorch is preserved).
USER root
RUN apt-get update && \
    apt-get install -y --no-install-recommends swig build-essential && \
    rm -rf /var/lib/apt/lists/*
USER $MAMBA_USER
RUN pip install --no-cache-dir "gymnasium[box2d]" pygame

# 3. Copy rapidly changing application code & configs LAST (rebuilds in ~10s when cached)
COPY --chown=$MAMBA_USER:$MAMBA_USER ./rlhfblender/ ${CODE_DIR}/rlhfblender/rlhfblender/
COPY --chown=$MAMBA_USER:$MAMBA_USER ./multi-type-feedback/ ${CODE_DIR}/rlhfblender/multi-type-feedback/
COPY --chown=$MAMBA_USER:$MAMBA_USER ./configs/ ${CODE_DIR}/rlhfblender/configs/

RUN cd ${CODE_DIR}/rlhfblender && \
    rm -rf ./multi-type-feedback/imitation && \
    pip install --no-cache-dir --no-deps \
        -e ./multi-type-feedback/dependencies/imitation \
        -e ./multi-type-feedback/dependencies/masksembles \
        -e ./multi-type-feedback/train_baselines \
        -e ./multi-type-feedback \
        -e .

WORKDIR ${CODE_DIR}/rlhfblender

CMD python rlhfblender/app.py