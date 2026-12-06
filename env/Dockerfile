# Build from the repository root: docker build --platform linux/amd64 -f env/Dockerfile .
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04@sha256:ac55d124da4882b497f732d8dfd9a702d5447a5f29d08d56da6f64f0a1eb34bc
ENV VIRTUAL_ENV=/opt/closed-loop-venv
ENV PATH="/opt/closed-loop-venv/bin:$PATH"
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3.12 python3.12-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 -c 'import sys; assert sys.version_info[:3] == (3, 12, 3)' \
    && python3.12 -m venv "$VIRTUAL_ENV"
WORKDIR /opt/closed-loop
COPY env/gpu-linux-x86_64.lock /tmp/gpu.lock
RUN python -m pip install --require-hashes --only-binary=:all: -r /tmp/gpu.lock
COPY LICENSE LICENSE-DATA ./
COPY pde_control ./pde_control
COPY configs ./configs
COPY reproduce ./reproduce
ENV PYTHONPATH=/opt/closed-loop
