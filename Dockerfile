# Official AmpereXceed Dockerfile (Ubuntu 22.04 glibc 2.35 + CUDA 12.9, sm_80 + sm_86)
# Build:
#   docker build -t amperexceed:latest .
# Run (OpenAI-compatible server on port 8080):
#   docker run --gpus all --rm -p 8080:8080 -v /path/to/models:/models \
#     amperexceed:latest serve /models/model.gguf --host 0.0.0.0 --port 8080

FROM nvidia/cuda:12.9.1-devel-ubuntu22.04 AS builder

ARG CX_CUDA_ARCH="80-real;86-real"
ARG BUILD_JOBS="4"
ARG VX_GIT_SHA="docker"

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates software-properties-common gpg-agent ninja-build python3 python3-pip \
    && add-apt-repository -y ppa:ubuntu-toolchain-r/test \
    && apt-get update && apt-get install -y --no-install-recommends g++-13 \
    && pip3 install --no-cache-dir "cmake>=3.28,<4.0" \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . /src

RUN cmake -S . -B /build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=g++-13 \
      -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
      -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \
      -DVX_CUDA=ON \
      -DCX_CUDA_ARCH="${CX_CUDA_ARCH}" \
      -DVX_NVCC_THREADS=1 \
      -DVX_WERROR=ON \
      -DVX_GIT_SHA="${VX_GIT_SHA}" \
    && cmake --build /build -j "${BUILD_JOBS}" \
    && cmake --install /build --prefix /opt/amperexceed

FROM nvidia/cuda:12.9.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/opt/amperexceed/bin:${PATH}" \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates python3 libcublas-12-9 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/amperexceed /opt/amperexceed

WORKDIR /models
EXPOSE 8080

ENTRYPOINT ["vx"]
CMD ["--help"]
