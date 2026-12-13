FROM docker.io/rocm/dev-ubuntu-24.04@sha256:3db551c4e1229aac1857ac44fcb6141bb749f41348eb572452f11279153c13c3 AS build
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build libnuma-dev && rm -rf /var/lib/apt/lists/*
COPY --from=llama . /src-llama/
WORKDIR /src
COPY . .
RUN cmake -S . -B /build -GNinja -DCMAKE_BUILD_TYPE=Release \
     -DMAYA_DS4_HIP_EXPERT_REFERENCE=ON -DMAYA_ENABLE_HIP=ON -DMAYA_PREFILL_MMQ=ON \
     -DMAYA_NATIVE_EXPERTS=ON -DMAYA_PORTABLE=ON -DMAYA_BUILD_TESTS=ON \
     -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
     -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DMAYA_GGML_DIR=/src-llama \
    && cmake --build /build --target maya-ds4-hip-expert --parallel 4
FROM scratch
COPY --from=build /build/maya-ds4-hip-expert /

