# syntax=docker/dockerfile:1
ARG BASE=docker.io/moophlo/strata-rocm-r9700@sha256:c6d777f5aee217b2fed186ff7619ca7708f2549423ed316ea852cff983b2e40d
FROM ${BASE} AS builder
USER root
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends build-essential cmake ninja-build libnuma-dev libvulkan-dev glslang-tools spirv-tools && rm -rf /var/lib/apt/lists/*
COPY --from=llama . /work/llama/
WORKDIR /work/src
COPY . .
RUN g++ -std=c++17 -O2 -pthread -I src/ds4 tests/ds4_store_test.cpp -o /tmp/store-test && \
    /tmp/store-test /tmp tools/ds4/expert_sidecar.py
ARG SRC_REV
RUN --mount=type=cache,id=maya-routed-build-v1,target=/work/build \
    export PATH=/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH && \
    cmake -S . -B /work/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF \
      -DMAYA_NATIVE_EXPERTS=ON -DMAYA_PREFILL_MMQ=ON -DMAYA_PORTABLE=ON -DMAYA_DS4_ROUTED_VULKAN=ON \
      -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_PREFIX_PATH=/opt/rocm -DMAYA_GGML_DIR=/work/llama \
      -DMAYA_BUILD_ID="$SRC_REV" && cmake --build /work/build --target maya-ds4 routed-vulkan-check -j4 && \
    mkdir /build-products && cp /work/build/maya-ds4 /work/build/routed-vulkan-check /work/build/libmaya-routed-vulkan.so /work/build/routed-expert.spv /build-products/
FROM ${BASE}
USER root
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers && rm -rf /var/lib/apt/lists/*
COPY tools/ds4/expert_sidecar.py tools/ds4/expert_sidecar_tail.py /opt/maya/tools/
COPY --from=builder /build-products/maya-ds4 /opt/maya/bin/maya-ds4
COPY --from=builder /build-products/routed-vulkan-check /opt/maya/bin/routed-vulkan-check
COPY --from=builder /build-products/libmaya-routed-vulkan.so /opt/maya/lib/libmaya-routed-vulkan.so
COPY --from=builder /build-products/routed-expert.spv /opt/maya/routed-expert.spv
RUN cd /opt/maya && sha256sum bin/* lib/libmaya-routed-vulkan.so routed-expert.spv runtime/*.py > SHA256SUMS && /opt/maya/bin/maya-ds4 --version
