# syntax=docker/dockerfile:1
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS build
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates curl g++ glslang-tools libvulkan-dev spirv-tools && rm -rf /var/lib/apt/lists/*
# Use the same HIP ABI as the full Maya image. Only the headers and link libraries are needed.
COPY docker/routed-plugin-rocm.sha256 /tmp/sdk.lock
RUN set -eu; cd /tmp; while read -r hash path; do \
    file=${path##*/}; curl -fsSL --retry 3 "https://repo.radeon.com/rocm/apt/7.2.1/$path" -o "$file"; \
    echo "$hash  $file" | sha256sum -c -; dpkg-deb -x "$file" /; rm "$file"; done < sdk.lock
WORKDIR /src
COPY src/ds4/vulkan src/ds4/vulkan
COPY src/ik2 src/ik2
COPY third_party/ggml/ggml-common.h third_party/ggml/ggml-common.h
RUN set -eu; mkdir -p /out/lib /out/bin; \
    glslangValidator -V --target-env vulkan1.2 -DMAYA_DIRECT=1 -DMAYA_PACKED_DOT=1 -DMAYA_SUBGROUP=1 \
        src/ds4/vulkan/expert.comp -o /out/routed-expert.spv; \
    spirv-val --target-env vulkan1.2 /out/routed-expert.spv; \
    g++ -O3 -DNDEBUG -std=c++17 -fPIC -shared -pthread -D__HIP_PLATFORM_AMD__ \
        -DMAYA_ROUTED_SPV='"/opt/maya/routed-expert.spv"' -I/opt/rocm-7.2.1/include -Isrc/ik2 -Ithird_party/ggml \
        src/ds4/vulkan/runtime.cpp -L/opt/rocm-7.2.1/lib -lamdhip64 -lhsa-runtime64 -lvulkan \
        -Wl,-soname,libmaya-routed-vulkan.so -o /out/lib/libmaya-routed-vulkan.so; \
    g++ -O3 -DNDEBUG -std=c++17 -D__HIP_PLATFORM_AMD__ -I/opt/rocm-7.2.1/include \
        src/ds4/vulkan/runtime_check.cpp -L/out/lib -lmaya-routed-vulkan -L/opt/rocm-7.2.1/lib \
        -lamdhip64 -Wl,--allow-shlib-undefined,-rpath,/opt/maya/lib -o /out/bin/routed-vulkan-check
FROM scratch
COPY --from=build /out/ /
