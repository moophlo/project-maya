FROM ubuntu:24.04 AS build
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    cmake ninja-build g++ libvulkan-dev glslang-tools spirv-tools && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN cmake -S . -B /build -GNinja -DCMAKE_BUILD_TYPE=Release -DMAYA_DS4_VULKAN_EXPERT_ONLY=ON \
    -DMAYA_EXPERT_SPV=/opt/maya/expert.spv && cmake --build /build --parallel 2

FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3 libvulkan1 mesa-vulkan-drivers && rm -rf /var/lib/apt/lists/*
COPY --from=build /build/src/ds4/vulkan/maya-ds4-* /usr/local/bin/
COPY --from=build /build/src/ds4/vulkan/expert.spv /opt/maya/expert.spv
COPY tools/ds4/vulkan_expert.py /opt/maya/
COPY LICENSE /opt/maya/licenses/Maya
COPY third_party/ggml/LICENSE /opt/maya/licenses/ggml
ENTRYPOINT ["maya-ds4-vulkan-expert"]

