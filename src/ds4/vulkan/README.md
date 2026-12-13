# Vulkan routed expert for Maya DeepSeek

This experimental target computes one routed FFN expert for one decode input. It accepts the same gate, up and down tensor bytes as the DS4 GGUF pack, including mixed IQ1_M, IQ2_XXS and IQ2_XS layers. The Vulkan device performs activation quantization in groups of 32, the gate and up projections, clamped SwiGLU, hidden quantization and the down projection. The existing ggml codebooks are shared with the scalar reference. The Vulkan shader decodes the original packed weights.

The executable takes an explicit PCI address for hardware or `software` for the CPU Vulkan driver used in CI. The initial implementation uses coherent, CPU-visible device-local buffers. It allocates storage for one expert and keeps weights resident between samples. A serving backend will also need attention, KV state, routing, expert placement and transfers, plus model-level output and concurrency tests.

## Reproduce the comparison

Build on Linux with CMake 3.24+, Vulkan headers, glslangValidator and spirv-val. The ABI uses little-endian floats and words.

```sh
cmake -S . -B build -GNinja -DCMAKE_BUILD_TYPE=Release -DMAYA_DS4_VULKAN_EXPERT_ONLY=ON
cmake --build build
python3 tools/ds4/vulkan_expert.py synthetic /tmp/expert --gate IQ1_M --down IQ2_XXS
bin=build/src/ds4/vulkan
"$bin/maya-ds4-expert-reference" /tmp/expert /tmp/cpu.f32
"$bin/maya-ds4-vulkan-expert" /tmp/expert /tmp/vk.f32 software 15
python3 tools/ds4/vulkan_expert.py compare /tmp/cpu.f32 /tmp/vk.f32
```

For checkpoint data use `vulkan_expert.py extract DEST --pack PACK --model MODEL_DIR --layer N --expert E --seed S` and supply the physical GPU's PCI address in place of `software`. The extractor reads the three weight ranges indexed in `tensors.txt`. A reproducible pseudorandom input exercises their full dimensions. No model data is included in the repository or published image.

An ordinary Maya HIP build with `MAYA_BUILD_TESTS=ON` and `MAYA_DS4_HIP_EXPERT_REFERENCE=ON` provides the `maya-ds4-hip-expert` target. It calls Maya's existing `gguf::q8_round`, `iq::gate_up` and `iq::down` kernels. Pass the same arguments as for the Vulkan executable and compare the results with the same Python command.

Each comparison checks the hidden vector and final output for finite values, relative L2 error and maximum error relative to the reference peak. Timings use three warmups followed by individual host submission-to-completion measurements. They exclude weight I/O, one-time uploads, pipeline setup and result readback. They measure microseconds per resident expert.

## Timing the optional kernels

After the iteration count, the probe accepts a variant. `baseline` is the default.
`specialized` fixes the GGUF format at pipeline creation. `fused` also combines
gate, up and SwiGLU. `packed` adds packed int8 activations and signed four-byte
dot products, and requires VK_KHR_shader_integer_dot_product. Use the same
fixture, device, and iteration count for each variant.

Append `--gpu-time` after the variant to measure the command buffer with device
timestamps. The ordinary run measures wall time from submission through fence
completion. Compare wall time across HIP and Vulkan. Compare device timestamps
across Vulkan variants. Each measurement excludes setup and weight upload.

The experimental `subgroup` path uses native subgroup reductions. `subgroup8` groups eight matrix rows in one workgroup. Both request full compute subgroups and a supported width as close to 32 as possible. `subgroup-q8` additionally fuses hidden quantization. Compare it separately since this changes the number of rows computed by each subgroup. `packed-lut` and `subgroup8-lut` precompute the signed INT8 codebook once. The expanded table uses 800 KiB and can be shared across experts. `subgroup8-words` loads a sub-block’s indices in whole words, extracting the four octets from registers. `subgroup8-words-lut` combines this with the expanded table. All variants read the same GGUF weight bytes.

The default wait blocks on a Vulkan fence. Append `--poll-us 100` to poll the fence for up to 100 microseconds before blocking. On Linux, ordinary timing runs also report average submitting-thread CPU time per call, including three warmups and the cost of emitting the samples. Collect device timestamps in a separate run.
