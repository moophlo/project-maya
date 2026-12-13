# Vulkan routed expert for Maya DeepSeek

This experimental target computes one routed FFN expert for one decode input. It accepts the same gate, up and down tensor bytes as the DS4 GGUF pack, including mixed IQ1_M, IQ2_XXS and IQ2_XS layers. The Vulkan device performs activation quantization in groups of 32, the gate and up projections, clamped SwiGLU, hidden quantization and the down projection. The existing ggml codebooks are shared with the scalar reference. The Vulkan shader decodes the original packed weights.

The executable takes an explicit PCI address for hardware or `software` for the CPU Vulkan driver used in CI. The initial implementation uses coherent, CPU-visible device-local buffers. It allocates storage for one expert and keeps weights resident between samples. The serving integration below shares Maya’s existing attention, KV state, routing and expert placement.

## Run the routed backend in the Maya server

Build the DS4 HIP engine with `MAYA_DS4_ROUTED_VULKAN=ON` or use the image
built from `docker/routed-vulkan.Dockerfile`. Set the environment variable
`MAYA_DS4_ROUTED_VULKAN=1` to execute eligible routed expert projections on
Vulkan during generation. The same image uses HIP for these projections with
`MAYA_DS4_ROUTED_VULKAN=0`. Attention, the draft model and the existing CPU
expert path continue to use Maya's normal implementation.

On Linux the plugin imports the existing ROCm expert, activation and output
allocations through DMA-BUF on the GPU with the same PCI address. The shader
reads Maya's live routing plan, groups matching weights across speculative
rows and writes each selected expert's contribution back to its original
lane. The server log records the PCI address, synchronization method,
projected rows, GPU picks and unmapped picks. A run with active Vulkan
projections has increasing GPU picks and zero unmapped picks.

The default uses an external timeline when the HIP driver accepts it and
a HIP stream callback otherwise. Set `MAYA_VK_SIGNAL_WORKER=1` to benchmark
the optional persistent signal worker on the first stream when external
timelines are unavailable. Measure it with the same prompts, model pack,
expert profile and draft settings as the HIP control. The fixture timings
below cover a narrower part of the inference path.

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

## Routed experts for a single token

With `subgroup8-words` or `iq-planes`, append one `--expert DIRECTORY` per additional selected expert, up to eight in total. Supply the same token input, dimensions, quantization formats and clamp in each fixture. One dispatch quantizes the common input. The gate/up, hidden quantization and down dispatches span all experts in a second grid dimension. Output files retain each expert's separate contribution. The first is written to the output argument, and subsequent experts use suffixes `.1`, `.2` and so on. Each has a corresponding `.hidden` file.

For a matched control, append `--serial-experts` to the Vulkan command. This submits and waits separately for each expert while keeping the same six blobs resident. The HIP reference accepts the same fixture list and calls Maya's existing group kernels. Timing for either grouped command is microseconds for the **whole group**. The probe computes the routed projections before weighting/summing expert outputs. Routing, attention and the rest of the model are outside this interval.

```sh
maya-ds4-vulkan-expert E19 vk.f32 0000:03:00.0 240 iq-planes \
  --expert E42 --expert E101 --expert E166 --expert E251 --expert E337
maya-ds4-hip-expert E19 hip.f32 0000:03:00.0 240 \
  --expert E42 --expert E101 --expert E166 --expert E251 --expert E337
```

`iq-planes` reorganizes a matrix's original fields into contiguous index, sign and scale arrays during fixture upload. Its resident weight size matches the GGUF source. The probe reports the one-time CPU cost separately as `repack_us` and temporarily allocates one matrix blob per expert being converted (gate, up and down together). This conversion should be amortized when evaluating streamed workloads. The `iq-words-split2` and `iq-planes-split2` experiments divide a 32-value dot across two lanes and can change the order of floating-point summation.

Use `--stage-time` to diagnose the duration between successive dispatch boundaries. These samples include the associated synchronization and timestamp overhead. Use a separate `--gpu-time` run for overall device time and ordinary runs for host latency. `--compute-queue` explicitly requests a compute-only queue family if available.

The `iq-planes-lds8` and `iq-planes-lds32` experiments cache the current format's GGUF codebook in workgroup shared memory for 8 or 32 output rows. `iq-planes-rows32` changes the row count alone and is the matching control for the 32-row kernel.

## Diagnosing the cost of IQ decode

Append `--stream-read --gpu-time` to an `iq-planes` run to read the packed buffers and reduce their contents to a checked XOR. This diagnostic skips the projections. With `--weight-banks 3`, submissions rotate between three separate VRAM allocations containing identical weights, so inputs and outputs remain comparable while the working set triples. Each timed submission still executes just one group. Test one and three banks separately on a card with sufficient free VRAM. `--scoped-barriers` narrows the compute dependencies to the activation buffer.

`iq-planes-shape` specializes the projection dimensions. `iq-planes-vectors` also uses aligned activation loads. `iq-row2`, `iq-row4` and `iq-row8` interleave that many rows across subgroup lanes and preserve the original weight footprint. `iq-planes-direct` uses the full signed IQ lookup table with planar weights. `iq-planes-mask` uses a 39 KiB shared lookup table with separate IQ2 sign masks and signed IQ1 grids.

`iq-quartets` prepares an exact 5,832-byte table shared by all experts. It assigns codes to four signed coefficients at a time during upload and uses packed integer dot products at decode. `iq-quartets-shape` adds shape specialization. Resident matrices grow to 74 bytes per 256 coefficients for IQ1_M and 98 bytes for either IQ2 type. `iq-affine` instead stores three coefficient bitplanes and reconstructs the six possible signed values by integer arithmetic. It uses 106 bytes per block for all three formats. The probe prints source and resident matrix bytes separately. Compare the cost of preparation and residency as well as dispatch latency when considering these variants for a weight cache.

The `iq-format-table` variant keeps source-size planar weights. A 15.6 KiB table combines IQ2 sign masks with a two-step lookup of exact signed IQ1 quartets. `iq-format-hybrid` resolves those IQ1 quartet IDs while uploading weights and leaves IQ2 matrices at their original size. The hybrid needs 74 bytes per IQ1 block, compared with the original 56 bytes. Both preserve the quantized coefficient values.
