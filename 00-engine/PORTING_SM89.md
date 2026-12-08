# NVIDIA Ada Lovelace (`sm89` / L40S, PCI `10de:26b9`) Linux-Static Port

Validated end-to-end on an NVIDIA L40S (`AD102GL [10de:26b9]`, driver `595.91.07`, CUDA `13.2`) with zero `libc`, zero `libcuda.so`, zero `nvcc`, and zero `ptxas`. A **single unified static binary** (no compile-time target or driver flags) runs on both Ampere (`sm86`) and Ada (`sm89`), across both NVIDIA R610 and R595 drivers.

---

## 1. Exact `sm86 -> sm89` Hardware & Driver Delta

Testing on live L40S (`AD102`) hardware confirmed that Ada Lovelace is closer to Ampere than initially assumed (`0xC8B5` copy class and QMD `v04_00` are Hopper `sm90` deltas, not Ada):

| Component | Ampere (`sm86` / GA10x) | Ada (`sm89` / AD10x) | Status |
|---|---|---|---|
| GPFIFO channel class | `0xC56F` (`AMPERE_CHANNEL_GPFIFO_A`) | `0xC56F` (unchanged) | Verified |
| Usermode BAR0 doorbell class | `0xC461` (`TURING_USERMODE_A`) | `0xC461` (unchanged) | Verified |
| Compute class | `0xC7C0` (`AMPERE_COMPUTE_B`) | **`0xC9C0` (`ADA_COMPUTE_A`)** | Auto-detected at runtime |
| DMA Copy class | `0xC7B5` (`AMPERE_DMA_COPY_B`) | **`0xC7B5` (`AMPERE_DMA_COPY_B`)** | Verified (`0xC8B5` rejected with `0x56`) |
| Pushbuffer method offsets | `NVC7C0_*` / `NVC7B5_*` | Identical (`NVC9C0` inherits `NVC7C0`) | Verified |
| QMD descriptor version & size | QMD v03_00 (256 B, `QMD_MAJOR_VERSION=3`) | QMD v03_00 (256 B, zero offset changes) | Verified (v04_00 is Hopper 512 B) |
| QMD DW51 `SASS_VERSION[31:24]` | `0x86` | **`0x89`** | Auto-detected at runtime |
| SASS 128-bit ISA encoding | `SM86` | 100% binary-compatible (158 kernels) | Verified (`nvdisasm -b SM89`, 0 errors) |

### Driver ABI Delta: R610 (`610.x`) vs R595 (`595.x`)
- All UVM ioctl structs are identical between R595 and R610.
- `NV_CHANNEL_ALLOC_PARAMS` grew from **368 B** (R595: `hUserdMemory@32`, `userdOffset@64`, `engineType@128`) to **376 B** (R610: `hHandleVASpace@32` shifts those fields to `36 / 72 / 136`).
- R580 (`580.x`) has the R595 368 B struct, but it accepts a 376 B one without an error and reads `hUserdMemory` and the later fields at the R595 offsets, so the channel never fetches its GPFIFO (seen with `580.178.04` on an RTX 3090).
- `kernels/sm86/dense/nvrm.asm` first asks the driver for its version (`NV_ESC_CHECK_VERSION_STR` with `NV_RM_API_VERSION_CMD_QUERY`) and takes the R595 368 B layout for 595 and older. For newer or unknown versions it tries the R610 376 B layout first and automatically falls back to the R595 368 B layout on `NV_ERR_INVALID_ARGUMENT` (`0x1f`) / `NV_ERR_INVALID_PARAM_STRUCT` (`0x20`), caching the detected ABI in `g_gpu`.

---

## 2. Runtime Auto-Detection Design (`nvrm.asm`)

1. **Driver ABI (`alloc_gpfifo_channel`):** Driver version 595 or older (R580, R595): R595 368 B, cached as `GPU_CHAN_R595 = 1`. Otherwise tries R610 376 B `NV_CHANNEL_ALLOC_PARAMS`; on `0x1f`/`0x20`, retries with R595 368 B and caches `GPU_CHAN_R595 = 1`.
2. **Compute Class & SASS Version (`gpu_init`):** Tries `rm_alloc(ADA_COMPUTE_A = 0xC9C0)` first (sets `GPU_COMPUTE_CLASS = 0xC9C0`, `GPU_SASS_VERSION = 0x89`); on failure falls back to `rm_alloc(AMPERE_COMPUTE_B = 0xC7C0)` (sets `GPU_COMPUTE_CLASS = 0xC7C0`, `GPU_SASS_VERSION = 0x86`).
3. **Dynamic QMD & Pushbuffer Setup:** `gpu_init` emits `SET_OBJECT([g_gpu + GPU_COMPUTE_CLASS])`, and `gpu_fill_qmd_base` + `patch_qmd_kernel` (in both `dense/gpu_model.asm` and `multi-arch/gpu_model.asm`) stamp `[g_gpu + GPU_SASS_VERSION]` into QMD DW51 `[31:24]`.

---

## 3. Build & Verification Commands

```sh
cd 00-engine
make TARGET=nvidia-ad10x
make verify-static TARGET=nvidia-ad10x
make verify-sass TARGET=nvidia-ad10x NVDISASM=/usr/local/cuda/bin/nvdisasm
make verify-sass TARGET=nvidia-ga10x NVDISASM=/usr/local/cuda/bin/nvdisasm
```

### Live L40S (`AD102GL [10de:26b9]`, driver `595.91.07`) Results (Unified Binary)
- **Static binary verification (`readelf` / `file`):** All 5 built Linux-static binaries (`asm-llm-gpu`, `qwen35`, `multi-arch`, `asm-llm-server`, `llm-asm`, plus `test_hello`) have 0 dynamic libs (`INTERP`-free) and non-executable `RW` `GNU_STACK`. (Note: `asm-llm-gpu-os` has a pre-existing NASM 2.16 `-Werror` RIP-relative error in `pid1_gpu_os.asm`.)
- **`sass.py verify --arch SM89` & `--arch SM86`:** 0 encoding errors across `kernels_sm86.o` (62 entries, 16,048 insns) and `qwen35-moe/build/kernels.o` (95 entries, 19,778 insns), plus `test_hello.o` (1 entry, 17 insns).
- **`test_hello` (unified binary, GPU 1):** Auto-detected `Compute(0xC9C0 / SM89)` + `Copy(0xC7B5)` + R595 ABI, passed 256/256 threads + DMA roundtrip (`out[0]=0x1000`, `out[255]=0x12fd`).
- **`qwen35-moe/tests/test_model.py` (unified binary, GPU 1):** Passed all synthetic GGUF FP32 logit parity checks (max error `1.45e-06`) and BPE/control token tests.
- **`Qwen3.5-4B-Q4_K_M.gguf` (unified binary, GPU 1):** Generated `"The capital of France is **Paris**."` cleanly; `--bench` measured ~359 tok/s (`pp128`) and ~131 tok/s (`tg128`).

---

## 4. Remaining Work for Bare-Metal UEFI (`baremetal/drivers/nvidia_ad10x/`)

1. Clone/share `baremetal/drivers/nvidia_ga10x/` into `baremetal/drivers/nvidia_ad10x/`.
2. Add AD10x PCI IDs (RTX 4090 `2684`, 4080 Super `2702`, 4080 `2704`, 4070 Ti `2782`, L40S `26B9`, L40 `26B5`, RTX 6000 Ada `26B1`).
3. Switch compute class `0xC7C0 -> 0xC9C0` and QMD DW51 `SASS_VERSION` `0x86 -> 0x89` in GSP RPC launch paths (keep `0xC7B5`, `0xC56F`, QMD v03_00, `gsp_ga10x.bin`, and `sass_decode_sm86.inc` unchanged).
