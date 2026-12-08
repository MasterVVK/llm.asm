# Porting `llm.asm` to a New GPU Architecture

`llm.asm` separates hardware bring-up and GPU machine code from the UEFI boot loader, `>4 GiB` BlockIO GGUF streamer, auto-VRAM context sizer, and `1280x800` TUI + `nvtop` HUD. Adding a new GPU family does **not** require rewriting the OS shell, UI, or GGUF engine.

---

## 1. Pick the Right Scope

- **Adding another NVIDIA Ampere (`SM86`) SKU** (e.g., mobile/OEM GA102/GA104/GA106/GA107):
  - Append a single `GPU_SKU` row to [`baremetal/drivers/nvidia_ga10x/pci_ids.inc`](baremetal/drivers/nvidia_ga10x/pci_ids.inc). Done!
- **Adding a new GPU generation or vendor** (e.g., Ada `SM89` RTX 4090, Blackwell `SM120` RTX 5090, AMD RDNA3 `gfx1100`, Intel Arc):
  - Follow the 4-step checklist below.

---

## 2. Four-Step Checklist for a New GPU Family

### Step 1: Create a Target Manifest (`targets/<vendor>-<arch>.mk`)

Copy [`targets/template.mk`](targets/template.mk) to `targets/<vendor>-<arch>.mk` (see [`targets/nvidia-ga10x.mk`](targets/nvidia-ga10x.mk) and [`targets/nvidia-ad10x.mk`](targets/nvidia-ad10x.mk)):

```makefile
TARGET_NAME       := nvidia-ad10x
GPU_VENDOR        := nvidia
GPU_ISA           := sm89
GPU_DRIVER        := nvidia_ad10x
GSP_FIRMWARE      ?= /lib/firmware/nvidia/610.43.02/gsp_ga10x.bin
BAREMETAL_DEFINES := -DQWEN35_ENGINE -DGPU_TARGET_AD10X
```

### Step 2: Implement the 8-Function Bare-Metal HAL Driver (`baremetal/drivers/<vendor_arch>/`)

Copy [`baremetal/drivers/template/`](baremetal/drivers/template/) and implement the contract defined in [`baremetal/hal/gpu_ops.inc`](baremetal/hal/gpu_ops.inc):

| Function / Table | Responsibility |
|---|---|
| `gpu_pci_id_table` | Null-terminated 32B entries (`dev_vendor`, `flags`, card name, arch string, TDP string). Automatically drives PCI discovery and HUD labels. |
| `init_hw()` | Cold-boot GPU from UEFI (firmware/GSP or PSP bring-up, MMU page tables, compute & DMA queues). Must populate `[m1_usable_fb]`, `[m2_vram_base]`, `[m2_vram_cur]`, `[m2_vram_limit]`. |
| `alloc(size, flags)` | `flags & 2`: identity-mapped coherent CPU+GPU sysmem (`PA == GPU_VA`). Otherwise: 2 MiB huge-page VRAM bump allocator. |
| `dma_copy(dst, src, bytes)` | Copy weights from coherent staging sysmem into GPU VRAM and wait on completion fence. |
| `submit_compute(pb_va, dwords)` | Ring compute queue doorbell for a prepared command/pushbuffer. |
| `wait_u64(sem_ptr, target)` | Spin until GPU writes `>= target` to 64-bit coherent semaphore (and optionally sample GPU busy register into `[hud_wait_busy]` / `[hud_wait_tot]` for the live `nvtop` sparkline). |
| `fill_launch(...)` | Populate hardware kernel launch descriptor (NVIDIA QMD, AMD AQL packet, or Intel Xe batch). |
| `query_telemetry()` | Update `[hud_temp_c]` (die temp in °C) and `[hud_pstate_num]` (current P-state). |

> **First milestone (`M2 PASS`):** Before running a full LLM, run the single 256-thread smoke kernel (`out[tid] = tid * 3 + base`) and verify VRAM→Sysmem DMA readback. Everything above `M2` is model-agnostic.

### Step 3: Add the GPU ISA Kernel Pack (`kernels/<isa>/`)

- Create `kernels/<isa>/` mirroring `kernels/sm86/`.
- Use [`tools/sass-toolchain/`](tools/sass-toolchain/) to assemble and verify NVIDIA SM86/SM89 encodings and scoreboard hazards against `nvdisasm`.
- Start with the minimal decode set (`k_embed`, `k_rmsnorm`, `k_gemv_q4k`, `k_gemv_q8`, `k_rope`, `k_attn`, `k_swiglu`, `k_argmax`) before adding Tensor Core IMMA/HMMA prefill tiles.

### Step 4: Verify & Open a PR

```sh
cd 00-engine
make TARGET=<your-target>
make verify-static TARGET=<your-target>
make -C baremetal verify TARGET=<your-target>
make iso MODEL=/path/to/Qwen3.5-0.8B-Q8_0.gguf TARGET=<your-target>
```

---

## 3. Architecture Notes by Upcoming Target

### NVIDIA Ada Lovelace (`SM89` — RTX 4090 / 4080 / 4070 / L40S) — Linux-Static Verified!
- **Linux-Static NVRM Path (unified binary):** Already supported out of the box with zero compile-time flags (`make TARGET=nvidia-ad10x` or default `make`). `kernels/sm86/dense/nvrm.asm` auto-detects `ADA_COMPUTE_A` (`0xC9C0`, QMD DW51 `SASS_VERSION=0x89`) vs `AMPERE_COMPUTE_B` (`0xC7C0`, `SASS_VERSION=0x86`) and R610 (376 B) vs R580/R595 (368 B) `NV_CHANNEL_ALLOC_PARAMS` at runtime. See [`PORTING_SM89.md`](PORTING_SM89.md) for live L40S verification and benchmarks.
- **Exact `sm86 -> sm89` hardware delta (verified on L40S `10de:26b9`):**
  - Compute class changes `0xC7C0` (`AMPERE_COMPUTE_B`) → `0xC9C0` (`ADA_COMPUTE_A`).
  - Copy class stays `0xC7B5` (`AMPERE_DMA_COPY_B`) — `0xC8B5` (`HOPPER_DMA_COPY_A`) is Hopper-only and rejected on Ada with `NV_ERR_NOT_SUPPORTED` (`0x56`).
  - QMD stays **QMD v03_00** (256 B, `QMD_MAJOR_VERSION=3`, zero offset changes) with DW51 `SASS_VERSION` `0x86` → `0x89` — QMD v04_00 (512 B) is Hopper-only (`0xCBC0`).
- **Boot & GSP (Bare-Metal UEFI):** Shares the exact same VBIOS `FWSEC-FRTS` → SEC2 `BooterLoad` → R610 `gsp_ga10x.bin` → Ampere/Ada GMMU v2 flow as `nvidia_ga10x`. Remaining bare-metal delta is adding AD10x PCI IDs and switching compute class `0xC9C0` + DW51 `0x89` in `baremetal/drivers/nvidia_ad10x/`.
- **ISA (`SM89`):** 100% binary-compatible with all 158 existing `SM86` kernels (verified 0 errors via `nvdisasm -b SM89`).

### NVIDIA Blackwell (`SM120` — RTX 5090 / 5080)
- **Boot & GSP:** Uses **GSP-FMC** (direct RISC-V boot on GSP without SEC2 `BooterLoad`), compute class `0xCEC0` (`BLACKWELL_COMPUTE_B`; `0xCD97` is the 3D class), copy class `0xCAB5`, and QMD v05_00.
- **ISA (`SM120`):** New Blackwell SASS encodings + warp-level `mma.sync` FP4/FP6/FP8 Tensor Core instructions (`tcgen05` is `sm_100a`/`sm_103a` only). Linux-static port: [`PORTING_SM120.md`](PORTING_SM120.md).

### AMD RDNA 3 / CDNA (`gfx1100` / `gfx942`)
- **Boot:** Load AMD firmware blobs (`psp`, `me`, `mec`, `sdma`, `rlc`) from ESP, initialize GART/GPUVM page tables, and dispatch AQL/PM4 compute packets directly to MEC ring + SDMA for weight uploads.
- **Telemetry:** Direct MMIO reads from SMU/THM registers for die temperature and GRBM_STATUS for the live `nvtop` HUD sparkline.
