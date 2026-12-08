# Phase 07: Pure x86-64 NASM + Hand-Assembled Ampere SM86 SASS GPU Engine
# Zero libcuda.so. Zero libc. Zero nvcc. Zero ptxas. Built ONLY with nasm + ld.

NASM      := nasm
LD        := ld
SHARED    := ../../../../shared
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I. -I../../../runtime/http-server -I$(SHARED)
NASMFLAGS += $(SASS_DEFINES)
# AVX1=1: host code for CPUs without AVX2, FMA and F16C (Sandy/Ivy Bridge), see shared/isa.inc
AVX1 ?= 0
NASMFLAGS += -DAVX1=$(AVX1)
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

OBJS := \
	$(BUILD)/sampling.o \
	$(BUILD)/nvrm.o \
	$(BUILD)/kernels_sm86.o \
	$(BUILD)/gguf_loader.o $(BUILD)/tokenizer_gguf.o \
	$(BUILD)/gpu_model.o \
	$(BUILD)/main.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/pretok.o \
	$(BUILD)/math.o

.PHONY: all clean test-hello test-gguf-cpu test-sampling test-prefill-repeat FORCE

all: $(BUILD)/asm-llm-gpu

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/nvrm.o: nvrm.asm $(BUILD)/sass.flags nvrm_consts.inc qmd_v5_table.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/sampling.o: sampling.asm | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

# Rebuild the kernel pack when SASS_DEFINES (e.g. -DSASS_SM120) changes.
$(BUILD)/sass.flags: FORCE | $(BUILD)
	@echo '$(SASS_DEFINES)' | cmp -s - $@ || echo '$(SASS_DEFINES)' > $@

$(BUILD)/kernels_sm86.o: kernels_sm86.asm $(BUILD)/sass.flags kernels_sample_sm86.inc kernels_prefill_sm86.asm matvec_128.inc sass_sm86.inc q4k/sass_q4k_ext.inc q4k/kernels_q4k_sm86.asm q4k/kernels_q4k_prefill_sm86.asm q4k/kernels_q4k_dp4a_sm86.asm | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gguf_loader.o: gguf_loader.asm gguf_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer_gguf.o: tokenizer_gguf.asm pretokenizer.inc unicode_categories.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gpu_model.o: gpu_model.asm $(BUILD)/sass.flags gguf_consts.inc nvrm_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/main.o: main.asm chat_io.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/asm-llm-gpu: $(OBJS)
	$(LD) $(LDFLAGS) -o $@ $(OBJS)
	ls -lh $@

$(BUILD)/test_gguf_loader.o: test_gguf_loader.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_gguf_loader: $(BUILD)/test_gguf_loader.o $(BUILD)/math.o $(BUILD)/gguf_loader.o $(BUILD)/tokenizer_gguf.o $(BUILD)/tokenizer.o $(BUILD)/pretok.o $(BUILD)/syscalls.o
	$(LD) $(LDFLAGS) -o $@ $^

test-gguf-cpu: $(BUILD)/test_gguf_loader
	python3 test_gguf_loader.py $<

test-sampling: $(BUILD)/sampling.o $(BUILD)/math.o $(BUILD)/syscalls.o
	$(LD) -shared -Bsymbolic -z noexecstack -o $(BUILD)/test-sampling.so $^
	python3 test_sampling.py $(BUILD)/test-sampling.so

test-hello: $(BUILD)/nvrm.o | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $(BUILD)/test_hello.o test_hello.asm
	$(LD) $(LDFLAGS) -o $(BUILD)/test_hello $(BUILD)/nvrm.o $(BUILD)/test_hello.o
	$(BUILD)/test_hello

# GPU smoke test: repeats the prompts behind PORTING_SM120.md 3.4-3.7, about 80 seconds:
#   make test-prefill-repeat SASS_DEFINES=-DSASS_SM120 MODEL=Qwen3-4B-Q4_K_M.gguf [RUNS=40 TURNS=1000]
test-prefill-repeat: RUNS ?= 40
test-prefill-repeat: TURNS ?= 1000
test-prefill-repeat: $(BUILD)/asm-llm-gpu
	./test_prefill_repeat.sh $(BUILD)/asm-llm-gpu "$(MODEL)" $(RUNS) $(TURNS)

clean:
	rm -rf $(BUILD)
