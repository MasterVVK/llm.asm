NASM ?= nasm
LD ?= ld
BUILD := build
BASE := ../../kernels/sm86/dense
SHARED := ../../../shared
AVX1 ?= 0
ASMFLAGS := -Werror -f elf64 -DAVX1=$(AVX1) -I$(SHARED)/ -I$(BASE)/

.PHONY: all test
all: $(BUILD)/llm-asm

$(BUILD):
	mkdir -p $@
$(BUILD)/main.o: main.asm gguf.inc plan.inc tui.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<
$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<
$(BUILD)/weight_layout.o: $(BASE)/gguf_loader.asm $(BASE)/gguf_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<
$(BUILD)/llm-asm: $(addprefix $(BUILD)/,main.o syscalls.o weight_layout.o)
	$(LD) -static -nostdlib -z noexecstack -o $@ $^
test: all
	PYTHONDONTWRITEBYTECODE=1 python3 tests/test_cli.py $(BUILD)/llm-asm
