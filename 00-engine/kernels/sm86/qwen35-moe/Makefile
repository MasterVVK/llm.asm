BASE := ../dense
SHARED := ../../../../shared
BUILD := build
AVX1 ?= 0
ASM := nasm $(ASMFLAGS) -DAVX1=$(AVX1) -Werror -f elf64 -I./ -I$(BUILD)/ -I../../../runtime/http-server/ -I$(BASE)/ -I$(SHARED)/
DISASM ?= nvdisasm
OBJS := $(addprefix $(BUILD)/,main.o kernels.o nvrm.o math.o syscalls.o tokenizer.o pretok.o)
.PHONY: all verify clean
all: $(BUILD)/qwen35
clean:
	rm -rf $(BUILD)
$(BUILD):
	mkdir -p $@
$(BUILD)/main.o: main.asm $(wildcard *.inc) gguf_qwen35.asm $(wildcard host_*.asm) | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/q8_imma.inc: base_kernels/kernels_prefill_sm86.asm Makefile | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "3:" || $$4 == "5:" || $$4 == "5A2:" || $$4 == "5B:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print }' $< > $@
$(BUILD)/decode_quant.inc: base_kernels/kernels_q4k_dp4a_sm86.asm Makefile | $(BUILD)
	awk '/^; KERNEL / { keep = ($$3 == "1:" || $$3 == "6:") } /^%macro EMIT_Q4K_DP4A_COMPUTE/ { macro = 1 } /^%macro EMIT_Q6K_DP4A_LD_A/ { keep = 1 } keep || macro { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print } /^%endmacro/ { macro = 0 }' $< > $@
$(BUILD)/kernels.o: kernels.asm $(BUILD)/decode_quant.inc kernels_dp4a.asm $(BUILD)/q8_imma.inc kernels_decode.asm kernels_prefill.asm kernels_attention.asm kernels_qwen4.asm sass_qwen35_ext.inc $(BASE)/sass_sm86.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/nvrm.o: $(BASE)/nvrm.asm $(BASE)/nvrm_consts.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	(cd $(SHARED) && nasm $(ASMFLAGS) -DAVX1=$(AVX1) -Werror -f elf64 -o $(CURDIR)/$@ pretok.asm)
$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/qwen35: $(OBJS)
	ld -static -nostdlib -z noexecstack -o $@ $^
verify: $(BUILD)/qwen35
	objcopy -O binary -j .rodata $(BUILD)/kernels.o $(BUILD)/sm86.bin
	$(DISASM) -b SM86 $(BUILD)/sm86.bin >$(BUILD)/sm86.dis
	python3 tests/verify_sass.py $(BUILD)/sm86.bin $(BUILD)/sm86.dis
	! readelf -l $(BUILD)/qwen35 | grep INTERP
	wc -c $(BUILD)/sm86.bin $(BUILD)/qwen35
