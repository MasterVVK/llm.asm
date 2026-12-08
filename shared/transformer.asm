; ============================================================================
; transformer.asm — Full Qwen3-0.6B Transformer Forward Pass & Model Loader
;
; Implements exact Qwen3 architecture:
;   - Q8_0 embeddings, tied with the LM head (Qwen3-0.6B .. 4B) or a separate
;     Q8_0 LM head (Qwen3-8B)
;   - 28 layers: RMSNorm -> Q/K/V (shared Q8_0 activation quant) -> per-head
;     QK-Norm -> split-half NeoX RoPE -> KV-cache -> GQA Attention (16Q/8KV)
;     -> O-proj + residual -> RMSNorm -> SwiGLU MLP + residual
;   - Final RMSNorm -> LM head logits
; ============================================================================

bits 64
default rel

%include "constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%ifndef BARE_METAL
extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
%endif
extern sys_mmap_anon
extern sys_munmap

extern lfm2_validate
extern lfm2_shortconv_step
extern init_rope_freqs
extern compute_rope_cs
extern rope_apply_avx2
extern rmsnorm_avx2
extern softmax_avx2
extern softmax_part_avx2
extern fast_expf_scalar
extern tp_n_threads
extern silu_mul_avx2
extern vec_add_avx2

extern matmul_set_fp16
extern dequant_row_q8_0
extern dequant_row_q4_0
extern g_wtype
extern g_q4_on
extern dot_f32_avx2
extern saxpy_f32_avx2

extern tp_matmul_q8_0
%if FAST_Q8
extern tp_gqa_attn
extern tp_for
extern lfm2_shortconv_strided
extern matmul_q8_0_batch_range
extern quantize_x_batch
extern quantize_x_slot
extern g_mm_b
extern g_mm_m4
extern q8b_x
extern q8b_x2
%endif

; g_wtype = weight type of projection %1 (0 q .. 6 down) for the next matmul
; job; the main thread sets it before it publishes the job. Clobbers eax.
%macro SET_WTYPE 1
    mov     eax, [rel g_wt + 4*%1]
    mov     [rel g_wtype], eax
%endmacro

section .text

global g_ctx
global g_use_hugepages
global model_init
global model_free
global transformer_forward
%if FAST_Q8
global gqa_attn_range
global g_kv16
global transformer_forward_batch
%endif

; Helper macro: align reg up to 64 bytes
%macro ALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro

; ----------------------------------------------------------------------------
; Linux:      int64 model_init(const char *path, uint64 max_seq_override)
; Bare-Metal: int64 model_init(const void *base, uint64 size, uint64 max_seq_override)
; Returns 0 on success, negative error code on failure.
; ----------------------------------------------------------------------------
model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE + 8          ; 6 pushes (48) + 152 + 8(ret) = 208 (16B aligned)

    lea     rbx, [rel g_ctx]
%ifdef BARE_METAL
    mov     r15, rdi                    ; base ptr in physical RAM
    mov     r14, rsi                    ; size
    mov     r12, rdx                    ; max_seq_override
%else
    mov     r12, rsi                    ; max_seq_override

    ; Open .asmbin read-only
    call    sys_openat_ro
    test    rax, rax
    js      .err
    mov     r13, rax                    ; fd

    ; fstat to get file size
    mov     rdi, r13
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err_close
    mov     r14, [rsp + STAT_ST_SIZE]   ; file size

    cmp     dword [rel g_use_hugepages], 0
    jne     .huge_copy

    ; mmap entire .asmbin read-only
    mov     rdi, r14
    mov     rsi, r13
    call    sys_mmap_file
    mov     r15, rax                    ; mmap_base

.close_fd:
    ; Close fd (mmap keeps mapping alive)
    mov     rdi, r13
    call    sys_close

    test    r15, r15
    js      .err_mmap
%endif

    ; Verify header magic and version (v1 fp32 scales or v2 fp16 scales)
    cmp     r14, 128
    jb      .err_bad_hdr
    mov     dword [rbx + CTX_IS_LFM2], 0
    cmp     dword [r15 + HDR_MAGIC], ALF2_MAGIC
    jne     .qwen_header
    mov     rdi, r15
    mov     rsi, r14
    call    lfm2_validate
    test    eax, eax
    jnz     .err_bad_hdr
    mov     dword [rbx + CTX_IS_LFM2], 1
    mov     ecx, 1                      ; ALF2 v1 always uses FP16 scales
    jmp     .store_scale_mode
.qwen_header:
    cmp     dword [r15 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .err_bad_hdr
    mov     eax, [r15 + HDR_VERSION]
    cmp     eax, ASMBIN_VERSION
    je      .ver_ok
    cmp     eax, ASMBIN_VERSION_V2
    je      .ver_ok
    cmp     eax, ASMBIN_VERSION_V4
    jne     .err_bad_hdr
.ver_ok:
    xor     ecx, ecx
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_FP16_SCALES
    setnz   cl
    cmp     eax, ASMBIN_VERSION_V2
    jb      .store_scale_mode
    mov     ecx, 1
.store_scale_mode:
    mov     [rbx + CTX_FP16_SCALES], ecx
    mov     edx, 3
    add     edx, ecx                    ; 3 for fp32 (K>>3), 4 for fp16 (K>>4)
    mov     [rbx + CTX_SCALE_SHIFT], edx
    mov     edi, ecx
    call    matmul_set_fp16

    mov     [rbx + CTX_MMAP_BASE], r15
    mov     [rbx + CTX_MMAP_SIZE], r14

    ; Load scalar dimensions from header
    mov     eax, [r15 + HDR_DIM]
    mov     [rbx + CTX_DIM], rax
    mov     eax, [r15 + HDR_HIDDEN_DIM]
    mov     [rbx + CTX_HIDDEN_DIM], rax
    mov     eax, [r15 + HDR_N_LAYERS]
    cmp     eax, MAX_LAYERS
    ja      .err_bad_hdr
    mov     [rbx + CTX_N_LAYERS], rax
    mov     eax, [r15 + HDR_N_HEADS]
    mov     [rbx + CTX_N_HEADS], rax
    mov     eax, [r15 + HDR_N_KV_HEADS]
    mov     [rbx + CTX_N_KV_HEADS], rax
    mov     eax, [r15 + HDR_HEAD_DIM]
    mov     [rbx + CTX_HEAD_DIM], rax

    ; q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_Q_DIM], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_KV_DIM], rax

    mov     eax, [r15 + HDR_VOCAB_SIZE]
    mov     [rbx + CTX_VOCAB_SIZE], rax
    mov     eax, [r15 + HDR_MAX_SEQ_LEN]
    test    r12, r12
    jz      .use_hdr_seq
    cmp     r12, rax
    ja      .use_hdr_seq
    mov     rax, r12
.use_hdr_seq:
    mov     [rbx + CTX_MAX_SEQ], rax

    mov     rax, [r15 + HDR_LAYER_STRIDE]
    mov     [rbx + CTX_LAYER_STRIDE], rax
    mov     eax, [r15 + HDR_HT_MASK]
    mov     [rbx + CTX_HT_MASK], rax
    mov     eax, [r15 + HDR_EOS_1]
    mov     [rbx + CTX_EOS_1], rax
    mov     eax, [r15 + HDR_EOS_2]
    mov     [rbx + CTX_EOS_2], rax
    mov     eax, [r15 + HDR_RMS_EPS]
    mov     [rbx + CTX_RMS_EPS], eax
    mov     eax, [r15 + HDR_ROPE_THETA]
    mov     [rbx + CTX_ROPE_THETA], eax
    call    layer_layout                ; projection offsets and weight types
    test    eax, eax
    jnz     .err_bad_hdr

    ; Resolve pointers into mmap'd .asmbin
    mov     rax, [r15 + HDR_OFF_TOKENIZER]
    add     rax, r15                    ; tok_base
    mov     rcx, [rax + TOKH_OFF_B2T]
    add     rcx, rax
    mov     [rbx + CTX_B2T_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_OFFSETS]
    add     rcx, rax
    mov     [rbx + CTX_TOK_OFFS_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_BYTES]
    add     rcx, rax
    mov     [rbx + CTX_TOK_BYTES_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_HT]
    add     rcx, rax
    mov     [rbx + CTX_HT_PTR], rcx

    mov     rax, [r15 + HDR_OFF_EMBED]
    add     rax, r15
    mov     [rbx + CTX_EMB_PTR], rax
    mov     ecx, [rel g_emb_wt]         ; LM head: the embedding when tied,
    mov     rdx, [rel g_lmh_off]        ; else the Q8_0 matrix at offset 112
    test    rdx, rdx
    jz      .lmh_set
    lea     rax, [r15 + rdx]
    xor     ecx, ecx
.lmh_set:
    mov     [rel g_lmh_ptr], rax
    mov     [rel g_lmh_wt], ecx
    mov     rax, [r15 + HDR_OFF_LAYERS]
    add     rax, r15
    mov     [rbx + CTX_LAYERS_PTR], rax
    mov     rax, [r15 + HDR_OFF_FINAL_NORM]
    add     rax, r15
    mov     [rbx + CTX_FINAL_NORM_PTR], rax

    ; Compute single anonymous mmap arena size for all activation buffers + KV cache
    ; First pass: compute exact aligned offsets (stored temporarily as relative offsets!)
    xor     rbp, rbp                    ; running offset = 0

    %macro ALLOC_BUF 2
        ALIGN64 rbp
        mov     [rbx + %1], rbp
        add     rbp, %2
    %endmacro

    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2                      ; dim * 4
    ALLOC_BUF CTX_BUF_X, rax
    ALLOC_BUF CTX_BUF_XB, rax

    ; Place buf_q, buf_k, buf_v CONTIGUOUSLY so Q+K+V execute in ONE fused matmul!
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2                      ; q_dim * 4
    ALLOC_BUF CTX_BUF_Q, rax
    mov     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2                      ; kv_dim * 4
    ALLOC_BUF CTX_BUF_K, rax
    ALLOC_BUF CTX_BUF_V, rax

    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2                      ; q_dim * 4
    ALLOC_BUF CTX_BUF_ATT_OUT, rax

    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2                      ; n_heads * max_seq * 4 (private per-head scores)
    ALLOC_BUF CTX_BUF_ATT_SCR, rax

    ; Place buf_gate and buf_up CONTIGUOUSLY so gate+up execute in ONE fused matmul!
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2                      ; hidden_dim * 4
    ALLOC_BUF CTX_BUF_GATE, rax
    ALLOC_BUF CTX_BUF_UP, rax

    mov     rax, [rbx + CTX_VOCAB_SIZE]
    shl     rax, 2                      ; vocab_size * 4
    ALLOC_BUF CTX_BUF_LOGITS, rax
    ALLOC_BUF CTX_BUF_PROBS, rax

    ; Activation Q8_0 buffers (max K = max(dim, q_dim, hidden_dim) <= hidden_dim + 4096)
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    cmp     rax, [rbx + CTX_Q_DIM]
    jae     .kmax_ok
    mov     rax, [rbx + CTX_Q_DIM]
.kmax_ok:
    ALLOC_BUF CTX_BUF_XQ, rax           ; max_K int8
    mov     rcx, rax
    shr     rcx, 3                      ; (max_K / 32) * 4
    ALLOC_BUF CTX_BUF_XS, rcx

    ; RoPE buffers: inv_freq (head_dim/2 * 8), cos (head_dim/2 * 4), sin (head_dim/2 * 4)
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2                      ; (head_dim/2) * 8 = head_dim * 4
    ALLOC_BUF CTX_BUF_INV_FREQ, rax
    shr     rax, 1                      ; (head_dim/2) * 4
    ALLOC_BUF CTX_BUF_COS, rax
    ALLOC_BUF CTX_BUF_SIN, rax

    ; Prompt & gen token buffers
    ALLOC_BUF CTX_BUF_PROMPT, MAX_PROMPT_TOKENS * 4
    ALLOC_BUF CTX_BUF_GEN,    MAX_GEN_TOKENS * 4

    ; KV-cache: max_seq * kv_dim * 4 bytes in K and in V for every layer
    ; with attention (all Qwen3 layers, the six attention layers of LFM2),
    ; 2 with g_kv16 (--kv f16); g_kv_off[l] = byte offset of layer l in both
    mov     rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    mov     ecx, 2
    sub     rcx, [rel g_kv16]
    shl     rax, cl
    xor     ecx, ecx                    ; l
    xor     edx, edx                    ; offset of the next layer with attention
    lea     rdi, [rel g_kv_off]
.kv_off_lp:
    cmp     rcx, [rbx + CTX_N_LAYERS]
    jae     .kv_off_done
    mov     [rdi + rcx*8], rdx
    cmp     dword [rbx + CTX_IS_LFM2], 0
    je      .kv_off_take
    mov     rsi, rcx                    ; LFM2: field 0 of the descriptor is 1
    imul    rsi, [rbx + CTX_LAYER_STRIDE] ; for attention layers
    add     rsi, [rbx + CTX_LAYERS_PTR]
    cmp     qword [rsi], 0
    je      .kv_off_next
.kv_off_take:
    add     rdx, rax
.kv_off_next:
    inc     rcx
    jmp     .kv_off_lp
.kv_off_done:
    ALLOC_BUF CTX_BUF_K_CACHE, rdx
    ALLOC_BUF CTX_BUF_V_CACHE, rdx

    ; Batched prefill buffers (MAX_BATCH tokens)
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    imul    rax, rax, MAX_BATCH
    ALLOC_BUF CTX_BUF_BX, rax
    ALLOC_BUF CTX_BUF_BXB, rax
    mov     rax, [rbx + CTX_KV_DIM]
    add     rax, rax
    add     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    imul    rax, rax, MAX_BATCH
    ALLOC_BUF CTX_BUF_BQKV, rax
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    imul    rax, rax, MAX_BATCH
    ALLOC_BUF CTX_BUF_BATT, rax
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3                      ; [gate | up] per token
    imul    rax, rax, MAX_BATCH
    ALLOC_BUF CTX_BUF_BGU, rax
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 1                      ; (head_dim / 2) floats per token
    imul    rax, rax, MAX_BATCH
    ALLOC_BUF CTX_BUF_BCOS, rax
    ALLOC_BUF CTX_BUF_BSIN, rax
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2                      ; scores of every head of every token
    imul    rax, rax, MAX_BATCH
    ALLOC_BUF CTX_BUF_BSCR, rax
%if FAST_Q8
    ; Partial attention results per token, head pair and slice of ATT_SLICE
    ; positions (attn_pair_item, attn_merge_item)
    mov     rax, [rbx + CTX_MAX_SEQ]
    add     rax, ATT_SLICE - 1
    shr     rax, ATT_SLICE_SHIFT
    mov     [rel g_nsl_max], rax
    imul    rax, [rbx + CTX_N_HEADS]
    shr     rax, 1
    imul    rax, rax, MAX_BATCH * ATTP_SLOT
    ALIGN64 rbp
    mov     [rel g_attp], rbp
    add     rbp, rax
%endif

    cmp     dword [rbx + CTX_IS_LFM2], 0
    je      .arena_ready
    ALLOC_BUF CTX_CONV_CACHE, 16*2*1536*4
.arena_ready:
    ALIGN64 rbp
    mov     [rbx + CTX_ARENA_SIZE], rbp

    ; Allocate arena via anonymous mmap
    mov     rdi, rbp
    call    sys_mmap_anon
    test    rax, rax
    js      .err_arena
    mov     [rbx + CTX_ARENA_BASE], rax

    ; Relocate all 20 CTX_BUF_* offsets -> absolute pointers
    lea     rcx, [rbx + CTX_BUF_X]
    mov     edx, 20
.reloc_lp:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc_lp
    lea     rcx, [rbx + CTX_BUF_BX]     ; and the batched prefill buffers
    mov     edx, 8
.reloc2_lp:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc2_lp

%if FAST_Q8
    add     [rel g_attp], rax
%endif
    cmp     dword [rbx + CTX_IS_LFM2], 0
    je      .no_conv_cache
    add     [rbx + CTX_CONV_CACHE], rax
.no_conv_cache:
    ; Precompute exact FP64 RoPE inverse frequencies
    mov     rdi, [rbx + CTX_BUF_INV_FREQ]
    mov     rsi, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs

    xor     eax, eax                    ; success!
    jmp     .ret

.err_arena:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -4
    jmp     .ret
.err_bad_hdr:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -3
    jmp     .ret
%ifndef BARE_METAL
; Copy the weights into anonymous memory aligned to 2 MiB and marked
; MADV_HUGEPAGE: transparent huge pages cut TLB misses while the 614 MiB of
; weights stream through every token (a file mapping stays on 4 KiB pages).
.huge_copy:
    lea     rdi, [r14 + HUGE_2M]
    call    sys_mmap_anon
    test    rax, rax
    js      .huge_fail
    lea     r15, [rax + HUGE_2M - 1]
    and     r15, -HUGE_2M               ; 2 MiB aligned base
    mov     rdi, r15
    lea     rsi, [r14 + HUGE_2M - 1]
    and     rsi, -HUGE_2M
    mov     edx, MADV_HUGEPAGE
    mov     eax, SYS_madvise
    syscall
    xor     ebp, ebp                    ; bytes read
.huge_read:
    cmp     rbp, r14
    jae     .close_fd
    mov     edi, r13d
    lea     rsi, [r15 + rbp]
    mov     rdx, r14
    sub     rdx, rbp
    mov     eax, SYS_read
    syscall
    cmp     rax, -4                     ; EINTR
    je      .huge_read
    test    rax, rax
    jle     .huge_read_fail
    add     rbp, rax
    jmp     .huge_read
.huge_read_fail:
    mov     r15, -5
    jmp     .close_fd
.huge_fail:
    mov     r15, rax
    jmp     .close_fd
.err_mmap:
    mov     rax, -2
    jmp     .ret
.err_close:
    mov     rdi, r13
    call    sys_close
.err:
    mov     rax, -1
%endif
.ret:
    add     rsp, STAT_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint32 layer_layout(void): rbx = g_ctx with the dimensions, r15 = header.
; Offsets of the seven projections in a layer (g_proj_off) and their weight
; types (g_wt): Q8_0, or in a v4 file Q4_0 / Q4_K where HDR_Q4_MASK has the
; bit. Rows are K + (K >> scale_shift) bytes (Q8_0) or K/2 + K/16 (Q4); each
; matrix starts 64-byte aligned, except that k, v and up follow q, k and gate
; directly (fused matmuls). The layer size must match the header's stride.
; Also the embedding's type and row stride, g_q4_on, and g_lmh_off: 0 when
; the embedding is the LM head (HDR_FLAG_TIED_EMB, offset 112 = 0), else
; (Qwen3-8B) the offset 112 of a Q8_0 [vocab, dim] LM head with the
; embedding's row layout, 64-byte aligned and inside the file (upstream's
; format; the embedding is then Q8_0). Refused: anything else and
; K > Q8_MAX_K. eax = 0 if valid.
; ----------------------------------------------------------------------------
layer_layout:
    push    r12
    push    r13
    push    r14
    xor     r8d, r8d                    ; Q4 projections (mask)
    xor     r9d, r9d                    ; their type: 1 Q4_0, 2 Q4_K
    xor     r10d, r10d                  ; embedding type
    xor     r11d, r11d                  ; offset of an untied LM head
    cmp     dword [rbx + CTX_IS_LFM2], 0
    jne     .emb                        ; ALF2: descriptors, Q8_0 only, tied
    mov     r11, [r15 + HDR_OFF_LM_HEAD]
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_TIED_EMB
    jz      .untied
    test    r11, r11                    ; tied: offset 112 = 0
    jnz     .bad
    jmp     .head_ok
.untied:
    test    r11, r11
    jz      .bad
    test    r11d, 63
    jnz     .bad
    cmp     r11, 128                    ; past the header
    jb      .bad
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_Q4_EMBED
    jnz     .bad
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rax, [rbx + CTX_DIM]
    mov     rdx, rax
    shr     rdx, cl
    add     rax, rdx                    ; Q8_0 row stride of dim
    imul    rax, [rbx + CTX_VOCAB_SIZE]
    add     rax, r11
    jc      .bad
    cmp     rax, [rbx + CTX_MMAP_SIZE]
    ja      .bad
.head_ok:
    cmp     dword [r15 + HDR_VERSION], ASMBIN_VERSION_V4
    jne     .groups
    mov     ecx, [r15 + HDR_FLAGS]
    test    ecx, HDR_FLAG_FP16_SCALES
    jz      .bad
    test    ecx, HDR_FLAG_Q4_EMBED
    setnz   r10b
    test    ecx, HDR_FLAG_Q4_LAYERS
    jz      .groups
    mov     r8d, [r15 + HDR_Q4_MASK]
    and     r8d, 0x7F
    jnz     .mask_set
    mov     r8d, 0x7F
.mask_set:
    mov     r9d, 1
    test    ecx, HDR_FLAG_Q4K
    jz      .groups
    mov     r9d, 2
.groups:
    mov     eax, r8d                    ; the fused Q/K/V and gate/up matmuls
    and     eax, 0x07                   ; need one type per group
    jz      .qkv_ok
    cmp     eax, 0x07
    jne     .bad
.qkv_ok:
    mov     eax, r8d
    and     eax, 0x30
    jz      .gu_ok
    cmp     eax, 0x30
    jne     .bad
.gu_ok:
    mov     r12, [rbx + CTX_DIM]        ; the four norm vectors come first
    add     r12, [rbx + CTX_HEAD_DIM]
    shl     r12, 3                      ; 4 * (2 * dim + 2 * head_dim)
    xor     r13d, r13d                  ; projection i
    lea     r14, [rel proj_dims]
.proj:
    movzx   eax, byte [r14 + r13*2]
    mov     rdx, [rbx + rax]            ; M
    movzx   eax, byte [r14 + r13*2 + 1]
    mov     rsi, [rbx + rax]            ; K
    cmp     rsi, Q8_MAX_K               ; activation buffers, Q4_K header table
    ja      .bad
    xor     edi, edi                    ; type
    bt      r8d, r13d
    jnc     .q8
    mov     edi, r9d
    mov     eax, 63                     ; Q4_0: K % 64 == 0, Q4_K: K % 256 == 0
    cmp     edi, 2
    jne     .gran
    mov     eax, 255
.gran:
    test    rsi, rax
    jnz     .bad
    mov     rax, rsi
    shr     rax, 1
    shr     rsi, 4
    add     rsi, rax                    ; row stride K/2 + K/16
    jmp     .stride
.q8:
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rax, rsi
    shr     rax, cl
    add     rsi, rax                    ; row stride K + (K >> shift)
.stride:
    lea     rax, [rel g_wt]
    mov     [rax + r13*4], edi
    lea     rax, [r12 + 63]
    and     rax, -64
    cmp     r13d, 1                     ; k, v, up: no padding before them
    je      .contiguous
    cmp     r13d, 2
    je      .contiguous
    cmp     r13d, 5
    jne     .placed
.contiguous:
    cmp     rax, r12
    jne     .bad
.placed:
    lea     rcx, [rel g_proj_off]
    mov     [rcx + r13*8], rax
    imul    rdx, rsi
    lea     r12, [rax + rdx]
    inc     r13d
    cmp     r13d, 7
    jb      .proj
    add     r12, 63
    and     r12, -64
    cmp     r12, [r15 + HDR_LAYER_STRIDE]
    jne     .bad
.emb:
    mov     [rel g_lmh_off], r11
    mov     [rel g_emb_wt], r10d
    mov     rsi, [rbx + CTX_DIM]
    test    r10d, r10d
    jz      .emb_q8
    test    rsi, 63
    jnz     .bad
    mov     rax, rsi
    shr     rax, 1
    shr     rsi, 4
    add     rsi, rax
    jmp     .emb_set
.emb_q8:
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rax, rsi
    shr     rax, cl
    add     rsi, rax
.emb_set:
    mov     [rel g_emb_rs], rsi
    or      r8d, r10d
    setnz   al
    movzx   eax, al
    mov     [rel g_q4_on], eax          ; quantization writes the x sums
    xor     eax, eax
    jmp     .ret
.bad:
    mov     eax, 1
.ret:
    pop     r14
    pop     r13
    pop     r12
    ret

; emb_row: dequant_row_q8_0 / dequant_row_q4_0 for the embedding's type
emb_row:
    cmp     dword [rel g_emb_wt], 0
    jne     dequant_row_q4_0
    jmp     dequant_row_q8_0

; ----------------------------------------------------------------------------
; void model_free(void)
; Unmaps arena and .asmbin file cleanly.
; ----------------------------------------------------------------------------
model_free:
    push    rbx
    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_ARENA_BASE]
    test    rdi, rdi
    jz      .unmap_model
    mov     rsi, [rbx + CTX_ARENA_SIZE]
    call    sys_munmap
.unmap_model:
    mov     rdi, [rbx + CTX_MMAP_BASE]
    test    rdi, rdi
    jz      .done
    mov     rsi, [rbx + CTX_MMAP_SIZE]
    call    sys_munmap
.done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void transformer_forward(uint32 token_id, uint64 pos, int compute_logits)
; rdi = token_id, rsi = pos, rdx = compute_logits (0 during non-final prefill)
; ----------------------------------------------------------------------------
transformer_forward:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Reserve 128 bytes of stack locals (6 pushes=48 + 128 + 8(ret)=184 -> use 136 for 16B align!)
    sub     rsp, 136
    ; Stack locals:
    ;   [rsp + 0]  = pos
    ;   [rsp + 8]  = compute_logits
    ;   [rsp + 16] = layer_idx l
    ;   [rsp + 24] = p_in_norm
    ;   [rsp + 32] = p_q_norm
    ;   [rsp + 40] = p_k_norm
    ;   [rsp + 48] = p_post_norm
    ;   [rsp + 56] = p_q_proj
    ;   [rsp + 64] = p_k_proj
    ;   [rsp + 72] = p_v_proj
    ;   [rsp + 80] = p_o_proj
    ;   [rsp + 88] = p_gate_proj
    ;   [rsp + 96] = p_up_proj
    ;   [rsp + 104]= p_down_proj
    ;   [rsp + 112]= att_scale (float32)
    ;   [rsp + 116]= gqa_ratio (uint32)
    ;   [rsp + 120]= layer_kv_base_bytes (g_kv_off[l])

    mov     [rsp + 0], rsi              ; pos
    mov     [rsp + 8], rdx              ; compute_logits
    lea     rbx, [rel g_ctx]

    ; Precompute att_scale = 1.0f / sqrt(head_dim) and gqa_ratio = n_heads / n_kv_heads
    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp + 112], xmm1

    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rsp + 116], eax

    ; 1. Embedding lookup: dequantize row token_id of embed_tokens into buf_x
    mov     rax, [rbx + CTX_DIM]
    imul    rdi, [rel g_emb_rs]
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, rax                    ; dim
    call    emb_row

    ; 2. Compute RoPE cos/sin tables ONCE for this position (reused by all 28 layers!)
    mov     rdi, [rbx + CTX_BUF_COS]
    mov     rsi, [rbx + CTX_BUF_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1                      ; half_dim
    mov     r8,  [rsp + 0]              ; pos
    call    compute_rope_cs

    ; 3. Transformer Layer Loop (l = 0 .. n_layers - 1)
    mov     qword [rsp + 16], 0

.layer_lp:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done

    ; Compute all 11 tensor pointers for layer l (matching export_weights.py layout)
    imul    rax, [rbx + CTX_LAYER_STRIDE]
    add     rax, [rbx + CTX_LAYERS_PTR]

    cmp     dword [rbx + CTX_IS_LFM2], 0
    jne     .descriptor
    mov     qword [rsp + 128], 0         ; no short convolution
    mov     [rsp + 24], rax             ; in_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 32], rax             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 40], rax             ; k_norm
    add     rax, rcx
    mov     [rsp + 48], rax             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; q, k, v, o, gate, up, down: offsets from layer_layout (Q8_0 / Q4 rows)
    mov     rax, [rsp + 24]
    lea     rcx, [rel g_proj_off]
%assign i 0
%rep 7
    mov     rdx, [rcx + 8*i]
    add     rdx, rax
    mov     [rsp + 56 + 8*i], rdx
%assign i i+1
%endrep

    jmp     .input_norm
.descriptor:
    ; Resolve absolute offsets in the validated ALF2 descriptor. Zero taps
    ; select attention; nonzero taps select a stateful causal convolution.
    mov     r10, [rbx + CTX_MMAP_BASE]
%macro RESOLVE 2
    mov     rcx, [rax + 8*%2]
    add     rcx, r10
    mov     [rsp + %1], rcx
%endmacro
    RESOLVE 24,1
    RESOLVE 48,2
    RESOLVE 32,3
    RESOLVE 40,4
    RESOLVE 56,5
    RESOLVE 80,8
    RESOLVE 88,10
    RESOLVE 104,12
    mov     rcx, [rax + 8*9]
    test    rcx, rcx
    jz      .taps_set
    add     rcx, r10
.taps_set:
    mov     [rsp + 128], rcx
.input_norm:
    ; --- 3a. Input RMSNorm: buf_xb = rmsnorm(buf_x, in_norm) ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rsp + 24]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    cmp     qword [rsp + 128], 0
    je      .attention
    ; Project B,C,x into the FFN scratch (3*dim <= hidden_dim); it is
    ; consumed before the gate/up projection. Keep per-layer history separate.
    mov     rdi, [rsp + 56]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_GATE]
    mov     r8,  [rbx + CTX_DIM]
    lea     rcx, [r8 + r8*2]
    SET_WTYPE 0
    call    tp_matmul_q8_0
    mov     r12, [rsp + 16]
    imul    r12, 2*1536*4
    add     r12, [rbx + CTX_CONV_CACHE]
    cmp     qword [rsp], 0
    jne     .have_history
    mov     rdi, r12                    ; /clear, new prompt, or context reset
    xor     eax, eax
    mov     ecx, 1536
    rep stosq
.have_history:
    mov     rdi, [rbx + CTX_BUF_ATT_OUT]
    mov     rsi, [rbx + CTX_BUF_GATE]
    mov     rdx, [rsp + 128]
    mov     rcx, r12
    mov     r8,  [rbx + CTX_DIM]
    call    lfm2_shortconv_step
    jmp     .att_done
.attention:
    ; --- 3b. Fused Q + K + V projection in ONE parallel matmul (zero padding between q/k/v!) ---
    mov     rdi, [rsp + 56]             ; q_proj (contiguous with k_proj, v_proj)
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_Q]      ; buf_q (contiguous with buf_k, buf_v)
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]     ; M = q_dim + 2*kv_dim (4096)
    mov     r8,  [rbx + CTX_DIM]        ; K = dim (1024)
    SET_WTYPE 0
    call    tp_matmul_q8_0

    mov     rax, [rsp + 16]             ; l
    lea     rcx, [rel g_kv_off]
    mov     rax, [rcx + rax*8]          ; layer_kv_base_bytes
    mov     [rsp + 120], rax
%if FAST_Q8
    ; Qwen3 (head_dim 128, an even number of query heads per kv head): the
    ; attention items take QK-norm, RoPE and the K/V rows of their heads with
    ; them (ap_decode_prep) instead of this thread running 3c-3e alone
    mov     eax, [rsp + 116]            ; gqa_ratio
    test    eax, 1
    jnz     .serial_prep
    cmp     qword [rbx + CTX_HEAD_DIM], 128
    jne     .serial_prep
    mov     rax, [rsp + 32]
    mov     [rel ab_qnorm], rax
    mov     rax, [rsp + 40]
    mov     [rel ab_knorm], rax
    inc     dword [rel ab_stamp]
    mov     qword [rel ab_prep], 1
    jmp     .att_setup
.serial_prep:
%endif

    ; --- 3c. Qwen3 QK-Norm (RMSNorm per head over head_dim, in-place) ---
    mov     r12, [rbx + CTX_BUF_Q]
    mov     r13, [rbx + CTX_N_HEADS]
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes
.qnorm_lp:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 32]             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .qnorm_lp

    mov     r12, [rbx + CTX_BUF_K]
    mov     r13, [rbx + CTX_N_KV_HEADS]
.knorm_lp:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 40]             ; k_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .knorm_lp

    ; --- 3d. Split-half RoPE on Q and K ---
    mov     rdi, [rbx + CTX_BUF_Q]
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

    mov     rdi, [rbx + CTX_BUF_K]
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

    ; --- 3e. Store K, V at contiguous cache[l, kv_h, pos, head_dim] ---
    mov     rax, [rsp + 120]            ; layer_kv_base_bytes

%if FAST_Q8
    ; Head-major contiguous KV layout: cache[l, kv_h, pos, head_dim]
    ; Eliminates 4KB L1D set aliasing & TLB thrashing across timesteps!
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes (512)
    mov     r10, r14
    mov     rcx, [rel g_kv16]
    shr     r10, cl                     ; bytes of a cache row (f32, f16)
    mov     r15, [rbx + CTX_MAX_SEQ]
    imul    r15, r10                    ; kv_head_stride = max_seq * row bytes
    mov     rcx, [rsp + 0]              ; pos
    imul    rcx, r10                    ; pos_off = pos * row bytes
    add     rax, rcx                    ; layer_kv_base + pos_off

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     r8,  [rbx + CTX_BUF_V]
    mov     r12, [rbx + CTX_N_KV_HEADS]
.kv_head_lp:
    xor     r9d, r9d
    xor     r11d, r11d
    cmp     qword [rel g_kv16], 0
    jne     .kv16_lp
.kv_copy_lp:
    cmp     r9, r14
    jae     .kv_head_next
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    jmp     .kv_copy_lp
.kv16_lp:                               ; f16 cache: VCVTPS2PH, round to nearest even
    cmp     r9, r14
    jae     .kv_head_next
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vcvtps2ph [rdi + r11], ymm0, 0
    vcvtps2ph [rdx + r11], ymm1, 0
    add     r9, 32
    add     r11, 16
    jmp     .kv16_lp
.kv_head_next:
    add     rsi, r14
    add     r8,  r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kv_head_lp

.att_setup:
    ; --- 3f. Attention. Qwen3 (head_dim 128, an even number of query heads
    ; per kv head): pool items of two query heads (attn_pair_item); LFM2
    ; (head_dim 64, three query heads per kv head): of the three
    ; (attn_tri_item). An item reads the K and V rows of its kv head once;
    ; otherwise one query head per item (gqa_attn_range) ---
    mov     eax, [rsp + 116]            ; gqa_ratio
    mov     [rel ab_gqa], rax
    mov     rax, [rsp + 120]
    mov     [rel ab_kvbase], rax
    mov     rax, [rsp + 0]
    mov     [rel ab_pos0], rax
    mov     eax, [rsp + 112]
    mov     [rel ab_scale], eax
    mov     eax, 1                      ; one group of one token
    mov     [rel ab_b], rax
    mov     [rel ab_grp], rax
    mov     [rel ab_ngrp], rax
    mov     qword [rel ab_quant], 0     ; f32 outputs in buf_att_out
    mov     rax, [rbx + CTX_BUF_Q]
    mov     [rel ab_qbase], rax
    mov     rax, [rbx + CTX_BUF_ATT_SCR]
    mov     [rel ab_sbase], rax
    mov     rax, [rbx + CTX_BUF_ATT_OUT]
    mov     [rel ab_obase], rax
    mov     rax, [rel ab_gqa]
    lea     rdi, [rel attn_tri_item]
    mov     rsi, [rbx + CTX_N_KV_HEADS]
    cmp     rax, 3
    jne     .att_even
    cmp     qword [rbx + CTX_HEAD_DIM], 64
    je      .att_items
    jmp     .att_heads
.att_even:
    test    eax, 1
    jnz     .att_heads
    cmp     qword [rbx + CTX_HEAD_DIM], 128
    jne     .att_heads
    lea     rdi, [rel attn_pair_item]
    mov     rsi, [rbx + CTX_N_HEADS]
    shr     rsi, 1                      ; head pairs
    mov     qword [rel ab_nsl], 1       ; an item walks every slice and merges
    call    tp_for
    mov     qword [rel ab_prep], 0
    jmp     .att_done
.att_items:
    call    tp_for
    mov     qword [rel ab_prep], 0
    jmp     .att_done
.att_heads:
    mov     rdi, [rsp + 120]            ; layer_kv_base
    mov     rsi, [rsp + 0]              ; pos
    mov     edx, [rsp + 116]            ; gqa_ratio (upper 32 bits)
    shl     rdx, 32
    mov     eax, [rsp + 112]            ; att_scale float32 bits (lower 32 bits)
    or      rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
    call    tp_gqa_attn
%else
    ; Legacy layout: cache[l, pos, kv_h, head_dim]
    mov     rcx, [rsp + 0]              ; pos
    imul    rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2
    add     rax, rcx                    ; total byte offset into k_cache / v_cache

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     r8,  [rbx + CTX_BUF_V]
    mov     rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2                      ; kv_bytes
    xor     r9d, r9d
.kv_copy_lp:
    cmp     r9, rcx
    jae     .kv_copy_done
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    jmp     .kv_copy_lp
.kv_copy_done:

    ; --- 3f. GQA Attention over all heads h = 0 .. n_heads - 1 ---
    xor     r12d, r12d                  ; h = 0
.head_lp:
    cmp     r12, [rbx + CTX_N_HEADS]
    jae     .att_done

    ; kv_h = h / gqa_ratio
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 116]           ; eax = kv_h
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2                      ; kv_h_bytes = kv_h * head_dim * 4
    mov     r13, rax                    ; r13 = kv_h_bytes

    ; q_head = buf_q + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax                    ; r14 = q_head

    ; Compute attention scores[0..pos]: dot(q_head, k_cache[l, t, kv_h]) * att_scale
    mov     r15, [rbx + CTX_BUF_K_CACHE]
    add     r15, [rsp + 120]            ; layer_k_base
    add     r15, r13                    ; k_ptr for t = 0
    mov     rbp, [rbx + CTX_KV_DIM]
    shl     rbp, 2                      ; step per timestep t = kv_dim * 4

    xor     ecx, ecx                    ; t = 0
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
.score_lp:
    cmp     rcx, [rsp + 0]
    ja      .scores_done
    push    rcx
    push    r11                         ; 2 pushes -> 16B aligned
    mov     rdi, r14                    ; q_head
    mov     rsi, r15                    ; k_vec
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    dot_f32_avx2                ; xmm0 = dot
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 112]     ; * att_scale
    vmovss  [r11 + rcx*4], xmm0
    add     r15, rbp
    inc     rcx
    jmp     .score_lp

.scores_done:
    ; Softmax scores[0..pos] (length = pos + 1)
    mov     rdi, [rbx + CTX_BUF_ATT_SCR]
    mov     rsi, [rsp + 0]
    inc     rsi
    call    softmax_avx2

    ; Zero att_head = buf_att_out + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax                    ; r14 = att_head

    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.zero_att:
    cmp     rax, rcx
    jae     .val_accum
    vmovups [r14 + rax], ymm0
    add     rax, 32
    jmp     .zero_att

.val_accum:
    ; Weighted sum of V vectors: att_head += probs[t] * v_cache[l, t, kv_h]
    mov     r15, [rbx + CTX_BUF_V_CACHE]
    add     r15, [rsp + 120]
    add     r15, r13                    ; v_ptr for t = 0
    xor     ecx, ecx
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
.val_lp:
    cmp     rcx, [rsp + 0]
    ja      .head_next
    vmovss  xmm0, [r11 + rcx*4]         ; prob[t]
    push    rcx
    push    r11
    mov     rdi, r14                    ; att_head
    mov     rsi, r15                    ; v_vec
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    saxpy_f32_avx2
    pop     r11
    pop     rcx
    add     r15, rbp
    inc     rcx
    jmp     .val_lp

.head_next:
    inc     r12
    jmp     .head_lp
%endif

.att_done:
    ; --- 3g. Output projection + residual: buf_x += o_proj @ buf_att_out ---
    mov     rdi, [rsp + 80]             ; o_proj
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_Q_DIM]
    SET_WTYPE 3
    call    tp_matmul_q8_0

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2

    ; --- 3h. Post-attention RMSNorm + SwiGLU MLP + residual ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rsp + 48]             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    ; Fused gate_proj + up_proj in ONE parallel matmul (contiguous in weights & arena!)
    mov     rdi, [rsp + 88]             ; gate_proj (contiguous with up_proj)
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_GATE]   ; buf_gate (contiguous with buf_up)
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx                    ; M = 2 * hidden_dim (6144)
    mov     r8,  [rbx + CTX_DIM]        ; K = dim (1024)
    SET_WTYPE 4
    call    tp_matmul_q8_0

    ; SwiGLU: buf_gate = silu(buf_gate) * buf_up
    mov     rdi, [rbx + CTX_BUF_GATE]
    mov     rsi, [rbx + CTX_BUF_UP]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    silu_mul_avx2

    ; down_proj + residual
    mov     rdi, [rsp + 104]            ; down_proj
    mov     rsi, [rbx + CTX_BUF_GATE]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_HIDDEN_DIM]
    SET_WTYPE 6
    call    tp_matmul_q8_0

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2

    inc     qword [rsp + 16]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 8], 0
    je      .done

    ; 4. Final RMSNorm + LM-head projection -> buf_logits
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    mov     rdi, [rel g_lmh_ptr]        ; the embedding when tied
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    mov     eax, [rel g_lmh_wt]         ; the LM head's weight type
    mov     [rel g_wtype], eax
    call    tp_matmul_q8_0

.done:
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void gqa_attn_range(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
;                     uint64 h0, uint64 h1)
; rdi = layer_kv_base, rsi = pos, rdx = (gqa_ratio << 32) | att_scale_bits,
; rcx = h0, r8 = h1
; Thread-safe parallel GQA attention over contiguous cache[l, kv_h, pos, hd].
; ----------------------------------------------------------------------------
gqa_attn_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 568                    ; 6 pushes(48) + 568 + ret(8) = 624 (16B aligned)
    ; [rsp + 0]  = layer_kv_base
    ; [rsp + 8]  = pos
    ; [rsp + 16] = att_scale (f32)
    ; [rsp + 20] = gqa_ratio (u32)
    ; [rsp + 24] = h1
    ; [rsp + 32] = kv_head_stride (max_seq * cache row bytes)
    ; [rsp + 40] = bytes of a cache row (head_dim * 4, f16: * 2)
    ; [rsp + 64] = an f16 row as f32 (512 bytes)

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx             ; att_scale bits
    shr     rdx, 32
    mov     [rsp + 20], edx             ; gqa_ratio
    mov     [rsp + 24], r8              ; h1

    lea     rbx, [rel g_ctx]
    mov     rbp, [rbx + CTX_HEAD_DIM]
    shl     rbp, 2                      ; rbp = head_bytes
    mov     rax, rbp                    ; (rcx = h0 still)
    cmp     qword [rel g_kv16], 0
    je      .rb_set
    shr     rax, 1
.rb_set:
    mov     [rsp + 40], rax             ; bytes of a cache row (step per t)
    imul    rax, [rbx + CTX_MAX_SEQ]
    mov     [rsp + 32], rax             ; kv_head_stride

    mov     r12, rcx                    ; h = h0
.h_lp:
    cmp     r12, [rsp + 24]
    jae     .h_done

    ; kv_h = h / gqa_ratio; r13 = layer_kv_base + kv_h * kv_head_stride
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 20]
    imul    rax, [rsp + 32]
    add     rax, [rsp + 0]
    mov     r13, rax

    ; q_head = buf_q + h * head_bytes
    mov     rax, r12
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax

    ; Private score buffer scr_h = buf_att_scr + h * max_seq * 4
    mov     r11, r12
    imul    r11, [rbx + CTX_MAX_SEQ]
    shl     r11, 2
    add     r11, [rbx + CTX_BUF_ATT_SCR]

    ; Scores[0..pos]: dot(q_head, k_cache[l, kv_h, t]) * att_scale
    mov     r15, [rbx + CTX_BUF_K_CACHE]
    add     r15, r13
    xor     ecx, ecx
.sc_lp:
    cmp     rcx, [rsp + 8]
    ja      .sc_done
    mov     rsi, r15
    cmp     qword [rel g_kv16], 0
    je      .sc_dot
    lea     rsi, [rsp + 64]             ; f16 cache: the row as f32 first
    xor     eax, eax
.sc_cvt:
    vcvtph2ps ymm0, [r15 + rax]
    vmovups [rsi + rax*2], ymm0
    add     rax, 16
    cmp     rax, [rsp + 40]
    jb      .sc_cvt
.sc_dot:
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    dot_f32_avx2
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 16]
    vmovss  [r11 + rcx*4], xmm0
    add     r15, [rsp + 40]             ; the next row, contiguous
    inc     rcx
    jmp     .sc_lp

.sc_done:
    push    r11
    sub     rsp, 8                      ; 16B align
    mov     rdi, r11
    mov     rsi, [rsp + 24]             ; pos (rsp+8 + 16 = rsp+24)
    inc     rsi
    call    softmax_avx2
    add     rsp, 8
    pop     r11

    ; Zero att_head = buf_att_out + h * head_bytes
    mov     rax, r12
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.z_lp:
    cmp     rax, rbp
    jae     .v_acc
    vmovups [r14 + rax], ymm0
    add     rax, 32
    jmp     .z_lp

.v_acc:
    mov     r15, [rbx + CTX_BUF_V_CACHE]
    add     r15, r13
    xor     ecx, ecx
.v_lp:
    cmp     rcx, [rsp + 8]
    ja      .h_next
    mov     rsi, r15
    cmp     qword [rel g_kv16], 0
    je      .v_saxpy
    lea     rsi, [rsp + 64]             ; f16 cache: the row as f32 first
    xor     eax, eax
.v_cvt:
    vcvtph2ps ymm1, [r15 + rax]
    vmovups [rsi + rax*2], ymm1
    add     rax, 16
    cmp     rax, [rsp + 40]
    jb      .v_cvt
.v_saxpy:
    vmovss  xmm0, [r11 + rcx*4]
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    saxpy_f32_avx2
    pop     r11
    pop     rcx
    add     r15, [rsp + 40]             ; the next row, contiguous
    inc     rcx
    jmp     .v_lp

.h_next:
    inc     r12
    jmp     .h_lp

.h_done:
    add     rsp, 568
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

%if FAST_Q8
; ----------------------------------------------------------------------------
; void attn_pair_item(uint64 item)
; Attention of query heads h and h + 1, which read one kv head (gqa is even,
; head_dim is 128), for tokens b0 .. b1 - 1, a group of ab_grp tokens of the
; ab_b of the pass, over the positions of one slice of ATT_SLICE: item =
; (pair * ab_ngrp + rank) * ab_nsl + slice, group ab_ngrp - 1 - rank, so the
; items of a pair are consecutive and the longest rows go first. Token b
; attends to positions 0 .. ab_pos0 + b; the item takes those in the slice.
; The rows are walked in chunks of ATT_CHUNK positions: the scores of every
; token of the group over a chunk while its K rows are in L1; per token and
; head softmax_part_avx2 over the slice (exp(score - the slice's maximum),
; the maximum and the sum into the token's slot); then the sums over V of
; these weights for every token over a chunk, the 4 blocks of 32 outputs of
; both heads in turn, kept between chunks. A token whose positions all lie in
; slice 0 sums into its outputs, which its item then multiplies by 1 / sum
; (and in prefill quantizes); the sums of the other tokens go to their slots
; and attn_merge_item finishes them. With many slices the whole pass is one
; group, so the K and V rows come from memory once per pass and head pair;
; the first token of a group also prefetches the lines of its walk ATT_VPF
; positions ahead, so the next chunk arrives while the group walks this one.
; Scores: tiles of 4 positions of both heads (AP_SCT): q of the two heads is
; loaded once per 8 floats and position group instead of once per position,
; one accumulator per score adds the 16 chunks in order, and each sum is
; reduced as ((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7)); the last 1-3 positions
; (AP_SC1) give the same bits as a tile would. The slices are fixed in the
; positions, so a token gets the same bits in a pass of any size, token by
; token and on any number of threads; dot_f32_avx2 and softmax_avx2
; (gqa_attn_range) compute in another order.
; Token b: q at ab_qbase + b * ab_qstride and outputs at ab_obase + b * q_dim
; * 4 (head h at h * 128 floats in both), scores at ab_sbase + b * n_heads *
; max_seq * 4 (head h at h * max_seq floats). Prefill: with ab_quant the 256
; outputs of a token are quantized into its slot of set q8b_x for the output
; projection. Decode: one group of one token, q in buf_q, f32 outputs in
; buf_att_out; an item is a head pair that walks every slice and merges them
; (ab_nsl = 1), as prefill items do when the slices alone would give fewer
; than two items per thread.
; ----------------------------------------------------------------------------
%define AP_KBASE 0
%define AP_VBASE 8
%define AP_B0    16
%define AP_B1    24
%define AP_H     32
%define AP_T0    40                     ; chunk of positions T0 .. T1 - 1
%define AP_T1    48
%define AP_B     56                     ; current token
%define AP_NL    64                     ; positions of the last token
%define AP_OUT   72                     ; outputs of the current token, head h
%define AP_KCUR  80                     ; K / V rows the loops read: the cache,
%define AP_VCUR  88                     ; or f32 copies of the chunk's f16 rows
%define AP_PFB   96                     ; token that prefetches V rows (-1: none)
%define AP_SCRP  104                    ; the f32 copy (64-byte aligned)
%define AP_RB    112                    ; bytes of an f16 cache row
%define AP_KH    120                    ; 1: f16 cache, one token: the loops widen
                                        ; the rows themselves (no copy)
%ifdef BARE_METAL
%define AP_EXT   120                    ; f32 cache only: 32 KiB stacks
%else
%define AP_EXT   (136 + ATT_CHUNK*512 + 64) ; past the f16 copy
%endif
%define AP_S     (AP_EXT + 0)           ; slice of ATT_SLICE positions
%define AP_P0    (AP_EXT + 8)           ; its first position
%define AP_PAIR  (AP_EXT + 16)          ; head pair
%define AP_SLAST (AP_EXT + 24)          ; last slice of the item
%define AP_SFST  (AP_EXT + 32)          ; first slice of the item
%define AP_GEND  (AP_EXT + 40)          ; positions of the group's last token
%define AP_CS    (AP_EXT + 48)          ; slice of the slot AP_SLOT gives
%define AP_FRAME (AP_EXT + 64)          ; 6 pushes + frame + ret = 0 mod 16

; rax = the partial slot of token r8 for the pair and slice AP_CS:
; g_attp + ((b * pairs + pair) * g_nsl_max + slice) * ATTP_SLOT, outputs of
; heads h, h + 1 at 0 and 512, the maxima at 1024, 1028, the sums at 1032, 1036
%macro AP_SLOT 0
    mov     rax, [rbx + CTX_N_HEADS]
    shr     rax, 1
    imul    rax, r8
    add     rax, [rsp + AP_PAIR]
    imul    rax, [rel g_nsl_max]
    add     rax, [rsp + AP_CS]
    imul    rax, rax, ATTP_SLOT
    add     rax, [rel g_attp]
%endmacro

; scores of positions rcx .. rcx + 3 of both heads, the K rows from rax (%1 =
; 32: f32 rows 512 bytes apart, 16: f16 rows 256 bytes apart): per chunk c of
; 8 floats, q of heads h, h + 1 (ymm8, ymm9) times the chunk of each row into
; one accumulator per score (ymm0-3: head h, ymm4-7: h + 1), then the sums as
; ((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7)), times att_scale (ymm15), into the score
; rows r14, r10 at rcx
%macro AP_SCT 1
%assign %%c 0
%rep 16
    vmovups ymm8, [r13 + 32*%%c]
    vmovups ymm9, [r13 + 512 + 32*%%c]
%assign %%k 0
%rep 4
%assign %%kb %%k + 4
%if %1 == 32
    vmovups ymm10, [rax + 512*%%k + 32*%%c]
%else
    vcvtph2ps ymm10, [rax + 256*%%k + 16*%%c]
%endif
%if %%c == 0
    vmulps  ymm%[%%k], ymm10, ymm8
    vmulps  ymm%[%%kb], ymm10, ymm9
%else
    vmulps  ymm11, ymm10, ymm8
    vmulps  ymm12, ymm10, ymm9
    vaddps  ymm%[%%k], ymm%[%%k], ymm11
    vaddps  ymm%[%%kb], ymm%[%%kb], ymm12
%endif
%assign %%k %%k + 1
%endrep
%assign %%c %%c + 1
%endrep
    vhaddps ymm0, ymm0, ymm1            ; [l01 l23 of t, t + 1 | l45 l67 ...]
    vhaddps ymm2, ymm2, ymm3
    vhaddps ymm0, ymm0, ymm2            ; [l0123 of t .. t + 3 | l4567 ...]
    vhaddps ymm4, ymm4, ymm5
    vhaddps ymm6, ymm6, ymm7
    vhaddps ymm4, ymm4, ymm6
    vperm2f128 ymm1, ymm0, ymm4, 0x20
    vperm2f128 ymm2, ymm0, ymm4, 0x31
    vaddps  ymm1, ymm1, ymm2            ; [4 scores of h | 4 of h + 1]
    vmulps  ymm1, ymm1, ymm15
    vmovups [r14 + rcx*4], xmm1
    vextractf128 [r10 + rcx*4], ymm1, 1
%endmacro

; the same for the one position rcx (K row rax), the same bits as in a tile
%macro AP_SC1 1
%assign %%c 0
%rep 16
%if %1 == 32
    vmovups ymm10, [rax + 32*%%c]
%else
    vcvtph2ps ymm10, [rax + 16*%%c]
%endif
%if %%c == 0
    vmulps  ymm0, ymm10, [r13 + 32*%%c]
    vmulps  ymm4, ymm10, [r13 + 512 + 32*%%c]
%else
    vmulps  ymm11, ymm10, [r13 + 32*%%c]
    vmulps  ymm12, ymm10, [r13 + 512 + 32*%%c]
    vaddps  ymm0, ymm0, ymm11
    vaddps  ymm4, ymm4, ymm12
%endif
%assign %%c %%c + 1
%endrep
    vhaddps ymm0, ymm0, ymm4            ; [l01 l23 of h, h + 1 | l45 l67 ...]
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vmulps  xmm0, xmm0, xmm15
    vmovss  [r14 + rcx*4], xmm0
    vmovshdup xmm1, xmm0
    vmovss  [r10 + rcx*4], xmm1
%endmacro

; value chunk j (8 floats at byte 32j of the d-block) times weights ymm8, ymm9
%macro AP_VC 3
    vmovups ymm10, [rax + 32*%1]
    vmulps  ymm11, ymm10, ymm8
    vmulps  ymm12, ymm10, ymm9
    vaddps  ymm%2, ymm%2, ymm11
    vaddps  ymm%3, ymm%3, ymm12
%endmacro

; the same from an f16 V row (8 values at byte 16j of the block)
%macro AP_VC16 3
    vcvtph2ps ymm10, [rax + 16*%1]
    vmulps  ymm11, ymm10, ymm8
    vmulps  ymm12, ymm10, ymm9
    vaddps  ymm%2, ymm%2, ymm11
    vaddps  ymm%3, ymm%3, ymm12
%endmacro

; the 32 outputs of block rax of both heads over position r11 (weights in the
; score rows r14, r10), then the next position (flags of r11 against r12)
%macro AP_VROW 0
    vbroadcastss ymm8, [r14 + r11*4]
    vbroadcastss ymm9, [r10 + r11*4]
    AP_VC   0, 0, 4
    AP_VC   1, 1, 5
    AP_VC   2, 2, 6
    AP_VC   3, 3, 7
    add     rax, 512
    inc     r11
    cmp     r11, r12
%endmacro

; the same over an f16 V row (rax: its block of 64 bytes)
%macro AP_VROW16 0
    vbroadcastss ymm8, [r14 + r11*4]
    vbroadcastss ymm9, [r10 + r11*4]
    AP_VC16 0, 0, 4
    AP_VC16 1, 1, 5
    AP_VC16 2, 2, 6
    AP_VC16 3, 3, 7
    add     rax, 256
    inc     r11
    cmp     r11, r12
%endmacro

; token r8 over the chunk: r12 = end of its positions in it, r14 = its scores
; of head h, r10 = of head h + 1
%macro AP_TOKEN 0
    mov     r12, [rel ab_pos0]
    lea     r12, [r12 + r8 + 1]
    cmp     r12, [rsp + AP_T1]
    cmova   r12, [rsp + AP_T1]
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, r8
    add     rax, [rsp + AP_H]
    imul    rax, rbp
    add     rax, [rel ab_sbase]
    mov     r14, rax
    lea     r10, [rax + rbp]
%endmacro

; next chunk of positions from rcx: T0 = rcx, T1 = min(rcx + ATT_CHUNK, NL)
%macro AP_CHUNK 0
    mov     [rsp + AP_T0], rcx
    add     rcx, ATT_CHUNK
    cmp     rcx, [rsp + AP_NL]
    cmova   rcx, [rsp + AP_NL]
    mov     [rsp + AP_T1], rcx
%endmacro

; ap_kv_setup (attn_pair_item / attn_tri_item, after their frame is set up;
; rax = byte offset of the kv head in the layer, [AP_RB] = bytes of its f16
; rows): the K and V rows of the kv head, the rows the loops read (the cache
; itself, until ap_cvt16 copies a chunk of an f16 cache), AP_KH (an f16 cache
; and a group of one token, as in decode: the loops widen the f16 rows
; themselves, each row once either way), the token that prefetches V rows
; ahead (the first of the group; none when f16 rows are copied, as the
; copies are already in L1) and the aligned f32 copy. Reads the frame
; through rsp + 8. Clobbers rax, rcx.
ap_kv_setup:
    add     rax, [rel ab_kvbase]
    mov     rcx, [rbx + CTX_BUF_K_CACHE]
    add     rcx, rax
    mov     [rsp + 8 + AP_KBASE], rcx   ; K rows of the kv head
    mov     [rsp + 8 + AP_KCUR], rcx
    add     rax, [rbx + CTX_BUF_V_CACHE]
    mov     [rsp + 8 + AP_VBASE], rax   ; V rows
    mov     [rsp + 8 + AP_VCUR], rax
%ifdef BARE_METAL                       ; f32 cache only
    mov     rax, [rsp + 8 + AP_B0]
    mov     rcx, -1
    cmp     qword [rel g_kv16], 0
    cmovne  rax, rcx
    mov     [rsp + 8 + AP_PFB], rax
%else
    xor     ecx, ecx
    cmp     qword [rel g_kv16], 0
    je      .kh
    mov     rax, [rsp + 8 + AP_B1]
    sub     rax, [rsp + 8 + AP_B0]
    cmp     rax, 1
    sete    cl
.kh:
    mov     [rsp + 8 + AP_KH], rcx
    mov     rax, [rsp + 8 + AP_B0]
    cmp     qword [rel g_kv16], 0
    je      .pfb
    test    ecx, ecx
    jnz     .pfb
    mov     rax, -1
.pfb:
    mov     [rsp + 8 + AP_PFB], rax
%endif
    lea     rax, [rsp + 8 + AP_SCRP + 16 + 63]
    and     rax, -64
    mov     [rsp + 8 + AP_SCRP], rax
    ret

; ap_cvt16 (rsi = the K or V rows of the kv head; the chunk AP_T0 .. AP_T1 - 1
; of the caller's frame): with an f16 cache, the rows of the chunk as f32 into
; the copy at AP_SCRP (VCVTPH2PS, exact), the source prefetched KV_CVT_PF
; bytes ahead; rax = the base the loops take (f32 row t at rax + t * 2 *
; AP_RB), so every token and core computes on the same widened values and
; the paths stay bit-identical with each other. f32 cache: rax = rsi.
; Clobbers rax, rcx, rdx, rsi, r9, ymm0-ymm3.
ap_cvt16:
    mov     rax, rsi
    cmp     qword [rel g_kv16], 0
    je      .ret
%ifndef BARE_METAL
    cmp     qword [rsp + 8 + AP_KH], 0
    jne     .ret
%endif
    mov     rcx, [rsp + 8 + AP_RB]
    mov     rax, [rsp + 8 + AP_T0]
    imul    rax, rcx
    add     rsi, rax                    ; f16 row T0
    mov     rdx, [rsp + 8 + AP_T1]
    sub     rdx, [rsp + 8 + AP_T0]
    imul    rdx, rcx                    ; f16 bytes of the chunk
    mov     r9, [rsp + 8 + AP_SCRP]
    lea     rax, [rax + rax]            ; T0 * f32 row bytes
    neg     rax
    add     rax, r9
.lp:
    prefetcht0 [rsi + KV_CVT_PF]
    vcvtph2ps ymm0, [rsi]
    vcvtph2ps ymm1, [rsi + 16]
    vcvtph2ps ymm2, [rsi + 32]
    vcvtph2ps ymm3, [rsi + 48]
    vmovaps [r9], ymm0
    vmovaps [r9 + 32], ymm1
    vmovaps [r9 + 64], ymm2
    vmovaps [r9 + 96], ymm3
    add     rsi, 64
    add     r9, 128
    sub     rdx, 64
    ja      .lp
.ret:
    ret

; ap_decode_prep (decode with ab_prep = 1; rdi = item = head pair, h = 2 rdi):
; the per-head steps the single-token path ran on one thread before the
; attention. QK-norm and RoPE of query heads h and h + 1; for the first pair of
; a kv head also QK-norm and RoPE of its k head and the copy of its K and V
; rows into the caches at pos0, then kv_ready of the head = ab_stamp. Later
; pairs of the kv head (more than two query heads per kv head) wait for that.
; The same calls on the same values as before, so the bits stay the same.
ap_decode_prep:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     rbx, [rel g_ctx]
    lea     r12, [rdi + rdi]            ; h
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; bytes of a head
    mov     r13, r12
    imul    r13, r14
    add     r13, [rbx + CTX_BUF_Q]      ; q of head h
    mov     r15d, 2
.q:
    mov     rdi, r13
    mov     rsi, r13
    mov     rdx, [rel ab_qnorm]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, r13
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     ecx, 1
    mov     r8, [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2
    add     r13, r14
    dec     r15d
    jnz     .q
    mov     rax, r12
    xor     edx, edx
    div     qword [rel ab_gqa]          ; rax = kv head, rdx = h mod gqa
    mov     r12, rax
    lea     r15, [rel kv_ready]
    test    rdx, rdx
    jnz     .wait
    mov     r13, r12
    imul    r13, r14
    add     r13, [rbx + CTX_BUF_K]      ; k of the kv head
    mov     rdi, r13
    mov     rsi, r13
    mov     rdx, [rel ab_knorm]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, r13
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     ecx, 1
    mov     r8, [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2
    mov     rax, r12                    ; (kv head * max_seq + pos0) * row bytes
    imul    rax, [rbx + CTX_MAX_SEQ]
    add     rax, [rel ab_pos0]
    imul    rax, r14
    mov     rcx, [rel g_kv16]
    shr     rax, cl                     ; f16 rows: half the bytes
    add     rax, [rel ab_kvbase]
    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     r8, r12
    imul    r8, r14
    add     r8, [rbx + CTX_BUF_V]       ; v of the kv head
    xor     r9d, r9d
    xor     r10d, r10d
    test    rcx, rcx
    jnz     .st16
.st:
    vmovups ymm0, [r13 + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    cmp     r9, r14
    jb      .st
    jmp     .publish
.st16:                                  ; f16 cache: VCVTPS2PH, round to nearest even
    vmovups ymm0, [r13 + r9]
    vmovups ymm1, [r8 + r9]
    vcvtps2ph [rdi + r10], ymm0, 0
    vcvtps2ph [rdx + r10], ymm1, 0
    add     r9, 32
    add     r10, 16
    cmp     r9, r14
    jb      .st16
.publish:
    mov     eax, [rel ab_stamp]
    mov     [r15 + r12*4], eax          ; after the rows: x86 keeps the order of stores
    jmp     .done
.wait:
    mov     eax, [rel ab_stamp]
.spin:
    cmp     [r15 + r12*4], eax
    je      .done
    pause
    jmp     .spin
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

attn_pair_item:
    cmp     qword [rel ab_prep], 0
    je      .no_prep
    push    rdi
    call    ap_decode_prep
    pop     rdi
.no_prep:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, AP_FRAME
    lea     rbx, [rel g_ctx]
    mov     rax, rdi
    xor     edx, edx
    div     qword [rel ab_nsl]          ; rax = pair * ab_ngrp + rank, rdx = slice
    mov     [rsp + AP_SFST], rdx
    mov     [rsp + AP_SLAST], rdx
    xor     edx, edx
    div     qword [rel ab_ngrp]         ; rax = head pair, rdx = rank of the group
    mov     [rsp + AP_PAIR], rax
    mov     r8, [rel ab_ngrp]
    dec     r8
    sub     r8, rdx
    imul    r8, [rel ab_grp]            ; r8 = b0
    mov     [rsp + AP_B0], r8
    add     r8, [rel ab_grp]
    cmp     r8, [rel ab_b]
    cmova   r8, [rel ab_b]              ; r8 = b1
    mov     [rsp + AP_B1], r8
    add     r8, [rel ab_pos0]           ; positions of the last token
    cmp     qword [rel ab_nsl], 1
    jne     .one_slice
    lea     rcx, [r8 - 1]               ; ab_nsl = 1: every slice of the group
    shr     rcx, ATT_SLICE_SHIFT
    mov     [rsp + AP_SLAST], rcx
    jmp     .slices_set
.one_slice:
    mov     rcx, [rsp + AP_SFST]
    shl     rcx, ATT_SLICE_SHIFT
    cmp     rcx, r8
    jae     .ret                        ; no token of the group reaches the slice
.slices_set:
    mov     [rsp + AP_GEND], r8
    add     rax, rax
    mov     [rsp + AP_H], rax           ; h
    mov     rbp, [rbx + CTX_MAX_SEQ]
    shl     rbp, 2                      ; rbp = score row bytes
    xor     edx, edx
    div     qword [rel ab_gqa]          ; kv head
    imul    rax, rbp
    mov     ecx, 7
    sub     rcx, [rel g_kv16]
    shl     rax, cl                     ; kv_h * max_seq * 512 (f16: 256)
    mov     qword [rsp + AP_RB], 256
    call    ap_kv_setup

    mov     rax, [rsp + AP_SFST]
    mov     [rsp + AP_S], rax
    mov     rax, [rsp + AP_B1]          ; one token (decode): one walk over all
    sub     rax, [rsp + AP_B0]          ; the slices, so the K and then the V
    cmp     rax, 1                      ; rows stream in order; the phases
    jne     .slice                      ; still keep every slice apart
    mov     rax, [rsp + AP_SLAST]
    mov     [rsp + AP_S], rax           ; (no further walk)
    mov     rax, [rsp + AP_SFST]
    shl     rax, ATT_SLICE_SHIFT
    mov     [rsp + AP_P0], rax
    mov     rax, [rsp + AP_SLAST]
    inc     rax
    shl     rax, ATT_SLICE_SHIFT        ; end of the item's last slice
    cmp     rax, [rsp + AP_GEND]
    cmova   rax, [rsp + AP_GEND]
    mov     [rsp + AP_NL], rax
    mov     rcx, [rsp + AP_P0]          ; the walk's first chunk
    jmp     .walk
.slice:                                 ; positions P0 .. NL - 1 of slice AP_S
    mov     rcx, [rsp + AP_S]
    shl     rcx, ATT_SLICE_SHIFT
    mov     [rsp + AP_P0], rcx
    lea     rax, [rcx + ATT_SLICE]
    cmp     rax, [rsp + AP_GEND]
    cmova   rax, [rsp + AP_GEND]
    mov     [rsp + AP_NL], rax
.walk:

    ; Scores of both heads over the slice, 4 positions at a time
.sc_chunk:
    AP_CHUNK
    mov     rsi, [rsp + AP_KBASE]
    call    ap_cvt16
    mov     [rsp + AP_KCUR], rax
    mov     r8, [rsp + AP_B0]
.sc_tok:
    mov     [rsp + AP_B], r8
    AP_TOKEN
    mov     rcx, [rsp + AP_T0]
    cmp     rcx, r12
    jae     .sc_next
    mov     r13, [rel ab_qstride]
    imul    r13, r8
    add     r13, [rel ab_qbase]
    mov     rax, [rsp + AP_H]
    shl     rax, 9
    add     r13, rax                    ; r13 = q of head h (h + 1 at +512)
    mov     r15, [rsp + AP_KCUR]
    vbroadcastss ymm15, [rel ab_scale]
%ifndef BARE_METAL
    cmp     qword [rsp + AP_KH], 0
    jne     .sc_lp16
%endif
    mov     rax, [rsp + AP_B1]          ; one token: position by position, so
    sub     rax, [rsp + AP_B0]          ; the K rows are read in order (AP_SC1
    cmp     rax, 1                      ; gives the bits of a tile)
    je      .sc_one
.sc_lp:                                 ; tiles of 4 positions
    lea     rax, [rcx + 4]
    cmp     rax, r12
    ja      .sc_one
    mov     rax, rcx
    shl     rax, 9
    add     rax, r15                    ; K row of position t
    AP_SCT  32
    add     rcx, 4
    jmp     .sc_lp
.sc_one:                                ; the last 1-3
    cmp     rcx, r12
    jae     .sc_next
    mov     rax, rcx
    shl     rax, 9
    add     rax, r15
    AP_SC1  32
    inc     rcx
    jmp     .sc_one
%ifndef BARE_METAL
.sc_lp16:                               ; f16 K rows (one token), widened as
.sc_one16:                              ; loaded, position by position
    cmp     rcx, r12
    jae     .sc_next
    mov     rax, rcx
    shl     rax, 8
    add     rax, r15
    AP_SC1  16
    inc     rcx
    jmp     .sc_one16
%endif
.sc_next:
    mov     r8, [rsp + AP_B]
    inc     r8
    cmp     r8, [rsp + AP_B1]
    jb      .sc_tok
    mov     rcx, [rsp + AP_T1]
    cmp     rcx, [rsp + AP_NL]
    jb      .sc_chunk

    ; Softmax part of both heads of every token per slice of the walk:
    ; exp(score - the slice's maximum) in place, the maximum and the sum into
    ; the token's slot of that slice
    mov     r8, [rsp + AP_B0]
.sm_tok:
    mov     [rsp + AP_B], r8
    mov     rax, [rel ab_pos0]
    lea     rax, [rax + r8 + 1]         ; positions of token b
    cmp     rax, [rsp + AP_NL]
    cmova   rax, [rsp + AP_NL]
    mov     [rsp + AP_T1], rax          ; its end in the walk
    mov     r13, [rsp + AP_P0]          ; start of the current slice part
.sm_part:
    cmp     r13, [rsp + AP_T1]
    jae     .sm_next
    mov     r12, r13
    shr     r12, ATT_SLICE_SHIFT
    mov     [rsp + AP_CS], r12
    inc     r12
    shl     r12, ATT_SLICE_SHIFT        ; end of the slice
    cmp     r12, [rsp + AP_T1]
    cmova   r12, [rsp + AP_T1]
    mov     [rsp + AP_T0], r12          ; end of this part
    sub     r12, r13                    ; n
    mov     r8, [rsp + AP_B]
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, r8
    add     rax, [rsp + AP_H]
    imul    rax, rbp
    add     rax, [rel ab_sbase]
    lea     r14, [rax + r13*4]          ; scores of head h from the part's start
    AP_SLOT
    mov     r15, rax
    mov     rdi, r14
    mov     rsi, r12
    call    softmax_part_avx2
    vmovss  [r15 + 1024], xmm0
    vmovss  [r15 + 1032], xmm1
    lea     rdi, [r14 + rbp]
    mov     rsi, r12
    call    softmax_part_avx2
    vmovss  [r15 + 1028], xmm0
    vmovss  [r15 + 1036], xmm1
    mov     r13, [rsp + AP_T0]
    jmp     .sm_part
.sm_next:
    mov     r8, [rsp + AP_B]
    inc     r8
    cmp     r8, [rsp + AP_B1]
    jb      .sm_tok

    ; Outputs: per chunk and token, 4 blocks of 32 floats per head, from zero
    ; in the first chunk of the slice; a token with one slice sums into its
    ; outputs, a token with more into its slot
    mov     rcx, [rsp + AP_P0]
.v_chunk:
    AP_CHUNK
    mov     rsi, [rsp + AP_VBASE]
    call    ap_cvt16
    mov     [rsp + AP_VCUR], rax
    mov     r8, [rsp + AP_B0]
.v_tok:
    mov     [rsp + AP_B], r8
    AP_TOKEN
    mov     rcx, [rsp + AP_T0]
    cmp     rcx, r12
    jae     .v_next
    mov     rax, [rel ab_pos0]
    add     rax, r8
    cmp     rax, ATT_SLICE
    jae     .v_slot
    mov     rax, [rbx + CTX_Q_DIM]
    imul    rax, r8
    shl     rax, 2
    mov     rdx, [rsp + AP_H]
    shl     rdx, 9
    add     rax, rdx
    add     rax, [rel ab_obase]
    jmp     .v_outp
.v_slot:
    mov     rax, rcx                    ; the slot of the chunk's slice
    shr     rax, ATT_SLICE_SHIFT
    mov     [rsp + AP_CS], rax
    AP_SLOT
.v_outp:
    mov     [rsp + AP_OUT], rax         ; sums of head h (h + 1 at +512)
    xor     r9d, r9d                    ; block byte offset
.v_blk:
    mov     rdx, [rsp + AP_OUT]
    add     rdx, r9
    test    ecx, ATT_SLICE - 1          ; from zero at the start of a slice
    jnz     .v_load
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    jmp     .v_go
.v_load:
    vmovups ymm0, [rdx]
    vmovups ymm1, [rdx + 32]
    vmovups ymm2, [rdx + 64]
    vmovups ymm3, [rdx + 96]
    vmovups ymm4, [rdx + 512]
    vmovups ymm5, [rdx + 544]
    vmovups ymm6, [rdx + 576]
    vmovups ymm7, [rdx + 608]
.v_go:
%ifndef BARE_METAL
    cmp     qword [rsp + AP_KH], 0
    jne     .v_go16
%endif
    mov     rax, rcx
    shl     rax, 9
    add     rax, [rsp + AP_VCUR]
    add     rax, r9                     ; block of the V row of position T0
    mov     r11, rcx
    cmp     r8, [rsp + AP_PFB]          ; the first token of the group also
    jne     .v_lp                       ; asks for the same lines of the row
.v_pf:                                  ; ATT_VPF positions ahead
    prefetcht0 [rax + ATT_VPF*512]
    prefetcht0 [rax + ATT_VPF*512 + 64]
    AP_VROW
    jb      .v_pf
    jmp     .v_st
.v_lp:
    AP_VROW
    jb      .v_lp
%ifndef BARE_METAL
    jmp     .v_st
.v_go16:                                ; f16 V rows, widened as loaded
    mov     rax, rcx
    shl     rax, 8
    add     rax, [rsp + AP_VCUR]
    mov     r11, r9
    shr     r11, 1
    add     rax, r11                    ; f16 block of the V row of position T0
    mov     r11, rcx
    cmp     r8, [rsp + AP_PFB]
    jne     .v_lp16
.v_pf16:
    prefetcht0 [rax + ATT_VPF*256]
    AP_VROW16
    jb      .v_pf16
    jmp     .v_st
.v_lp16:
    AP_VROW16
    jb      .v_lp16
%endif
.v_st:
    vmovups [rdx], ymm0
    vmovups [rdx + 32], ymm1
    vmovups [rdx + 64], ymm2
    vmovups [rdx + 96], ymm3
    vmovups [rdx + 512], ymm4
    vmovups [rdx + 544], ymm5
    vmovups [rdx + 576], ymm6
    vmovups [rdx + 608], ymm7
    add     r9, 128
    cmp     r9, 512
    jb      .v_blk
.v_next:
    mov     r8, [rsp + AP_B]
    inc     r8
    cmp     r8, [rsp + AP_B1]
    jb      .v_tok
    mov     rcx, [rsp + AP_T1]
    cmp     rcx, [rsp + AP_NL]
    jb      .v_chunk
    mov     rax, [rsp + AP_S]           ; the next slice of the item
    inc     rax
    mov     [rsp + AP_S], rax
    cmp     rax, [rsp + AP_SLAST]
    jbe     .slice

    ; Tokens with one slice (in the item of slice 0): outputs times 1 / sum,
    ; then in prefill their Q8_0 slot
    cmp     qword [rsp + AP_SFST], 0
    jne     .merge
    mov     qword [rsp + AP_CS], 0
    mov     r8, [rsp + AP_B0]
.q_tok:
    mov     [rsp + AP_B], r8
    mov     rax, [rel ab_pos0]
    add     rax, r8
    cmp     rax, ATT_SLICE
    jae     .q_next
    AP_SLOT
    vmovss  xmm0, [rel t_one]
    vdivss  xmm1, xmm0, [rax + 1032]
    vdivss  xmm2, xmm0, [rax + 1036]
    vshufps xmm1, xmm1, xmm1, 0
    vinsertf128 ymm1, ymm1, xmm1, 1     ; 1 / sum of head h
    vshufps xmm2, xmm2, xmm2, 0
    vinsertf128 ymm2, ymm2, xmm2, 1     ; of h + 1
    mov     rax, [rbx + CTX_Q_DIM]
    imul    rax, r8
    shl     rax, 2
    mov     rcx, [rsp + AP_H]
    shl     rcx, 9
    add     rax, rcx
    add     rax, [rel ab_obase]         ; outputs of head h
%assign i 0
%rep 16
    vmulps  ymm0, ymm1, [rax + 32*i]
    vmovups [rax + 32*i], ymm0
    vmulps  ymm0, ymm2, [rax + 512 + 32*i]
    vmovups [rax + 512 + 32*i], ymm0
%assign i i+1
%endrep
    cmp     qword [rel ab_quant], 0
    je      .q_next
    mov     rdi, rax                    ; heads h, h + 1 into the q8b slot of
    mov     esi, 256                    ; token b at element h * 128
    mov     rdx, r8
    mov     rcx, [rsp + AP_H]
    shl     rcx, 7
    lea     r8, [rel q8b_x]
    call    quantize_x_slot
.q_next:
    mov     r8, [rsp + AP_B]
    inc     r8
    cmp     r8, [rsp + AP_B1]
    jb      .q_tok
.merge:                                 ; an item that walked every slice
    cmp     qword [rel ab_nsl], 1       ; merges its tokens with more than
    jne     .ret                        ; one; else attn_merge_item does
    mov     r8, [rsp + AP_B0]
.mg_tok:
    mov     [rsp + AP_B], r8
    mov     rax, [rel ab_pos0]
    add     rax, r8
    cmp     rax, ATT_SLICE
    jb      .mg_next
    mov     rdi, r8
    mov     rsi, [rsp + AP_PAIR]
    call    ap_merge
.mg_next:
    mov     r8, [rsp + AP_B]
    inc     r8
    cmp     r8, [rsp + AP_B1]
    jb      .mg_tok
.ret:
    vzeroupper
    add     rsp, AP_FRAME
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void attn_merge_item(uint64 i)
; Token b = i / pairs, head pair i mod pairs, of a pass (or decode) whose last
; token reaches past the first slice of ATT_SLICE positions. A token with S
; slices has, per head and slice s, the maximum m_s of its scores, the sum
; l_s of exp(score - m_s) and the sums o_s of exp(score - m_s) * V in its
; slots (attn_pair_item). Per head: m = the largest m_s, f_s = exp(m_s - m),
; l = sum of l_s * f_s and o = sum of o_s * f_s, s in order, outputs o * (1 /
; l); in prefill then the Q8_0 slot of the token. A token with one slice
; returns: its item finished it.
; ----------------------------------------------------------------------------
%define MG_F     0                      ; f_s of the current head, up to 1024 slices
%define MG_FRAME 4104                   ; 6 pushes + frame + ret = 0 mod 16
attn_merge_item:
    mov     rax, rdi
    xor     edx, edx
    mov     rcx, [rel g_ctx + CTX_N_HEADS]
    shr     rcx, 1
    div     rcx
    mov     rdi, rax                    ; b
    mov     rsi, rdx                    ; pair
; ap_merge(b rdi, pair rsi): the merge of one token and head pair, also run by
; attn_pair_item when its item walked every slice (ab_nsl = 1)
ap_merge:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, MG_FRAME
    lea     rbx, [rel g_ctx]
    mov     r12, rdi                    ; b
    mov     r13, rsi                    ; pair
    mov     rax, [rel ab_pos0]
    add     rax, r12
    shr     rax, ATT_SLICE_SHIFT
    test    rax, rax
    jz      .ret                        ; one slice
    lea     r14, [rax + 1]              ; slices S
    mov     rax, [rbx + CTX_N_HEADS]
    shr     rax, 1
    imul    rax, r12
    add     rax, r13
    imul    rax, [rel g_nsl_max]
    imul    rax, rax, ATTP_SLOT
    add     rax, [rel g_attp]
    mov     r15, rax                    ; slot of slice 0
    mov     rax, [rbx + CTX_Q_DIM]
    imul    rax, r12
    shl     rax, 2
    mov     rdx, r13
    shl     rdx, 10                     ; h * 512 with h = 2 * pair
    add     rax, rdx
    add     rax, [rel ab_obase]
    mov     rbp, rax                    ; outputs of head h (h + 1 at +512)
    xor     r9d, r9d                    ; head k: 4k into the maxima and sums
.head:
    vmovss  xmm6, [r15 + 1024 + r9]     ; m = the largest m_s
    mov     ecx, 1
    lea     rdx, [r15 + ATTP_SLOT]
.mx:
    cmp     rcx, r14
    jae     .mx_done
    vmaxss  xmm6, xmm6, [rdx + 1024 + r9]
    add     rdx, ATTP_SLOT
    inc     rcx
    jmp     .mx
.mx_done:
    vxorps  xmm7, xmm7, xmm7            ; l = sum of l_s * f_s, s in order
    xor     ecx, ecx
    mov     rdx, r15
.fs:
    vmovss  xmm0, [rdx + 1024 + r9]
    vsubss  xmm0, xmm0, xmm6
    push    rcx
    push    rdx
    call    fast_expf_scalar            ; f_s; clobbers ymm0-ymm5
    pop     rdx
    pop     rcx
    vmovss  [rsp + MG_F + rcx*4], xmm0
    vmulss  xmm1, xmm0, [rdx + 1032 + r9]
    vaddss  xmm7, xmm7, xmm1
    add     rdx, ATTP_SLOT
    inc     rcx
    cmp     rcx, r14
    jb      .fs
    vmovss  xmm0, [rel t_one]
    vdivss  xmm7, xmm0, xmm7
    vshufps xmm7, xmm7, xmm7, 0
    vinsertf128 ymm7, ymm7, xmm7, 1     ; 1 / l
    mov     r10, r9
    shl     r10, 7                      ; 512k: outputs of head k
    xor     r11d, r11d                  ; block of 32 outputs
.blk:
    lea     rdx, [r15 + r10]
    add     rdx, r11
    vbroadcastss ymm5, [rsp + MG_F]
    vmulps  ymm0, ymm5, [rdx]
    vmulps  ymm1, ymm5, [rdx + 32]
    vmulps  ymm2, ymm5, [rdx + 64]
    vmulps  ymm3, ymm5, [rdx + 96]
    mov     ecx, 1
.os:
    cmp     rcx, r14
    jae     .os_done
    add     rdx, ATTP_SLOT
    vbroadcastss ymm5, [rsp + MG_F + rcx*4]
    vmulps  ymm4, ymm5, [rdx]
    vaddps  ymm0, ymm0, ymm4
    vmulps  ymm4, ymm5, [rdx + 32]
    vaddps  ymm1, ymm1, ymm4
    vmulps  ymm4, ymm5, [rdx + 64]
    vaddps  ymm2, ymm2, ymm4
    vmulps  ymm4, ymm5, [rdx + 96]
    vaddps  ymm3, ymm3, ymm4
    inc     rcx
    jmp     .os
.os_done:
    lea     rdx, [rbp + r10]
    add     rdx, r11
    vmulps  ymm0, ymm0, ymm7
    vmulps  ymm1, ymm1, ymm7
    vmulps  ymm2, ymm2, ymm7
    vmulps  ymm3, ymm3, ymm7
    vmovups [rdx], ymm0
    vmovups [rdx + 32], ymm1
    vmovups [rdx + 64], ymm2
    vmovups [rdx + 96], ymm3
    add     r11, 128
    cmp     r11, 512
    jb      .blk
    add     r9, 4
    cmp     r9, 8
    jb      .head
    cmp     qword [rel ab_quant], 0
    je      .ret
    mov     rdi, rbp                    ; heads h, h + 1 into the q8b slot of
    mov     esi, 256                    ; token b at element h * 128
    mov     rdx, r12
    mov     rcx, r13
    shl     rcx, 8
    lea     r8, [rel q8b_x]
    call    quantize_x_slot
.ret:
    vzeroupper
    add     rsp, MG_FRAME
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void attn_tri_item(uint64 item)
; attn_pair_item for LFM2: query heads h = 3g .. 3g + 2 of kv head g (three
; query heads per kv head, head_dim 64), item = g * ab_ngrp + rank, the same
; groups of tokens, chunks of positions and buffers. Scores: one K load
; serves the three heads, 4 accumulators each as in dot_f32_avx2. Values: the
; two blocks of 32 outputs of the three heads in turn, the weights loaded
; with each 8 values. With ab_quant the 192 outputs of a token are quantized
; into its slot at element 64h.
; ----------------------------------------------------------------------------
; score chunk c (8 floats at byte 32c) into accumulator a of each head
%macro AT_SC 2
%assign %%b %2 + 4
%assign %%c %2 + 8
    vmovups ymm12, [rax + 32*%1]
    vmulps  ymm13, ymm12, [r13 + 32*%1]
    vmulps  ymm14, ymm12, [r13 + 256 + 32*%1]
    vmulps  ymm15, ymm12, [r13 + 512 + 32*%1]
    vaddps  ymm%2, ymm%2, ymm13
    vaddps  ymm%[%%b], ymm%[%%b], ymm14
    vaddps  ymm%[%%c], ymm%[%%c], ymm15
%endmacro

; value chunk j (8 floats at byte 32j of the block) times the three weights
%macro AT_VC 1
%assign %%b %1 + 4
%assign %%c %1 + 8
    vmovups ymm12, [rax + 32*%1]
    vbroadcastss ymm13, [r14 + r11*4]
    vbroadcastss ymm14, [r10 + r11*4]
    vbroadcastss ymm15, [r15 + r11*4]
    vmulps  ymm13, ymm13, ymm12
    vmulps  ymm14, ymm14, ymm12
    vmulps  ymm15, ymm15, ymm12
    vaddps  ymm%1, ymm%1, ymm13
    vaddps  ymm%[%%b], ymm%[%%b], ymm14
    vaddps  ymm%[%%c], ymm%[%%c], ymm15
%endmacro

; the two blocks rax of the three heads over position r11, then the next
; position (flags of r11 against r12)
%macro AT_VROW 0
    AT_VC   0
    AT_VC   1
    AT_VC   2
    AT_VC   3
    add     rax, 256
    inc     r11
    cmp     r11, r12
%endmacro

; f16 rows (VCVTPH2PS, exact): a score chunk, a value chunk, a value row
%macro AT_SC16 2
%assign %%b %2 + 4
%assign %%c %2 + 8
    vcvtph2ps ymm12, [rax + 16*%1]
    vmulps  ymm13, ymm12, [r13 + 32*%1]
    vmulps  ymm14, ymm12, [r13 + 256 + 32*%1]
    vmulps  ymm15, ymm12, [r13 + 512 + 32*%1]
    vaddps  ymm%2, ymm%2, ymm13
    vaddps  ymm%[%%b], ymm%[%%b], ymm14
    vaddps  ymm%[%%c], ymm%[%%c], ymm15
%endmacro
%macro AT_VC16 1
%assign %%b %1 + 4
%assign %%c %1 + 8
    vcvtph2ps ymm12, [rax + 16*%1]
    vbroadcastss ymm13, [r14 + r11*4]
    vbroadcastss ymm14, [r10 + r11*4]
    vbroadcastss ymm15, [r15 + r11*4]
    vmulps  ymm13, ymm13, ymm12
    vmulps  ymm14, ymm14, ymm12
    vmulps  ymm15, ymm15, ymm12
    vaddps  ymm%1, ymm%1, ymm13
    vaddps  ymm%[%%b], ymm%[%%b], ymm14
    vaddps  ymm%[%%c], ymm%[%%c], ymm15
%endmacro
%macro AT_VROW16 0
    AT_VC16 0
    AT_VC16 1
    AT_VC16 2
    AT_VC16 3
    add     rax, 128
    inc     r11
    cmp     r11, r12
%endmacro

; ymm0-ymm11 = 0
%macro AT_ZERO12 0
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    vxorps  ymm8, ymm8, ymm8
    vxorps  ymm9, ymm9, ymm9
    vxorps  ymm10, ymm10, ymm10
    vxorps  ymm11, ymm11, ymm11
%endmacro

; the sums of ymm0-ymm3, ymm4-ymm7, ymm8-ymm11 (heads h .. h + 2) as
; dot_f32_avx2 adds them, times att_scale, into the score rows r14, r10, r15
%macro AT_SCRED 0
    vaddps  ymm0, ymm0, ymm1            ; reduction order of dot_f32_avx2
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vaddps  ymm4, ymm4, ymm5
    vaddps  ymm6, ymm6, ymm7
    vaddps  ymm4, ymm4, ymm6
    vaddps  ymm8, ymm8, ymm9
    vaddps  ymm10, ymm10, ymm11
    vaddps  ymm8, ymm8, ymm10
    vperm2f128 ymm1, ymm0, ymm4, 0x20   ; [low half h | low half h + 1]
    vperm2f128 ymm2, ymm0, ymm4, 0x31   ; [high half h | high half h + 1]
    vaddps  ymm1, ymm1, ymm2
    vextractf128 xmm3, ymm8, 1
    vaddps  xmm3, xmm8, xmm3            ; head h + 2
    vhaddps ymm1, ymm1, ymm1
    vhaddps ymm1, ymm1, ymm1
    vhaddps xmm3, xmm3, xmm3
    vhaddps xmm3, xmm3, xmm3
    vbroadcastss ymm5, [rel ab_scale]
    vmulps  ymm1, ymm1, ymm5            ; * att_scale
    vmulss  xmm3, xmm3, xmm5
    vmovss  [r14 + rcx*4], xmm1
    vextractf128 xmm2, ymm1, 1
    vmovss  [r10 + rcx*4], xmm2
    vmovss  [r15 + rcx*4], xmm3
%endmacro

attn_tri_item:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, AP_FRAME
    lea     rbx, [rel g_ctx]
    mov     rax, rdi
    xor     edx, edx
    div     qword [rel ab_ngrp]         ; rax = kv head g, rdx = rank of the group
    mov     r8, [rel ab_ngrp]
    dec     r8
    sub     r8, rdx
    imul    r8, [rel ab_grp]            ; r8 = b0
    mov     [rsp + AP_B0], r8
    add     r8, [rel ab_grp]
    cmp     r8, [rel ab_b]
    cmova   r8, [rel ab_b]              ; r8 = b1
    mov     [rsp + AP_B1], r8
    add     r8, [rel ab_pos0]
    mov     [rsp + AP_NL], r8
    lea     rcx, [rax + rax*2]
    mov     [rsp + AP_H], rcx           ; h = 3g
    mov     rbp, [rbx + CTX_MAX_SEQ]
    shl     rbp, 2                      ; rbp = score row bytes
    imul    rax, rbp
    mov     ecx, 6
    sub     rcx, [rel g_kv16]
    shl     rax, cl                     ; g * max_seq * 256 (f16: 128)
    mov     qword [rsp + AP_RB], 128
    call    ap_kv_setup

    ; Scores of the three heads, one position at a time
    xor     ecx, ecx
.sc_chunk:
    AP_CHUNK
    mov     rsi, [rsp + AP_KBASE]
    call    ap_cvt16
    mov     [rsp + AP_KCUR], rax
    mov     r8, [rsp + AP_B0]
.sc_tok:
    mov     [rsp + AP_B], r8
    AP_TOKEN
    lea     r15, [r10 + rbp]            ; scores of head h + 2
    mov     rcx, [rsp + AP_T0]
    cmp     rcx, r12
    jae     .sc_next
    mov     r13, [rel ab_qstride]
    imul    r13, r8
    add     r13, [rel ab_qbase]
    mov     rax, [rsp + AP_H]
    shl     rax, 8
    add     r13, rax                    ; r13 = q of head h (h + 1 at +256, h + 2 at +512)
    mov     r9, [rsp + AP_KCUR]
%ifndef BARE_METAL
    cmp     qword [rsp + AP_KH], 0
    jne     .sc_lp16
%endif
.sc_lp:
    mov     rax, rcx
    shl     rax, 8
    add     rax, r9                     ; K row of position t
    AT_ZERO12
    AT_SC   0, 0
    AT_SC   1, 1
    AT_SC   2, 2
    AT_SC   3, 3
    AT_SC   4, 0
    AT_SC   5, 1
    AT_SC   6, 2
    AT_SC   7, 3
    AT_SCRED
    inc     rcx
    cmp     rcx, r12
    jb      .sc_lp
%ifndef BARE_METAL
    jmp     .sc_next
.sc_lp16:                               ; f16 K rows, widened as loaded
    mov     rax, rcx
    shl     rax, 7
    add     rax, r9
    AT_ZERO12
    AT_SC16 0, 0
    AT_SC16 1, 1
    AT_SC16 2, 2
    AT_SC16 3, 3
    AT_SC16 4, 0
    AT_SC16 5, 1
    AT_SC16 6, 2
    AT_SC16 7, 3
    AT_SCRED
    inc     rcx
    cmp     rcx, r12
    jb      .sc_lp16
%endif
.sc_next:
    mov     r8, [rsp + AP_B]
    inc     r8
    cmp     r8, [rsp + AP_B1]
    jb      .sc_tok
    mov     rcx, [rsp + AP_T1]
    cmp     rcx, [rsp + AP_NL]
    jb      .sc_chunk

    ; Softmax of the three heads of every token
    mov     r8, [rsp + AP_B0]
.sm_tok:
    mov     [rsp + AP_B], r8
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, r8
    add     rax, [rsp + AP_H]
    imul    rax, rbp
    add     rax, [rel ab_sbase]
    mov     r14, rax
    mov     r12, [rel ab_pos0]
    lea     r12, [r12 + r8 + 1]         ; positions of token b
    mov     rdi, r14
    mov     rsi, r12
    call    softmax_avx2
    lea     rdi, [r14 + rbp]
    mov     rsi, r12
    call    softmax_avx2
    lea     rdi, [r14 + rbp*2]
    mov     rsi, r12
    call    softmax_avx2
    mov     r8, [rsp + AP_B]
    inc     r8
    cmp     r8, [rsp + AP_B1]
    jb      .sm_tok

    ; Outputs: per chunk and token, 2 blocks of 32 floats per head, from zero
    ; in the first chunk
    xor     ecx, ecx
.v_chunk:
    AP_CHUNK
    mov     rsi, [rsp + AP_VBASE]
    call    ap_cvt16
    mov     [rsp + AP_VCUR], rax
    mov     r8, [rsp + AP_B0]
.v_tok:
    mov     [rsp + AP_B], r8
    AP_TOKEN
    lea     r15, [r10 + rbp]            ; weights of head h + 2
    mov     rcx, [rsp + AP_T0]
    cmp     rcx, r12
    jae     .v_next
    mov     rax, [rbx + CTX_Q_DIM]
    imul    rax, r8
    shl     rax, 2
    mov     rdx, [rsp + AP_H]
    shl     rdx, 8
    add     rax, rdx
    add     rax, [rel ab_obase]
    mov     [rsp + AP_OUT], rax         ; outputs of head h (h + 1 at +256, h + 2 at +512)
    xor     r9d, r9d                    ; block byte offset
.v_blk:
    mov     rdx, [rsp + AP_OUT]
    add     rdx, r9
    test    rcx, rcx
    jnz     .v_load
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    vxorps  ymm8, ymm8, ymm8
    vxorps  ymm9, ymm9, ymm9
    vxorps  ymm10, ymm10, ymm10
    vxorps  ymm11, ymm11, ymm11
    jmp     .v_go
.v_load:
    vmovups ymm0, [rdx]
    vmovups ymm1, [rdx + 32]
    vmovups ymm2, [rdx + 64]
    vmovups ymm3, [rdx + 96]
    vmovups ymm4, [rdx + 256]
    vmovups ymm5, [rdx + 288]
    vmovups ymm6, [rdx + 320]
    vmovups ymm7, [rdx + 352]
    vmovups ymm8, [rdx + 512]
    vmovups ymm9, [rdx + 544]
    vmovups ymm10, [rdx + 576]
    vmovups ymm11, [rdx + 608]
.v_go:
%ifndef BARE_METAL
    cmp     qword [rsp + AP_KH], 0
    jne     .v_go16
%endif
    mov     rax, rcx
    shl     rax, 8
    add     rax, [rsp + AP_VCUR]
    add     rax, r9                     ; block of the V row of position T0
    mov     r11, rcx
    cmp     r8, [rsp + AP_PFB]          ; the first token of the group also
    jne     .v_lp                       ; asks for the same lines of the row
.v_pf:                                  ; ATT_VPF positions ahead
    prefetcht0 [rax + ATT_VPF*256]
    prefetcht0 [rax + ATT_VPF*256 + 64]
    AT_VROW
    jb      .v_pf
    jmp     .v_st
.v_lp:
    AT_VROW
    jb      .v_lp
%ifndef BARE_METAL
    jmp     .v_st
.v_go16:                                ; f16 V rows, widened as loaded
    mov     rax, rcx
    shl     rax, 7
    add     rax, [rsp + AP_VCUR]
    mov     r11, r9
    shr     r11, 1
    add     rax, r11                    ; f16 block of the V row of position T0
    mov     r11, rcx
    cmp     r8, [rsp + AP_PFB]
    jne     .v_lp16
.v_pf16:
    prefetcht0 [rax + ATT_VPF*128]
    AT_VROW16
    jb      .v_pf16
    jmp     .v_st
.v_lp16:
    AT_VROW16
    jb      .v_lp16
%endif
.v_st:
    vmovups [rdx], ymm0
    vmovups [rdx + 32], ymm1
    vmovups [rdx + 64], ymm2
    vmovups [rdx + 96], ymm3
    vmovups [rdx + 256], ymm4
    vmovups [rdx + 288], ymm5
    vmovups [rdx + 320], ymm6
    vmovups [rdx + 352], ymm7
    vmovups [rdx + 512], ymm8
    vmovups [rdx + 544], ymm9
    vmovups [rdx + 576], ymm10
    vmovups [rdx + 608], ymm11
    add     r9, 128
    cmp     r9, 256
    jb      .v_blk
.v_next:
    mov     r8, [rsp + AP_B]
    inc     r8
    cmp     r8, [rsp + AP_B1]
    jb      .v_tok
    mov     rcx, [rsp + AP_T1]
    cmp     rcx, [rsp + AP_NL]
    jb      .v_chunk

    cmp     qword [rel ab_quant], 0
    je      .ret
    mov     r8, [rsp + AP_B0]
.q_tok:
    mov     [rsp + AP_B], r8
    mov     rax, [rbx + CTX_Q_DIM]
    imul    rax, r8
    shl     rax, 2
    mov     rcx, [rsp + AP_H]
    shl     rcx, 8
    add     rax, rcx
    add     rax, [rel ab_obase]
    mov     rdi, rax                    ; heads h .. h + 2 into the q8b slot of
    mov     esi, 192                    ; token b at element h * 64
    mov     rdx, r8
    mov     rcx, [rsp + AP_H]
    shl     rcx, 6
    lea     r8, [rel q8b_x]
    call    quantize_x_slot
    mov     r8, [rsp + AP_B]
    inc     r8
    cmp     r8, [rsp + AP_B1]
    jb      .q_tok
.ret:
    vzeroupper
    add     rsp, AP_FRAME
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Pool items of the batched prefill (tp_for). qkv_item and gu_item run the
; batch kernel on their own rows for all tokens and then the steps that need
; only those rows, while the outputs are still in the core's cache: QK-norm,
; RoPE and the KV cache copy of one head; SwiGLU and quantization of 32 gate
; values. mm_item is a plain chunk of rows; norm_item works on whole tokens.
; Every item makes the same calls on the same data as the single-thread code,
; so the results do not depend on the thread that takes it. Parameters: ab_*,
; and g_mm_b / g_mm_m4 (tokens, output token stride) for the kernel.
; Quantized activations go to slot set q8b_x, except the SwiGLU output
; (q8b_x2), which gu_item writes while other gu_items still read their input
; from q8b_x. Adding the residual inside the projection items measured slower
; than in norm_item (results/prefill-fused.txt).
; ----------------------------------------------------------------------------
%define MM_SHIFT 4                      ; rows of an mm_item; the projections
%define MM_ROWS  (1 << MM_SHIFT)        ; have dim rows, a multiple of it
%define GU_SHIFT 5                      ; gate rows (and as many up rows) of a
%define GU_ROWS  (1 << GU_SHIFT)        ; gu_item: one whole Q8_0 block

; void norm_item(uint64 t)
; If ab_res: BX[t] += BXB[t] (residual of the projection that wrote BXB).
; Then BXB[t] = RMSNorm(BX[t]) * ab_norm, quantized into slot t of set q8b_x.
norm_item:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel g_ctx]
    mov     r12, rdi                    ; t
    mov     r13, [rbx + CTX_DIM]
    shl     r13, 2
    imul    r13, r12                    ; byte offset of token t
    cmp     qword [rel ab_res], 0
    je      .norm
    mov     rdi, [rbx + CTX_BUF_BX]
    add     rdi, r13
    mov     rsi, [rbx + CTX_BUF_BXB]
    add     rsi, r13
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
.norm:
    mov     rdi, [rbx + CTX_BUF_BXB]
    add     rdi, r13
    mov     rsi, [rbx + CTX_BUF_BX]
    add     rsi, r13
    mov     rdx, [rel ab_norm]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, [rbx + CTX_BUF_BXB]
    add     rdi, r13
    mov     rsi, [rbx + CTX_DIM]
    mov     rdx, r12
    xor     ecx, ecx
    lea     r8, [rel q8b_x]
    call    quantize_x_slot
    pop     r13
    pop     r12
    pop     rbx
    ret

; void qkv_item(uint64 i)
; Rows of half i % 2 of head i / 2 of the fused Q/K/V matrix (q heads, then k,
; then v) for all tokens. The item that completes the second half of a head
; (qkv_done counter, lock xadd orders the other half's rows before it) runs
; the steps of the whole head per token t: q heads get QK-norm and RoPE; k
; heads QK-norm, RoPE and the copy into the K cache at pos0 + t; v heads the
; copy into the V cache.
qkv_item:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     r13, rdi
    shr     r13, 1                      ; head
    mov     r8, r13
    imul    r8, [rbx + CTX_HEAD_DIM]    ; first row of the head
    lea     r14, [r8 * 4]
    add     r14, [rbx + CTX_BUF_BQKV]   ; r14 = its output for token 0
    mov     rax, [rbx + CTX_HEAD_DIM]
    shr     rax, 1                      ; rows of a half
    test    edi, 1
    jz      .first_half
    add     r8, rax
.first_half:
    lea     r9, [r8 + rax]
    mov     rdi, [rel ab_w]
    mov     rsi, [rel ab_x]
    mov     rdx, [rbx + CTX_BUF_BQKV]
    mov     rcx, [rbx + CTX_DIM]
    call    matmul_q8_0_batch_range
    mov     eax, 1
    lea     rcx, [rel qkv_done]
    lock xadd dword [rcx + r13 * 4], eax
    test    eax, eax
    jz      .done                       ; the other half runs the steps
    mov     rbp, [rel ab_qnorm]         ; rbp = QK-norm weights, 0 for v heads
    xor     r12d, r12d                  ; r12 = cache row of token 0, 0 for q heads
    sub     r13, [rbx + CTX_N_HEADS]
    jb      .tokens
    mov     rbp, [rel ab_knorm]
    mov     rax, [rbx + CTX_BUF_K_CACHE]
    sub     r13, [rbx + CTX_N_KV_HEADS]
    jb      .k_head
    xor     ebp, ebp
    mov     rax, [rbx + CTX_BUF_V_CACHE]
    jmp     .cache_row
.k_head:
    add     r13, [rbx + CTX_N_KV_HEADS]
.cache_row:
    imul    r13, [rbx + CTX_MAX_SEQ]    ; (kv head * max_seq + pos0) * row bytes
    add     r13, [rel ab_pos0]
    imul    r13, [rbx + CTX_HEAD_DIM]
    mov     ecx, 2
    sub     rcx, [rel g_kv16]
    shl     r13, cl                     ; f32 or f16 elements
    add     r13, [rel ab_kvbase]
    lea     r12, [rax + r13]
.tokens:
    xor     r13d, r13d                  ; t
    xor     r15d, r15d                  ; RoPE table offset of token t
.tok:
    cmp     r13, [rel ab_b]
    jae     .done
    test    rbp, rbp
    jz      .copy
    mov     rdi, r14
    mov     rsi, r14
    mov     rdx, rbp
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, r14
    mov     rsi, [rbx + CTX_BUF_BCOS]
    add     rsi, r15
    mov     rdx, [rbx + CTX_BUF_BSIN]
    add     rdx, r15
    mov     ecx, 1
    mov     r8, [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2
.copy:
    test    r12, r12
    jz      .next
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    xor     eax, eax
    cmp     qword [rel g_kv16], 0
    jne     .cp16
.cp:
    vmovups ymm0, [r14 + rax]
    vmovups [r12 + rax], ymm0
    add     rax, 32
    cmp     rax, rcx
    jb      .cp
    add     r12, rcx
    jmp     .next
.cp16:                                  ; f16 cache (VCVTPS2PH, round to nearest even)
    vmovups ymm0, [r14 + rax]
    mov     rdx, rax
    shr     rdx, 1
    vcvtps2ph [r12 + rdx], ymm0, 0
    add     rax, 32
    cmp     rax, rcx
    jb      .cp16
    shr     rcx, 1
    add     r12, rcx
.next:
    add     r14, [rel g_mm_m4]
    mov     rax, [rbx + CTX_HEAD_DIM]
    lea     r15, [r15 + rax * 2]
    inc     r13
    jmp     .tok
.done:
    vzeroupper
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; void gu_item(uint64 i)
; Gate rows 32i .. 32i + 31 and the same up rows for all tokens, then per
; token SwiGLU of these 32 values (gate = silu(gate) * up) and their Q8_0
; block in the slot of the token in set q8b_x2.
gu_item:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
    shl     r12, GU_SHIFT               ; k0 = first gate row
    mov     rdi, [rel ab_w]
    mov     rsi, [rel ab_x]
    mov     rdx, [rbx + CTX_BUF_BGU]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, r12
    lea     r9, [r12 + GU_ROWS]
    call    matmul_q8_0_batch_range
    mov     rdi, [rel ab_w]
    mov     rsi, [rel ab_x]
    mov     rdx, [rbx + CTX_BUF_BGU]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rbx + CTX_HIDDEN_DIM]
    add     r8, r12                     ; the same up rows
    lea     r9, [r8 + GU_ROWS]
    call    matmul_q8_0_batch_range
    lea     r14, [r12 * 4]
    add     r14, [rbx + CTX_BUF_BGU]    ; r14 = gate value k0 of token 0
    xor     r13d, r13d                  ; t
.tok:
    cmp     r13, [rel ab_b]
    jae     .done
    mov     rdi, r14
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    lea     rsi, [r14 + rsi * 4]        ; up value k0
    mov     edx, GU_ROWS
    call    silu_mul_avx2
    mov     rdi, r14
    mov     esi, GU_ROWS
    mov     rdx, r13
    mov     rcx, r12
    lea     r8, [rel q8b_x2]
    call    quantize_x_slot
    add     r14, [rel g_mm_m4]
    inc     r13
    jmp     .tok
.done:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; void mm_item(uint64 i)
; Rows 16i .. 16i + 15 of the matrix ab_w (K = ab_k, input slot set ab_x) for
; all tokens into ab_o.
mm_item:
    push    rbx
    mov     r8, rdi
    shl     r8, MM_SHIFT                ; first row
    lea     r9, [r8 + MM_ROWS]
    mov     rdi, [rel ab_w]
    mov     rsi, [rel ab_x]
    mov     rdx, [rel ab_o]
    mov     rcx, [rel ab_k]
    call    matmul_q8_0_batch_range
    pop     rbx
    ret

; void conv_item(uint64 i)
; LFM2 short convolution layer, channels c0 = 32i .. c0 + 31: their rows of
; the B, C and x planes of in_proj (rows c0, dim + c0, 2 dim + c0) for all
; tokens, then per token t the convolution step of these channels with the
; single-token code (lfm2_shortconv_strided, which also moves their history
; on by one token) and the Q8_0 block of its 32 outputs in the slot of token
; t in set q8b_x2. ab_taps: kernel, ab_hist: history of the layer.
conv_item:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
    shl     r12, 5                      ; c0
    xor     r13d, r13d                  ; plane
.rows:
    mov     r8, [rbx + CTX_DIM]
    imul    r8, r13
    add     r8, r12
    lea     r9, [r8 + 32]
    mov     rdi, [rel ab_w]
    mov     rsi, [rel ab_x]
    mov     rdx, [rbx + CTX_BUF_BGU]
    mov     rcx, [rbx + CTX_DIM]
    call    matmul_q8_0_batch_range
    inc     r13
    cmp     r13, 3
    jb      .rows
    lea     r14, [r12 * 4]              ; byte offset of channel c0
    xor     r13d, r13d                  ; t
.tok:
    cmp     r13, [rel ab_b]
    jae     .done
    mov     r15, [rbx + CTX_DIM]        ; outputs of token t: BATT[t][c0..]
    imul    r15, r13
    shl     r15, 2
    add     r15, [rbx + CTX_BUF_BATT]
    add     r15, r14
    mov     rdi, r15
    mov     rsi, [rel g_mm_m4]          ; B, C, x of token t at channel c0
    imul    rsi, r13
    add     rsi, [rbx + CTX_BUF_BGU]
    add     rsi, r14
    mov     rdx, [rel ab_taps]
    add     rdx, r14
    mov     rcx, [rel ab_hist]
    add     rcx, r14
    mov     r8d, 32
    mov     r9, [rbx + CTX_DIM]
    shl     r9, 2                       ; plane stride
    call    lfm2_shortconv_strided
    mov     rdi, r15
    mov     esi, 32
    mov     rdx, r13
    mov     rcx, r12
    lea     r8, [rel q8b_x2]
    call    quantize_x_slot
    inc     r13
    jmp     .tok
.done:
    vzeroupper
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void transformer_forward_batch(const uint32 *toks, uint64 B, uint64 pos0,
;                                int compute_logits)
; Prompt prefill of B <= MAX_BATCH tokens at positions pos0 .. pos0 + B - 1.
; Each layer streams its weights once for the whole batch in pool jobs (Q/K/V
; and gate/up items also run the steps of their rows: qkv_item, gu_item),
; with residual adds, RMSNorm and quantization of whole tokens in between
; (norm_item) and the attention of all tokens as one job (attn_pair_item,
; attn_tri_item; other head shapes token by token);
; token t attends to positions 0 .. pos0 + t after all K/V of the batch are in
; the cache. The KV cache and the final logits are bit-identical to B calls of
; transformer_forward.
; ----------------------------------------------------------------------------
%define FB_TOKS      0
%define FB_POS0      8
%define FB_LOGITS    16
%define FB_LAYER     24
%define FB_IN_NORM   32
%define FB_Q_NORM    40
%define FB_K_NORM    48
%define FB_POST_NORM 56
%define FB_QKV       64
%define FB_O         72
%define FB_GU        80
%define FB_DOWN      88
%define FB_SCALE     96                  ; f32 att_scale, gqa ratio at +4
%define FB_KVBASE    104
%define FB_QKVM      112                 ; q_dim + 2 * kv_dim
%define FB_SAVE_Q    120
%define FB_SAVE_ATT  128
%define FB_PAIR      136                 ; batched attention: 1 attn_pair_item,
                                         ; 2 attn_tri_item, 0 per token
%define FB_TAPS      144                 ; LFM2 convolution kernel, 0 = attention

transformer_forward_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 168
    mov     [rsp + FB_TOKS], rdi
    mov     r12, rsi                    ; B
    mov     [rsp + FB_POS0], rdx
    mov     [rsp + FB_LOGITS], rcx
    lea     rbx, [rel g_ctx]

    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp + FB_SCALE], xmm1
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rsp + FB_SCALE + 4], eax
    xor     ecx, ecx                    ; attn_pair_item needs head_dim 128 and
    test    eax, 1                      ; pairs of query heads per kv head,
    jnz     .fb_tri                     ; attn_tri_item head_dim 64 and three
    cmp     qword [rbx + CTX_HEAD_DIM], 128
    jne     .fb_pair_set
    mov     ecx, 1
    jmp     .fb_pair_set
.fb_tri:
    cmp     eax, 3
    jne     .fb_pair_set
    cmp     qword [rbx + CTX_HEAD_DIM], 64
    jne     .fb_pair_set
    mov     ecx, 2
.fb_pair_set:
    mov     [rsp + FB_PAIR], rcx
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    mov     [rsp + FB_QKVM], rax

    ; 1. Embeddings and RoPE tables of every token
    xor     r13d, r13d
.fb_emb:
    cmp     r13, r12
    jae     .fb_emb_done
    mov     rax, [rsp + FB_TOKS]
    mov     edi, [rax + r13*4]
    mov     rax, [rbx + CTX_DIM]
    imul    rdi, [rel g_emb_rs]         ; embedding row stride
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, rax
    shl     rsi, 2
    imul    rsi, r13
    add     rsi, [rbx + CTX_BUF_BX]
    mov     rdx, rax
    call    emb_row
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 1                      ; (head_dim / 2) * 4 bytes
    imul    rax, r13
    mov     rdi, [rbx + CTX_BUF_BCOS]
    add     rdi, rax
    mov     rsi, [rbx + CTX_BUF_BSIN]
    add     rsi, rax
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1
    mov     r8, [rsp + FB_POS0]
    add     r8, r13
    call    compute_rope_cs
    inc     r13
    jmp     .fb_emb
.fb_emb_done:

    mov     [rel g_mm_b], r12
    mov     [rel ab_b], r12
    mov     qword [rsp + FB_LAYER], 0
.fb_layer:
    mov     rax, [rsp + FB_LAYER]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .fb_layers_done

    ; Tensor pointers of layer l (same layout as transformer_forward)
    imul    rax, [rbx + CTX_LAYER_STRIDE]
    add     rax, [rbx + CTX_LAYERS_PTR]
    mov     qword [rsp + FB_TAPS], 0
    cmp     dword [rbx + CTX_IS_LFM2], 0
    jne     .fb_desc
    mov     [rsp + FB_IN_NORM], rax
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + FB_Q_NORM], rax
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + FB_K_NORM], rax
    add     rax, rcx
    mov     [rsp + FB_POST_NORM], rax
    mov     rax, [rsp + FB_IN_NORM]     ; projections: offsets from layer_layout
    mov     rcx, [rel g_proj_off]
    add     rcx, rax
    mov     [rsp + FB_QKV], rcx         ; q, k, v rows are contiguous
    mov     rcx, [rel g_proj_off + 3*8]
    add     rcx, rax
    mov     [rsp + FB_O], rcx
    mov     rcx, [rel g_proj_off + 4*8]
    add     rcx, rax
    mov     [rsp + FB_GU], rcx          ; gate, up rows are contiguous
    mov     rcx, [rel g_proj_off + 6*8]
    add     rcx, rax
    mov     [rsp + FB_DOWN], rcx
    jmp     .fb_kvbase
.fb_desc:
    ; LFM2: offsets of the validated ALF2 descriptor, as in transformer_forward
    mov     r10, [rbx + CTX_MMAP_BASE]
    RESOLVE FB_IN_NORM, 1
    RESOLVE FB_POST_NORM, 2
    RESOLVE FB_Q_NORM, 3
    RESOLVE FB_K_NORM, 4
    RESOLVE FB_QKV, 5                   ; Q/K/V or the convolution in_proj
    RESOLVE FB_O, 8                     ; o_proj or out_proj
    RESOLVE FB_GU, 10
    RESOLVE FB_DOWN, 12
    mov     rcx, [rax + 8*9]
    test    rcx, rcx
    jz      .fb_kvbase
    add     rcx, r10
    mov     [rsp + FB_TAPS], rcx
.fb_kvbase:
    mov     rax, [rsp + FB_LAYER]
    lea     rcx, [rel g_kv_off]
    mov     rax, [rcx + rax*8]          ; layer_kv_base
    mov     [rsp + FB_KVBASE], rax

    ; Residual of the previous layer's FFN, input RMSNorm and quantization
    mov     rax, [rsp + FB_IN_NORM]
    mov     [rel ab_norm], rax
    xor     eax, eax
    cmp     qword [rsp + FB_LAYER], 0
    setne   al
    mov     [rel ab_res], rax
    lea     rdi, [rel norm_item]
    mov     rsi, r12
    call    tp_for

    cmp     qword [rsp + FB_TAPS], 0
    je      .fb_attn_layer
    ; LFM2 short convolution: in_proj rows of 32 channels for all tokens with
    ; the convolution steps of those channels; history starts at zero at pos 0
    mov     rax, [rsp + FB_QKV]
    mov     [rel ab_w], rax
    SET_WTYPE 0
    lea     rax, [rel q8b_x]
    mov     [rel ab_x], rax
    mov     rax, [rbx + CTX_DIM]
    imul    rax, rax, 12                ; B, C, x planes per token
    mov     [rel g_mm_m4], rax
    mov     rax, [rsp + FB_TAPS]
    mov     [rel ab_taps], rax
    mov     rdi, [rsp + FB_LAYER]
    imul    rdi, rdi, 2*1536*4
    add     rdi, [rbx + CTX_CONV_CACHE]
    mov     [rel ab_hist], rdi
    cmp     qword [rsp + FB_POS0], 0
    jne     .fb_conv
    xor     eax, eax
    mov     ecx, 2*1536*4/8
    rep stosq
.fb_conv:
    lea     rdi, [rel conv_item]
    mov     rsi, [rbx + CTX_DIM]
    shr     rsi, 5                      ; 32 channels per item
    call    tp_for
    lea     rax, [rel q8b_x2]           ; out_proj reads the convolution outputs
    mov     [rel ab_x], rax
    mov     rax, [rbx + CTX_DIM]
    mov     [rel ab_k], rax
    jmp     .fb_proj

.fb_attn_layer:
    ; Q, K, V by heads with QK-norm, RoPE and the KV cache at pos0 + t
    mov     rax, [rsp + FB_QKV]
    mov     [rel ab_w], rax
    SET_WTYPE 0
    mov     rax, [rsp + FB_QKVM]
    shl     rax, 2
    mov     [rel g_mm_m4], rax
    mov     rax, [rsp + FB_Q_NORM]
    mov     [rel ab_qnorm], rax
    mov     rax, [rsp + FB_K_NORM]
    mov     [rel ab_knorm], rax
    mov     rax, [rsp + FB_POS0]
    mov     [rel ab_pos0], rax
    mov     rax, [rsp + FB_KVBASE]
    mov     [rel ab_kvbase], rax
    lea     rax, [rel q8b_x]
    mov     [rel ab_x], rax
    mov     rsi, [rbx + CTX_N_KV_HEADS]
    add     rsi, rsi
    add     rsi, [rbx + CTX_N_HEADS]    ; heads of the fused matrix
    lea     rcx, [rel qkv_done]
    xor     eax, eax
.fb_qkv_clr:
    mov     dword [rcx + rax * 4], 0
    inc     rax
    cmp     rax, rsi
    jb      .fb_qkv_clr
    lea     rdi, [rel qkv_item]
    add     rsi, rsi                    ; two halves per head
    call    tp_for

    ; Attention of the whole batch in one pool job: a chunk is the query
    ; heads of one kv head (a pair of them for Qwen3, all three for LFM2) for
    ; a group of ATT_GRP tokens; the outputs come back quantized
    cmp     qword [rsp + FB_PAIR], 0
    je      .fb_att_tok
    mov     eax, [rsp + FB_SCALE]
    mov     [rel ab_scale], eax
    mov     eax, [rsp + FB_SCALE + 4]
    mov     [rel ab_gqa], rax
    mov     qword [rel ab_grp], ATT_GRP
    lea     rax, [r12 + ATT_GRP - 1]
    xor     edx, edx
    mov     ecx, ATT_GRP
    div     rcx
    mov     [rel ab_ngrp], rax          ; groups of the pass
    mov     qword [rel ab_nsl], 1       ; items walk every slice of their tokens
    cmp     qword [rsp + FB_PAIR], 1
    jne     .fb_grp_done
    ; Qwen3: when the slices of ATT_SLICE positions alone give two items per
    ; thread, an item is one slice of the whole pass, so each K and V row is
    ; read once per pass, and attn_merge_item merges the slices afterwards
    mov     rax, [rel ab_pos0]
    lea     rax, [rax + r12 - 1]
    shr     rax, ATT_SLICE_SHIFT
    inc     rax                         ; slices of the last token
    mov     rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
    shr     rcx, 1
    imul    rax, rcx                    ; pairs x slices
    mov     rcx, [rel tp_n_threads]
    add     rcx, rcx
    cmp     rax, rcx
    jb      .fb_grp_done
    mov     [rel ab_nsl], rdx
    mov     [rel ab_grp], r12
    mov     qword [rel ab_ngrp], 1
.fb_grp_done:
    mov     qword [rel ab_quant], 1
    mov     rax, [rbx + CTX_BUF_BQKV]
    mov     [rel ab_qbase], rax
    mov     rax, [rsp + FB_QKVM]
    shl     rax, 2
    mov     [rel ab_qstride], rax
    mov     rax, [rbx + CTX_BUF_BSCR]
    mov     [rel ab_sbase], rax
    mov     rax, [rbx + CTX_BUF_BATT]
    mov     [rel ab_obase], rax
    lea     rdi, [rel attn_pair_item]
    mov     rsi, [rbx + CTX_N_HEADS]
    shr     rsi, 1                      ; head pairs
    cmp     qword [rsp + FB_PAIR], 2
    jne     .fb_att_items
    lea     rdi, [rel attn_tri_item]
    mov     rsi, [rbx + CTX_N_KV_HEADS] ; kv heads, three query heads each
.fb_att_items:
    imul    rsi, [rel ab_ngrp]
    imul    rsi, [rel ab_nsl]
    call    tp_for
    cmp     qword [rel ab_nsl], 1
    je      .fb_oproj
    lea     rdi, [rel attn_merge_item]  ; tokens past the first slice
    mov     rsi, [rbx + CTX_N_HEADS]
    shr     rsi, 1
    imul    rsi, r12
    call    tp_for
    jmp     .fb_oproj

    ; Otherwise per token: point buf_q / buf_att_out at token t (no copies)
.fb_att_tok:
    mov     rax, [rbx + CTX_BUF_Q]
    mov     [rsp + FB_SAVE_Q], rax
    mov     rax, [rbx + CTX_BUF_ATT_OUT]
    mov     [rsp + FB_SAVE_ATT], rax
    xor     r13d, r13d
.fb_att:
    cmp     r13, r12
    jae     .fb_att_done
    mov     rax, [rsp + FB_QKVM]
    shl     rax, 2
    imul    rax, r13
    add     rax, [rbx + CTX_BUF_BQKV]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    imul    rax, r13
    add     rax, [rbx + CTX_BUF_BATT]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rdi, [rsp + FB_KVBASE]
    mov     rsi, [rsp + FB_POS0]
    add     rsi, r13
    mov     edx, [rsp + FB_SCALE + 4]
    shl     rdx, 32
    mov     eax, [rsp + FB_SCALE]
    or      rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
    call    tp_gqa_attn
    inc     r13
    jmp     .fb_att
.fb_att_done:
    mov     rax, [rsp + FB_SAVE_Q]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rsp + FB_SAVE_ATT]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rdi, [rbx + CTX_BUF_BATT]   ; outputs into the q8b slots
    mov     rsi, [rbx + CTX_Q_DIM]
    mov     rdx, r12
    lea     rcx, [rsi * 4]
    call    quantize_x_batch

    ; Output projection for the batch
.fb_oproj:
    lea     rax, [rel q8b_x]
    mov     [rel ab_x], rax
    mov     rax, [rbx + CTX_Q_DIM]
    mov     [rel ab_k], rax
.fb_proj:
    mov     rax, [rsp + FB_O]
    mov     [rel ab_w], rax
    SET_WTYPE 3
    mov     rax, [rbx + CTX_BUF_BXB]
    mov     [rel ab_o], rax
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     [rel g_mm_m4], rax
    lea     rdi, [rel mm_item]
    mov     rsi, [rbx + CTX_DIM]
    shr     rsi, MM_SHIFT               ; MM_ROWS rows per item
    call    tp_for

    ; Residual, post-attention RMSNorm and quantization
    mov     rax, [rsp + FB_POST_NORM]
    mov     [rel ab_norm], rax
    mov     qword [rel ab_res], 1
    lea     rdi, [rel norm_item]
    mov     rsi, r12
    call    tp_for

    ; Gate and up by 32 rows with SwiGLU and its quantization
    mov     rax, [rsp + FB_GU]
    mov     [rel ab_w], rax
    SET_WTYPE 4
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3
    mov     [rel g_mm_m4], rax
    lea     rax, [rel q8b_x]
    mov     [rel ab_x], rax
    lea     rdi, [rel gu_item]
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    shr     rsi, GU_SHIFT               ; GU_ROWS gate rows per item
    call    tp_for

    ; Down projection (input: the gate halves); the next layer's norm_item
    ; adds the residual
    mov     rax, [rsp + FB_DOWN]
    mov     [rel ab_w], rax
    SET_WTYPE 6
    lea     rax, [rel q8b_x2]           ; written by gu_item
    mov     [rel ab_x], rax
    mov     rax, [rbx + CTX_BUF_BXB]
    mov     [rel ab_o], rax
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    mov     [rel ab_k], rax
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     [rel g_mm_m4], rax
    lea     rdi, [rel mm_item]
    mov     rsi, [rbx + CTX_DIM]
    shr     rsi, MM_SHIFT
    call    tp_for

    inc     qword [rsp + FB_LAYER]
    jmp     .fb_layer

.fb_layers_done:
    ; Residual of the last FFN
    xor     r13d, r13d
.fb_r2:
    cmp     r13, r12
    jae     .fb_r2_done
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    imul    rax, r13
    mov     rdi, [rbx + CTX_BUF_BX]
    add     rdi, rax
    mov     rsi, [rbx + CTX_BUF_BXB]
    add     rsi, rax
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    inc     r13
    jmp     .fb_r2
.fb_r2_done:
    cmp     qword [rsp + FB_LOGITS], 0
    je      .fb_done
    ; Final RMSNorm of the last token into buf_x + LM head
    lea     rax, [r12 - 1]
    imul    rax, [rbx + CTX_DIM]
    shl     rax, 2
    add     rax, [rbx + CTX_BUF_BX]
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, rax
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, [rel g_lmh_ptr]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8, [rbx + CTX_DIM]
    mov     eax, [rel g_lmh_wt]
    mov     [rel g_wtype], eax
    call    tp_matmul_q8_0
.fb_done:
    add     rsp, 168
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif ; FAST_Q8

section .rodata
proj_dims:                              ; CTX offsets of M and K of q .. down
    db CTX_Q_DIM, CTX_DIM, CTX_KV_DIM, CTX_DIM, CTX_KV_DIM, CTX_DIM
    db CTX_DIM, CTX_Q_DIM, CTX_HIDDEN_DIM, CTX_DIM, CTX_HIDDEN_DIM, CTX_DIM
    db CTX_DIM, CTX_HIDDEN_DIM
align 4
t_one: dd 1.0

section .bss
alignb 64
g_ctx: resb CTX_SIZE
g_use_hugepages: resd 1
alignb 8
g_kv_off: resq MAX_LAYERS               ; KV cache byte offset of each layer
g_proj_off: resq 7                      ; q, k, v, o, gate, up, down: offset in a layer
g_emb_rs: resq 1                        ; row stride of the embedding
g_lmh_off: resq 1                       ; file offset of an untied LM head (0 = tied)
g_lmh_ptr: resq 1                       ; the LM head (the embedding when tied)
g_wt:     resd 7                        ; their weight types (0 Q8_0, 1 Q4_0, 2 Q4_K)
g_emb_wt: resd 1                        ; the embedding's (0 Q8_0, 1 Q4_0)
g_lmh_wt: resd 1                        ; the LM head's
g_kv16:   resq 1                        ; 1: K/V cache in f16 (--kv f16), set before model_init
%if FAST_Q8
alignb 8
ab_b:      resq 1                       ; tokens of the batched prefill pass (1 in decode)
ab_pos0:   resq 1                       ; position of the first token
ab_kvbase: resq 1                       ; KV cache byte offset of the layer
ab_gqa:    resq 1                       ; query heads per kv head
ab_norm:   resq 1                       ; RMSNorm weights of norm_item
ab_qnorm:  resq 1                       ; QK-norm weights of qkv_item
ab_knorm:  resq 1
ab_res:    resq 1                       ; 1 = norm_item adds the residual first
ab_w:      resq 1                       ; weights of the matmul items
ab_x:      resq 1                       ; their input slot set (q8b_x / q8b_x2)
ab_o:      resq 1                       ; output of mm_item
ab_k:      resq 1                       ; K of mm_item
ab_taps:   resq 1                       ; LFM2 convolution kernel of conv_item
ab_hist:   resq 1                       ; and the history of its layer
ab_scale:  resd 1                       ; 1 / sqrt(head_dim)
alignb 8
ab_grp:    resq 1                       ; attn_pair/tri_item: tokens per group,
ab_ngrp:   resq 1                       ; groups,
ab_qbase:  resq 1                       ; q of token 0 and the stride of q,
ab_qstride: resq 1
ab_sbase:  resq 1                       ; scores and outputs of token 0,
ab_obase:  resq 1
ab_quant:  resq 1                       ; 1 = outputs quantized into q8b_x
alignb 64
qkv_done:  resd 128                     ; halves done per head of qkv_item
kv_ready:  resd 128                     ; decode: ab_stamp once a kv head's K/V rows are in
ab_stamp:  resd 1                       ; decode layers run through attn_pair_item so far
alignb 8
ab_prep:   resq 1                       ; 1 = attn_pair_item runs ap_decode_prep first
ab_nsl:    resq 1                       ; slices of ATT_SLICE positions of the attention job
g_attp:    resq 1                       ; partial results: [MAX_BATCH][pairs][g_nsl_max] slots
g_nsl_max: resq 1                       ; slices of max_seq
%endif
