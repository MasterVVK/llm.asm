; ============================================================================
; matmul_q4.inc — Q4_0 and Q4_K weights on AVX + 128-bit integer SIMD
; (included by matmul.asm, FAST_Q8=1)
;
; Row layout (upstream .asmbin v4, see scripts/export_weights.py): K/2 packed
; bytes, then K/16 bytes of scales. Packed group g (32 bytes) holds weights
; 64g .. 64g+63: byte j has weight 64g+j in its low nibble and 64g+32+j in its
; high nibble, so a 16-byte load and one vpand (or vpsrlw + vpand) give the
; codes of 16 consecutive weights of one 32-weight block.
;   Q4_0: fp16 scale d per block, w = (c - 8) * d.
;   Q4_K: per 256 weights a 16-byte header (fp16 d, fp16 dmin, 6-bit sc_j and
;         m_j of the 8 sub-blocks), w = d * sc_j * q - dmin * m_j.
;
; The codes are unsigned, so vpmaddubsw(codes, x) needs no sign trick: per
; 32-weight block the int32 lanes are sum(c * x) over the weights of each
; lane. Q4_0 subtracts 8 * the sums of x over the same weights (q8_xc, from
; quantize_core): the lanes become exactly those of INT8_BLK_AVX1 for int8
; weights c - 8, and the float part below is the same instructions in the same
; order. A Q4_0 row therefore gives the bits of matmul_q8_0_range on its
; Q8_0 copy (int8 c - 8, the same fp16 scales); the batch kernel keeps the
; same property against matmul_q8_0_batch_range (scripts/q4_to_q8.py makes
; that copy). Q4_K subtracts dmin * m_j * scale_x * sum(x) (q8_xf) per
; sub-block in float.
;
; vpmaddubsw of a 4-bit code and an int8 x gives int16 pair sums of at most
; 2 * 15 * 128 = 3840 in magnitude, so the two 16-byte halves of a block are
; added as int16 before a single vpmaddwd: every int32 lane is the same sum as
; with a vpmaddwd per half and a vpaddd, and a block takes one vpmaddwd
; instead of two.
; ============================================================================

; matmul_q8_0_range with g_wtype != 0
matmul_q4_range:
    cmp     dword [rel g_wtype], 1
    je      matmul_q4_0_range
    jmp     matmul_q4k_range

; matmul_q8_0_batch_range with g_wtype != 0
matmul_q4_batch_range:
    cmp     dword [rel g_wtype], 1
    je      matmul_q4_0_batch_range
    jmp     matmul_q4k_batch_range

; ----------------------------------------------------------------------------
; void dequant_row_q4_0(const void *row_ptr, float *out, uint64 K)
; rdi = row, rsi = out, rdx = K (multiple of 64). Embedding lookup of a Q4_0
; embedding; the same products as dequant_row_q8_0 on the row's Q8_0 copy.
; ----------------------------------------------------------------------------
dequant_row_q4_0:
    sub     rsp, 72
    mov     rcx, rdx
    shr     rcx, 1
    lea     r8, [rdi + rcx]             ; fp16 scales
    shr     rcx, 5                      ; 64-weight groups
    vmovdqa xmm14, [rel q4_mask0f]
    vmovdqa xmm13, [rel q4_eights]
.grp:
    test    rcx, rcx
    jz      .done
    vmovdqu xmm0, [rdi]
    vmovdqu xmm1, [rdi + 16]
    vpsrlw  xmm2, xmm0, 4
    vpsrlw  xmm3, xmm1, 4
    vpand   xmm0, xmm0, xmm14
    vpand   xmm1, xmm1, xmm14
    vpand   xmm2, xmm2, xmm14
    vpand   xmm3, xmm3, xmm14
    vpsubb  xmm0, xmm0, xmm13           ; int8 c - 8, block of the low nibbles
    vpsubb  xmm1, xmm1, xmm13
    vpsubb  xmm2, xmm2, xmm13           ; block of the high nibbles
    vpsubb  xmm3, xmm3, xmm13
    vmovdqu [rsp], xmm0
    vmovdqu [rsp + 16], xmm1
    vmovdqu [rsp + 32], xmm2
    vmovdqu [rsp + 48], xmm3
    xor     eax, eax                    ; block of the group
.blk:
    movzx   r9d, word [r8 + rax*2]
    vmovd   xmm4, r9d
    vcvtph2ps xmm4, xmm4
    vshufps xmm4, xmm4, xmm4, 0
    vinsertf128 ymm4, ymm4, xmm4, 1
    mov     r9, rax
    shl     r9, 5                       ; int8 offset in the stack copy
%assign i 0
%rep 4
    vpmovsxbd xmm0, dword [rsp + r9 + 8*i]
    vpmovsxbd xmm5, dword [rsp + r9 + 8*i + 4]
    vinsertf128 ymm0, ymm0, xmm5, 1
    vcvtdq2ps ymm0, ymm0
    vmulps  ymm0, ymm0, ymm4
    vmovups [rsi + 32*i], ymm0
%assign i i+1
%endrep
    add     rsi, 128
    inc     eax
    cmp     eax, 2
    jb      .blk
    add     rdi, 32
    add     r8, 4
    dec     rcx
    jmp     .grp
.done:
    vzeroupper
    add     rsp, 72
    ret

; ----------------------------------------------------------------------------
; Q4_0 GEMV: one 64-weight group (32 packed bytes at [rax + rbx + %1]) = two
; blocks. %2/%3: accumulator and scale lane (vpermilps immediate) of the
; low-nibble block, %4/%5 of the high-nibble block.
;   rbx = packed offset h in the row (x at 2h, x sums at h), r11 = q8_xq,
;   r10 = q8_xc, xmm12 = 4 combined scales, xmm14 = 0x0F bytes,
;   xmm15 = int16 ones; xmm4..7 temporaries.
; ----------------------------------------------------------------------------
%macro Q4_GROUP 5
    vmovdqu    xmm6, [rax + rbx + %1]
    vmovdqu    xmm7, [rax + rbx + %1 + 16]
    vpand      xmm4, xmm6, xmm14
    vpand      xmm5, xmm7, xmm14
    vpsrlw     xmm6, xmm6, 4
    vpsrlw     xmm7, xmm7, 4
    vpand      xmm6, xmm6, xmm14
    vpand      xmm7, xmm7, xmm14
    vpmaddubsw xmm4, xmm4, [r11 + rbx*2 + 2*%1]
    vpmaddubsw xmm5, xmm5, [r11 + rbx*2 + 2*%1 + 16]
    vpaddw     xmm4, xmm4, xmm5         ; int16 sum of both halves (see top)
    vpmaddwd   xmm4, xmm4, xmm15
    vpsubd     xmm4, xmm4, [r10 + rbx + %1]
    vcvtdq2ps  xmm4, xmm4
    vpermilps  xmm5, xmm12, %3
    vmulps     xmm4, xmm4, xmm5
    vaddps     %2, %2, xmm4
    vpmaddubsw xmm6, xmm6, [r11 + rbx*2 + 2*%1 + 32]
    vpmaddubsw xmm7, xmm7, [r11 + rbx*2 + 2*%1 + 48]
    vpaddw     xmm6, xmm6, xmm7         ; int16 sum of both halves (see top)
    vpmaddwd   xmm6, xmm6, xmm15
    vpsubd     xmm6, xmm6, [r10 + rbx + %1 + 16]
    vcvtdq2ps  xmm6, xmm6
    vpermilps  xmm7, xmm12, %5
    vmulps     xmm6, xmm6, xmm7
    vaddps     %4, %4, xmm6
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q4_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; Activations from quantize_x_q8_0 (q8_xq, q8_xs, q8_xc). 128 weights per
; step: blocks 0..3 go to xmm0..3 as in matmul_q8_0_range; a last 64-weight
; group puts both its blocks into xmm0, as that kernel's tail does.
; ----------------------------------------------------------------------------
matmul_q4_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rsi, r9
    sub     rsi, r8                     ; rows
    jle     .exit
    lea     rdx, [rdx + r8 * 4]         ; out + r0
    vmovdqa xmm15, [rel q8_one16x8]
    vmovdqa xmm14, [rel q4_mask0f]
    lea     r11, [rel q8_xq]
    lea     r10, [rel q8_xc]
    lea     rbp, [rel q8_xs]
    mov     r15, rcx
    shr     r15, 1                      ; K/2 packed bytes
    mov     r13, r15
    and     r13, -64                    ; packed bytes of the whole 128-weight steps
    mov     r14, rcx
    shr     r14, 4
    add     r14, r15                    ; row stride K/2 + K/16
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; row r0
    GEMV_PF_SETUP
align 16
.row:
    lea     r12, [rax + r14]            ; next row
    GEMV_PF_ROW
    lea     r8, [rax + r15]             ; fp16 scales of the row
    vxorps  xmm0, xmm0, xmm0
    vxorps  xmm1, xmm1, xmm1
    vxorps  xmm2, xmm2, xmm2
    vxorps  xmm3, xmm3, xmm3
    xor     ebx, ebx                    ; packed offset h
    xor     r9d, r9d                    ; fp16 scale offset (float x scales at 2 * r9)
    test    r13, r13
    jz      .tail
align 16
.blk4:
    Q8_PREFETCH [rcx + rbx]             ; a line of the stream ahead (GEMV_PF_SETUP)
    vmovq      xmm12, qword [r8 + r9]
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, [rbp + r9*2]
    Q4_GROUP   0,  xmm0, 0x00, xmm1, 0x55
    Q4_GROUP   32, xmm2, 0xAA, xmm3, 0xFF
    add     rbx, 64
    add     r9, 8
    cmp     rbx, r13
    jb      .blk4
.tail:
    cmp     rbx, r15
    jae     .red
    vmovd      xmm12, dword [r8 + r9]   ; the two scales of the last group
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, [rbp + r9*2]
    Q4_GROUP   0, xmm0, 0x00, xmm0, 0x55
.red:
    ROW_REDUCE_STORE
    mov     rax, r12
    dec     rsi
    jnz     .row
.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Q4_0 batch kernel, 1 row x 2 tokens: the codes of a group are unpacked once
; for both tokens; per token the lanes are formed as in Q4_GROUP and the float
; part is PAIR_BLK's ([A | B] in one ymm).
;   %1/%2 = code halves, %3 = x offset from r11, %4 = x sums offset from rax,
;   %5 = ymm accumulator, %6 = vpermilps immediate.
;   r11 = int8 slot of token A (+ r12 = token B), rbx / r10 = x sums of token
;   A / B minus the row start, ymm12 = combined scales [A | B].
; ----------------------------------------------------------------------------
%macro Q4P_BLK 6
    vpmaddubsw xmm4, %1, [r11 + %3]
    vpmaddubsw xmm5, %2, [r11 + %3 + 16]
    vpaddw     xmm4, xmm4, xmm5         ; int16 sum of both halves (see top)
    vpmaddwd   xmm4, xmm4, xmm15
    vpsubd     xmm4, xmm4, [rbx + rax + %4]
    vpmaddubsw xmm5, %1, [r11 + r12 + %3]
    vpmaddubsw xmm6, %2, [r11 + r12 + %3 + 16]
    vpaddw     xmm5, xmm5, xmm6         ; int16 sum of both halves (see top)
    vpmaddwd   xmm5, xmm5, xmm15
    vpsubd     xmm5, xmm5, [r10 + rax + %4]
    vinsertf128 ymm4, ymm4, xmm5, 1
    vcvtdq2ps  ymm4, ymm4
    vpermilps  ymm5, ymm12, %6
    vmulps     ymm4, ymm4, ymm5
    vaddps     %5, %5, ymm4
%endmacro

; The software-pipelined steps (PIPE_INT in matmul.asm): the int32 sums
; [A | B] of block %1 (0..3) of the 128-weight step at rax into ymm%2, with
; its codes unpacked at [r15 + rax*2 + 32 * %1] and the x sums of token A / B
; at [rbx + rax + 16 * %1] / [r10 + rax + 16 * %1]; the operations of Q4P_BLK.
%macro Q4P_INT 2
    vmovdqa    xmm13, [r15 + rax*2 + 32*%1]
    vmovdqa    xmm14, [r15 + rax*2 + 32*%1 + 16]
    vpmaddubsw xmm4, xmm13, [r11 + 32*%1]
    vpmaddubsw xmm5, xmm14, [r11 + 32*%1 + 16]
    vpaddw     xmm4, xmm4, xmm5
    vpmaddwd   xmm4, xmm4, xmm15
    vpsubd     xmm4, xmm4, [rbx + rax + 16*%1]
    vpmaddubsw xmm5, xmm13, [r11 + r12 + 32*%1]
    vpmaddubsw xmm6, xmm14, [r11 + r12 + 32*%1 + 16]
    vpaddw     xmm5, xmm5, xmm6
    vpmaddwd   xmm5, xmm5, xmm15
    vpsubd     xmm5, xmm5, [r10 + rax + 16*%1]
    vinsertf128 ymm%2, ymm4, xmm5, 1
%endmacro

; One 64-weight group (32 packed bytes at [rax + %1]): %2/%3 accumulator and
; lane of the low-nibble block, %4/%5 of the high-nibble block. Its codes come
; unpacked from the row's buffer (64 bytes per group at 2 * the packed offset:
; r15 = buffer - 2 * row start).
%macro Q4P_GROUP 5
    vmovdqa    xmm10, [r15 + rax*2 + 2*%1]
    vmovdqa    xmm11, [r15 + rax*2 + 2*%1 + 16]
    vmovdqa    xmm8, [r15 + rax*2 + 2*%1 + 32]
    vmovdqa    xmm9, [r15 + rax*2 + 2*%1 + 48]
    Q4P_BLK    xmm10, xmm11, 2*%1, %1, %2, %3
    Q4P_BLK    xmm8, xmm9, 2*%1 + 32, %1 + 16, %4, %5
%endmacro

; Q4_UNPACK: the packed codes of a row (rbx, K/2 bytes) into the buffer r10 as
; 64 bytes per 64-weight group, low nibbles (block A) then high nibbles
; (block B), once for all its token pairs. Clobbers rbx, r10, r15, xmm8-11.
%macro Q4_UNPACK 0
    mov     r15, [rsp + 40]
    shr     r15, 5                      ; 64-weight groups
%%g:
    vmovdqu    xmm10, [rbx]
    vmovdqu    xmm11, [rbx + 16]
    vpsrlw     xmm8, xmm10, 4
    vpsrlw     xmm9, xmm11, 4
    vpand      xmm10, xmm10, xmm14
    vpand      xmm11, xmm11, xmm14
    vpand      xmm8, xmm8, xmm14
    vpand      xmm9, xmm9, xmm14
    vmovdqa    [r10], xmm10
    vmovdqa    [r10 + 16], xmm11
    vmovdqa    [r10 + 32], xmm8
    vmovdqa    [r10 + 48], xmm9
    add     rbx, 32
    add     r10, 64
    dec     r15
    jnz     %%g
%endmacro

; void matmul_q4_0_batch_range(const void *W, const void *set, float *out,
;                              uint64 K, uint64 r0, uint64 r1)
; Same contract as matmul_q8_0_batch_range. The codes of a row are unpacked
; once (Q4_UNPACK, K bytes 64-byte aligned on the stack) for all its token
; pairs, which load them instead of unpacking 16 bytes with 3 operations
; each (results/q4-unpack-x86.txt).
%define Q4_BUF 72                       ; stack offset of the unpacked codes
matmul_q4_0_batch_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, Q4_BUF + Q8_MAX_K + 64 ; [rsp] out row, [+8] row, [+16] xq A, [+24] xs A,
    mov     [rsp + 32], rsi             ; [+32] slot set, [+40] K/2, [+48] K/2 & -64,
    lea     rax, [rsp + Q4_BUF + 63]    ; [+56] codes, [+64] end of the row's codes
    and     rax, -64
    mov     [rsp + 56], rax
    mov     rsi, r9
    sub     rsi, r8                     ; rows
    jle     .p_exit
    lea     rdx, [rdx + r8 * 4]
    mov     [rsp], rdx
    vmovdqa xmm15, [rel q8_one16x8]
    vmovdqa xmm14, [rel q4_mask0f]
    mov     r15, rcx
    shr     r15, 1
    mov     [rsp + 40], r15
    and     r15, -64
    mov     [rsp + 48], r15
    mov     r14, rcx
    shr     r14, 4
    add     r14, [rsp + 40]             ; row stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
    mov     [rsp + 8], rax
    mov     rcx, [rel g_mm_m4]          ; token stride in out (bytes)

.p_row:
    vmovdqa xmm14, [rel q4_mask0f]      ; (the pair loop takes xmm14)
    mov     rbx, [rsp + 8]              ; the row's codes, unpacked once
    mov     r10, [rsp + 56]
    Q4_UNPACK
    mov     rax, [rsp + 8]
    add     rax, [rsp + 40]
    mov     [rsp + 64], rax
    mov     rdx, [rsp]
    mov     r11, [rsp + 32]             ; int8 slot of token 0
    lea     rbp, [r11 + Q8B_XS]         ; its scales
    mov     rdi, [rel g_mm_b]
.p_pair:
    mov     r12d, XQ_STRIDE             ; token B: the next slot (int8 and x sums)
    mov     r13d, XS_STRIDE
    cmp     rdi, 2
    jae     .p_go
    xor     r12d, r12d                  ; last odd token: B = A, B is not stored
    xor     r13d, r13d
.p_go:
    mov     [rsp + 16], r11
    mov     [rsp + 24], rbp
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    mov     rax, [rsp + 8]
    mov     r8, rax
    add     r8, [rsp + 40]              ; fp16 scales of the row
    mov     r9, rax
    add     r9, [rsp + 48]              ; end of the 128-weight steps
    lea     rbx, [r11 + Q8B_XC]
    sub     rbx, rax                    ; x sums of token A at [rbx + rax + h']
    lea     r10, [rbx + r12]            ; ... of token B
    mov     r15, [rsp + 56]
    sub     r15, rax
    sub     r15, rax                    ; unpacked codes at [r15 + rax*2 + 2h]
    cmp     rax, r9
    jae     .p_tail
    Q8_PREFETCH [rax + r14]             ; the first step: sums only
    Q8P_SCALES
    Q4P_INT    0, 7
    Q4P_INT    1, 8
    Q4P_INT    2, 9
    Q4P_INT    3, 10
    jmp     .p_next
align 16
.p_blk4:                                ; sums of this step, floats of the last
    Q8_PREFETCH [rax + r14]
    Q8P_SCALES
    PIPE_FLT   7, 0x00, 0
    Q4P_INT    0, 7
    PIPE_FLT   8, 0x55, 1
    Q4P_INT    1, 8
    PIPE_FLT   9, 0xAA, 2
    Q4P_INT    2, 9
    PIPE_FLT   10, 0xFF, 3
    Q4P_INT    3, 10
.p_next:
    vmovaps ymm11, ymm12
    add     rax, 64
    add     r11, 128
    add     r8, 8
    add     rbp, 16
    cmp     rax, r9
    jb      .p_blk4
    PIPE_FLT4                           ; the floats of the last step
.p_tail:
    cmp     rax, [rsp + 64]
    jae     .p_red
    vmovd      xmm7, dword [r8]         ; the two scales of the last group
    vcvtph2ps  xmm7, xmm7
    vmulps     xmm12, xmm7, [rbp]
    vmulps     xmm8, xmm7, [rbp + r13]
    vinsertf128 ymm12, ymm12, xmm8, 1
    Q4P_GROUP  0, ymm0, 0x00, ymm0, 0x55
.p_red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vmovss  [rdx], xmm0
    mov     r11, [rsp + 16]
    mov     rbp, [rsp + 24]
    test    r12, r12
    jz      .p_row_done
    vextractf128 xmm1, ymm0, 1
    vmovss  [rdx + rcx], xmm1
    lea     rdx, [rdx + rcx * 2]
    add     r11, 2 * XQ_STRIDE
    add     rbp, 2 * XS_STRIDE
    sub     rdi, 2
    jnz     .p_pair
.p_row_done:
    add     qword [rsp], 4
    add     [rsp + 8], r14
    dec     rsi
    jnz     .p_row
.p_exit:
    vzeroupper
    add     rsp, Q4_BUF + Q8_MAX_K + 64
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Q4_K. Q4K_DECODE: the 16-byte super-block header at [%1] ->
;   xmm6 = sc 0..3, xmm5 = sc 4..7, xmm4 = m 0..3, xmm7 = m 4..7 (float),
;   xmm11 lanes 0/1 = d / dmin. Clobbers xmm4..7, xmm11.
; Byte j of the u32 at offset 12 holds the high bits of sc 4j/4 .. (j = 0, 1)
; and of m (j = 2, 3), two bits per value; vpshufb puts that byte at the
; position of each value and a shift per position (by word: psllw 4 / 2,
; none, psrlw 2) brings the value's two bits to bits 4..5.
; ----------------------------------------------------------------------------
%macro Q4K_DECODE 1
    vmovdqu    xmm4, %1
    vcvtph2ps  xmm11, xmm4              ; d, dmin
    vpsrldq    xmm5, xmm4, 4            ; b0..b7
    vpand      xmm6, xmm5, xmm14        ; low 4 bits of sc_j
    vpsrlw     xmm5, xmm5, 4
    vpand      xmm5, xmm5, xmm14        ; low 4 bits of m_j
    vpunpcklqdq xmm6, xmm6, xmm5
    vpshufb    xmm4, xmm4, [rel q4k_hsel]
    vpsllw     xmm5, xmm4, 4
    vpand      xmm5, xmm5, [rel q4k_k0]
    vpor       xmm6, xmm6, xmm5
    vpsllw     xmm5, xmm4, 2
    vpand      xmm5, xmm5, [rel q4k_k1]
    vpor       xmm6, xmm6, xmm5
    vpand      xmm5, xmm4, [rel q4k_k2]
    vpor       xmm6, xmm6, xmm5
    vpsrlw     xmm5, xmm4, 2
    vpand      xmm5, xmm5, [rel q4k_k3]
    vpor       xmm6, xmm6, xmm5         ; bytes 0..7: sc_j, 8..15: m_j
    vpsrldq    xmm5, xmm6, 4
    vpmovzxbd  xmm5, xmm5
    vcvtdq2ps  xmm5, xmm5
    vpsrldq    xmm4, xmm6, 8
    vpmovzxbd  xmm4, xmm4
    vcvtdq2ps  xmm4, xmm4
    vpsrldq    xmm7, xmm6, 12
    vpmovzxbd  xmm7, xmm7
    vcvtdq2ps  xmm7, xmm7
    vpmovzxbd  xmm6, xmm6
    vcvtdq2ps  xmm6, xmm6
%endmacro

; Q4_K GEMV: one 64-weight group, no x-sum correction; %3 / %6 is the scale
; register (xmm12: sub-blocks 0..3, xmm13: 4..7) of the low / high block.
%macro Q4K_GROUP 7
    vmovdqu    xmm6, [rax + rbx + %1]
    vmovdqu    xmm7, [rax + rbx + %1 + 16]
    vpand      xmm4, xmm6, xmm14
    vpand      xmm5, xmm7, xmm14
    vpsrlw     xmm6, xmm6, 4
    vpsrlw     xmm7, xmm7, 4
    vpand      xmm6, xmm6, xmm14
    vpand      xmm7, xmm7, xmm14
    vpmaddubsw xmm4, xmm4, [r11 + rbx*2 + 2*%1]
    vpmaddubsw xmm5, xmm5, [r11 + rbx*2 + 2*%1 + 16]
    vpaddw     xmm4, xmm4, xmm5         ; int16 sum of both halves (see top)
    vpmaddwd   xmm4, xmm4, xmm15
    vcvtdq2ps  xmm4, xmm4
    vpermilps  xmm5, %3, %4
    vmulps     xmm4, xmm4, xmm5
    vaddps     %2, %2, xmm4
    vpmaddubsw xmm6, xmm6, [r11 + rbx*2 + 2*%1 + 32]
    vpmaddubsw xmm7, xmm7, [r11 + rbx*2 + 2*%1 + 48]
    vpaddw     xmm6, xmm6, xmm7         ; int16 sum of both halves (see top)
    vpmaddwd   xmm6, xmm6, xmm15
    vcvtdq2ps  xmm6, xmm6
    vpermilps  xmm7, %6, %7
    vmulps     xmm6, xmm6, xmm7
    vaddps     %5, %5, xmm6
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q4k_range(const void *W, const float *x, float *out,
;                       uint64 K, uint64 r0, uint64 r1)
; Q4_K rows (K multiple of 256) x quantize_x_q8_0 activations (q8_xq, q8_xs,
; q8_xf). Per super-block: xmm12/13 = d * sc_j * scale_x of sub-blocks 0..3 /
; 4..7, and dmin * sum(m_j * scale_x * sum(x)) is taken off xmm0.
; ----------------------------------------------------------------------------
matmul_q4k_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rsi, r9
    sub     rsi, r8                     ; rows
    jle     .exit
    lea     rdx, [rdx + r8 * 4]
    vmovdqa xmm15, [rel q8_one16x8]
    vmovdqa xmm14, [rel q4_mask0f]
    lea     r11, [rel q8_xq]
    lea     r10, [rel q8_xf]
    lea     rbp, [rel q8_xs]
    mov     r15, rcx
    shr     r15, 1                      ; K/2
    mov     r14, rcx
    shr     r14, 4
    add     r14, r15                    ; row stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
    GEMV_PF_SETUP
align 16
.row:
    lea     r12, [rax + r14]
    GEMV_PF_ROW
    lea     r8, [rax + r15]             ; super-block headers of the row
    vxorps  xmm0, xmm0, xmm0
    vxorps  xmm1, xmm1, xmm1
    vxorps  xmm2, xmm2, xmm2
    vxorps  xmm3, xmm3, xmm3
    xor     ebx, ebx                    ; packed offset
    xor     r9d, r9d                    ; header offset; x scales and sums at 2 * r9
align 16
.sb:
    Q8_PREFETCH [rcx + rbx]             ; two lines of the stream ahead
    Q8_PREFETCH [rcx + rbx + 64]
    Q4K_DECODE [r8 + r9]
    vpermilps  xmm9, xmm11, 0x00        ; d
    vpermilps  xmm11, xmm11, 0x55       ; dmin
    vmulps     xmm12, xmm6, xmm9
    vmulps     xmm12, xmm12, [rbp + r9*2]
    vmulps     xmm13, xmm5, xmm9
    vmulps     xmm13, xmm13, [rbp + r9*2 + 16]
    vmulps     xmm4, xmm4, [r10 + r9*2]
    vmulps     xmm7, xmm7, [r10 + r9*2 + 16]
    vaddps     xmm4, xmm4, xmm7
    vmulps     xmm4, xmm4, xmm11
    vsubps     xmm0, xmm0, xmm4
    Q4K_GROUP  0,  xmm0, xmm12, 0x00, xmm1, xmm12, 0x55
    Q4K_GROUP  32, xmm2, xmm12, 0xAA, xmm3, xmm12, 0xFF
    Q4K_GROUP  64, xmm0, xmm13, 0x00, xmm1, xmm13, 0x55
    Q4K_GROUP  96, xmm2, xmm13, 0xAA, xmm3, xmm13, 0xFF
    add     rbx, 128
    add     r9, 16
    cmp     rbx, r15
    jb      .sb
    ROW_REDUCE_STORE
    mov     rax, r12
    dec     rsi
    jnz     .row
.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Q4_K batch kernel, software-pipelined over half super-blocks (PIPE_INT in
; matmul.asm): the int32 sums [A | B] of block %1 (0..7) of the super-block
; into ymm%2, as Q4P_INT without the x-sum correction; the codes are unpacked
; at [rbx + 32 * %1] (64 bytes per 64-weight group: the low nibbles = the
; even block, then the high nibbles = the odd one).
%macro Q4KP_INT 2
    vmovdqa    xmm13, [rbx + 32*%1]
    vmovdqa    xmm14, [rbx + 32*%1 + 16]
    vpmaddubsw xmm4, xmm13, [r11 + 32*%1]
    vpmaddubsw xmm5, xmm14, [r11 + 32*%1 + 16]
    vpaddw     xmm4, xmm4, xmm5         ; int16 sum of both halves (see top)
    vpmaddwd   xmm4, xmm4, xmm15
    vpmaddubsw xmm5, xmm13, [r11 + r12 + 32*%1]
    vpmaddubsw xmm6, xmm14, [r11 + r12 + 32*%1 + 16]
    vpaddw     xmm5, xmm5, xmm6
    vpmaddwd   xmm5, xmm5, xmm15
    vinsertf128 ymm%2, ymm4, xmm5, 1
%endmacro
; ymm12 = d * sc of the sub-blocks of one half ([r8 + %1], %1 = 0: 0..3,
; 16: 4..7) times the x scales of tokens A and B
%macro Q4KP_SCALES 1
    vmovups    xmm4, [r8 + %1]
    vmulps     xmm12, xmm4, [rbp + %1]
    vmulps     xmm4, xmm4, [rbp + r13 + %1]
    vinsertf128 ymm12, ymm12, xmm4, 1
%endmacro
; ymm0 -= dmin * (m_j * x scale * x sum of sub-block j, summed over j): the
; minima of a super-block, taken off before the floats of its blocks
%macro Q4KP_MIN 0
    vmovups    xmm4, [r8 + 32]          ; m 0..3
    vmovups    xmm13, [r8 + 48]         ; m 4..7
    vmulps     xmm5, xmm4, [rbp + Q8B_XF_XS]
    vmulps     xmm6, xmm13, [rbp + Q8B_XF_XS + 16]
    vaddps     xmm5, xmm5, xmm6
    vmulps     xmm6, xmm4, [rbp + r13 + Q8B_XF_XS]
    vmulps     xmm4, xmm13, [rbp + r13 + Q8B_XF_XS + 16]
    vaddps     xmm6, xmm6, xmm4
    vinsertf128 ymm5, ymm5, xmm6, 1
    vbroadcastss ymm6, [r8 + 64]        ; dmin
    vmulps     ymm5, ymm5, ymm6
    vsubps     ymm0, ymm0, ymm5
%endmacro

%define Q8B_XF_XS (Q8B_XF - Q8B_XS)     ; x sums of a slot from its scales

; void matmul_q4k_batch_range(const void *W, const void *set, float *out,
;                             uint64 K, uint64 r0, uint64 r1)
; Same contract as matmul_q8_0_batch_range; K multiple of 256. The headers of
; a row are decoded once for all its token pairs into a stack table, per
; super-block 80 bytes: d * sc_j (8 floats), m_j (8 floats), dmin (x4); the
; pairs then take the products of matmul_q4k_range from it in the same order,
; so the outputs keep its bits (Qwen3-0.6B prefill +8-13%, results/q4-x86.txt).
; The codes of the row are unpacked once as well (vpsrlw / vpand into K bytes,
; 64-byte aligned on the stack), so each token pair loads them instead of
; unpacking 16 bytes with 3 operations again (results/q4-unpack-x86.txt).
%define Q4K_TAB 64                      ; stack offset of the table
%define Q4K_BUF (Q4K_TAB + (Q8_MAX_K / 256) * 80)   ; and of the unpacked codes
matmul_q4k_batch_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, Q4K_BUF + Q8_MAX_K + 64   ; [rsp] out row, [+8] row, [+16] xq A, [+24] xs A,
    mov     [rsp + 32], rsi             ; [+32] slot set, [+40] K/2, [+48] K/256, [+56] codes
    lea     rax, [rsp + Q4K_BUF + 63]
    and     rax, -64
    mov     [rsp + 56], rax
    mov     rsi, r9
    sub     rsi, r8                     ; rows
    jle     .p_exit
    lea     rdx, [rdx + r8 * 4]
    mov     [rsp], rdx
    vmovdqa xmm15, [rel q8_one16x8]
    vmovdqa xmm14, [rel q4_mask0f]
    mov     r15, rcx
    shr     r15, 8
    mov     [rsp + 48], r15
    mov     r15, rcx
    shr     r15, 1
    mov     [rsp + 40], r15
    mov     r14, rcx
    shr     r14, 4
    add     r14, r15                    ; row stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
    mov     [rsp + 8], rax
    mov     rcx, [rel g_mm_m4]

.p_row:
    vmovdqa xmm14, [rel q4_mask0f]      ; (the pair loop takes xmm14)
    mov     r8, [rsp + 8]
    add     r8, [rsp + 40]              ; headers of the row
    lea     r10, [rsp + Q4K_TAB]
    mov     r15, [rsp + 48]
.p_dec:
    Q4K_DECODE [r8]
    vpermilps  xmm9, xmm11, 0x00        ; d
    vmulps     xmm6, xmm6, xmm9         ; d * sc 0..3, as matmul_q4k_range
    vmulps     xmm5, xmm5, xmm9         ; d * sc 4..7
    vpermilps  xmm11, xmm11, 0x55       ; dmin
    vmovups    [r10], xmm6
    vmovups    [r10 + 16], xmm5
    vmovups    [r10 + 32], xmm4         ; m 0..3
    vmovups    [r10 + 48], xmm7         ; m 4..7
    vmovups    [r10 + 64], xmm11
    add     r8, 16
    add     r10, 80
    dec     r15
    jnz     .p_dec
    mov     rbx, [rsp + 8]              ; the row's codes, unpacked once
    mov     r10, [rsp + 56]
    Q4_UNPACK
    mov     rdx, [rsp]
    mov     r11, [rsp + 32]
    lea     rbp, [r11 + Q8B_XS]
    mov     rdi, [rel g_mm_b]
.p_pair:
    mov     r12d, XQ_STRIDE
    mov     r13d, XS_STRIDE
    cmp     rdi, 2
    jae     .p_go
    xor     r12d, r12d
    xor     r13d, r13d
.p_go:
    mov     [rsp + 16], r11
    mov     [rsp + 24], rbp
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    mov     rax, [rsp + 8]
    mov     r9, rax
    add     r9, [rsp + 40]              ; end of the packed codes
    lea     r8, [rsp + Q4K_TAB]         ; decoded headers
    mov     rbx, [rsp + 56]             ; unpacked codes
    Q8_PREFETCH [rax + r14]
    Q8_PREFETCH [rax + r14 + 64]
    Q4KP_MIN                            ; the first super-block: its minima,
    Q4KP_SCALES 0                       ; the sums of blocks 0..3
    Q4KP_INT   0, 7
    Q4KP_INT   1, 8
    Q4KP_INT   2, 9
    Q4KP_INT   3, 10
align 16
.p_sb:                                  ; the sums of blocks 4..7, the floats
    vmovaps ymm11, ymm12                ; of 0..3
    Q4KP_SCALES 16
    PIPE_FLT   7, 0x00, 0
    Q4KP_INT   4, 7
    PIPE_FLT   8, 0x55, 1
    Q4KP_INT   5, 8
    PIPE_FLT   9, 0xAA, 2
    Q4KP_INT   6, 9
    PIPE_FLT   10, 0xFF, 3
    Q4KP_INT   7, 10
    vmovaps ymm11, ymm12
    add     rax, 128
    add     rbx, 256
    add     r11, 256
    add     r8, 80
    add     rbp, 32
    cmp     rax, r9
    jae     .p_last
    Q8_PREFETCH [rax + r14]             ; the next super-block: the sums of
    Q8_PREFETCH [rax + r14 + 64]        ; blocks 0..3, the floats of 4..7 of
    Q4KP_SCALES 0                       ; the last one, then its minima
    PIPE_FLT   7, 0x00, 0
    Q4KP_INT   0, 7
    PIPE_FLT   8, 0x55, 1
    Q4KP_INT   1, 8
    PIPE_FLT   9, 0xAA, 2
    Q4KP_INT   2, 9
    PIPE_FLT   10, 0xFF, 3
    Q4KP_INT   3, 10
    Q4KP_MIN
    jmp     .p_sb
.p_last:
    PIPE_FLT4                           ; the floats of blocks 4..7
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vmovss  [rdx], xmm0
    mov     r11, [rsp + 16]
    mov     rbp, [rsp + 24]
    test    r12, r12
    jz      .p_row_done
    vextractf128 xmm1, ymm0, 1
    vmovss  [rdx + rcx], xmm1
    lea     rdx, [rdx + rcx * 2]
    add     r11, 2 * XQ_STRIDE
    add     rbp, 2 * XS_STRIDE
    sub     rdi, 2
    jnz     .p_pair
.p_row_done:
    add     qword [rsp], 4
    add     [rsp + 8], r14
    dec     rsi
    jnz     .p_row
.p_exit:
    vzeroupper
    add     rsp, Q4K_BUF + Q8_MAX_K + 64
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
