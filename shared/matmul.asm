; ============================================================================
; matmul.asm — High-throughput AVX2 + FMA + F16C Q8_0 matmul kernels (zero libc)
;
; Weight layout (per-row split Q8_0, block size = 32, int8 in [-127, 127]):
;   v2 (FP16 scales, HDR_FLAG_FP16_SCALES):
;     row_stride = K + (K / 32) * 2 = K + (K >> 4) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 IEEE-754 fp16 block scales
;   v1 (FP32 scales, legacy):
;     row_stride = K + (K / 32) * 4 = K + (K >> 3) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 fp32 block scales
;
; Ivy Bridge port (AVX + F16C, no AVX2 / FMA):
;   FAST_Q8=1 (only mode): Q8_0 x Q8_0 INT8xINT8 on 128-bit integer SIMD
;                        (vpsignb + vpmaddubsw + vpmaddwd + vcvtdq2ps, then
;                        separate vmulps + vaddps), |x| precomputed once per
;                        matmul, 1-row sequential 4-block (128B) unrolled with
;                        software prefetch about 1.5 rows ahead (GEMV_PF).
;                        Auto-detects v1 (fp32) and v2 (fp16) scales.
;   FAST_Q8=0 is not ported (assembly stops with %error).
;
; Q4_0 and Q4_K weights (.asmbin v4, upstream's format, see matmul_q4.inc):
;   matmul_q8_0_range and matmul_q8_0_batch_range run the Q4 kernels while
;   g_wtype is 1 (Q4_0) or 2 (Q4_K). The main thread sets it before it
;   publishes a job, like the other job parameters. While g_q4_on is set,
;   quantization also writes per block 8 * the sums of x over the weights of
;   each int32 lane (xc, 16 bytes) and scale * sum(x) (xf, float).
;
; Functions:
;   matmul_set_fp16   : (uint64 is_fp16)
;   quantize_x_q8_0   : (const float *x, uint64 K)  [FAST_Q8=1]
;   dequant_row_q4_0  : (const void *row_ptr, float *out, uint64 K)
;   dequant_row_q8_0  : (const void *row_ptr, float *out, uint64 K)
;   matmul_q8_0_range : (const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
;   dot_f32_avx2      : (const float *a, const float *b, uint64 n) -> xmm0
;   saxpy_f32_avx2    : (float *dst, const float *src, uint64 n, float alpha)
; ============================================================================

bits 64
default rel

%include "constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%ifndef Q8_PREFETCH
%define Q8_PREFETCH prefetcht0
%endif

%define XQ_STRIDE (Q8_MAX_K + 64)            ; per-token slot, +64 avoids L1 set aliasing
%define XS_STRIDE ((Q8_MAX_K / 32) * 4 + 64)
; A slot set holds MAX_BATCH quantized activation vectors: int8 slots at +0,
; fp32 block scales at +Q8B_XS, and for Q4 weights the x sums of each block:
; 16 bytes at +Q8B_XC (the same stride as the int8 slot, so token B of a pair
; is at the same offset for both) and a float at +Q8B_XF. There are two sets
; (q8b_x, q8b_x2), so a pool job can read one while it writes the other.
%define Q8B_XS (MAX_BATCH * XQ_STRIDE)
%define Q8B_XC (Q8B_XS + MAX_BATCH * XS_STRIDE)
%define Q8B_XF (Q8B_XC + MAX_BATCH * XQ_STRIDE)
%define Q8B_SET (Q8B_XF + MAX_BATCH * XS_STRIDE)

section .text

global matmul_set_fp16
%if FAST_Q8
global quantize_x_q8_0
global quantize_x_batch
global quantize_x_slot
global matmul_q8_0_batch_range
global q8b_x
global q8b_x2
global g_mm_b
global g_mm_m4
global g_wtype
global g_q4_on
global dequant_row_q4_0
%endif
global dequant_row_q8_0
global matmul_q8_0_range
global dot_f32_avx2
global saxpy_f32_avx2

; ----------------------------------------------------------------------------
; void matmul_set_fp16(uint64 is_fp16)
; rdi = 0 for v1 FP32 scales, non-zero for v2 FP16 scales
; ----------------------------------------------------------------------------
matmul_set_fp16:
    xor     eax, eax
    test    rdi, rdi
    setnz   al
    mov     [rel g_fp16_scales], eax
    ret

; ----------------------------------------------------------------------------
; void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 32)
; Auto-detects v1 FP32 vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
dequant_row_q8_0:
    lea     r8, [rdi + rdx]             ; scales_ptr = row_ptr + K
    mov     rcx, rdx
    shr     rcx, 5                      ; nb = K / 32
    mov     r11d, [rel g_fp16_scales]
    xor     eax, eax                    ; b = 0
.lp:
    cmp     rax, rcx
    jae     .done
    test    r11d, r11d
    jnz     .sc_f16
    vbroadcastss ymm4, [r8 + rax*4]     ; v1 fp32 scale[b]
    jmp     .sc_ok
.sc_f16:
    movzx   r10d, word [r8 + rax*2]     ; v2 fp16 scale[b]
    vmovd   xmm4, r10d
    vcvtph2ps xmm4, xmm4
    vshufps xmm4, xmm4, xmm4, 0
    vinsertf128 ymm4, ymm4, xmm4, 1
.sc_ok:
    mov     r9, rax
    shl     r9, 5                       ; b * 32 (q offset)
    mov     r10, rax
    shl     r10, 7                      ; b * 128 (out offset)

    ; 256-bit vpmovsxbd is AVX2: sign-extend 4 bytes at a time, join halves
    vpmovsxbd xmm0, dword [rdi + r9]
    vpmovsxbd xmm5, dword [rdi + r9 + 4]
    vinsertf128 ymm0, ymm0, xmm5, 1
    vpmovsxbd xmm1, dword [rdi + r9 + 8]
    vpmovsxbd xmm5, dword [rdi + r9 + 12]
    vinsertf128 ymm1, ymm1, xmm5, 1
    vpmovsxbd xmm2, dword [rdi + r9 + 16]
    vpmovsxbd xmm5, dword [rdi + r9 + 20]
    vinsertf128 ymm2, ymm2, xmm5, 1
    vpmovsxbd xmm3, dword [rdi + r9 + 24]
    vpmovsxbd xmm5, dword [rdi + r9 + 28]
    vinsertf128 ymm3, ymm3, xmm5, 1
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vmulps  ymm0, ymm0, ymm4
    vmulps  ymm1, ymm1, ymm4
    vmulps  ymm2, ymm2, ymm4
    vmulps  ymm3, ymm3, ymm4
    vmovups [rsi + r10], ymm0
    vmovups [rsi + r10 + 32], ymm1
    vmovups [rsi + r10 + 64], ymm2
    vmovups [rsi + r10 + 96], ymm3

    inc     rax
    jmp     .lp
.done:
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void quantize_x_q8_0(const float *x, uint64 K)
; rdi = x (f32), rsi = K (multiple of 32, <= Q8_MAX_K)
; Quantizes x into Q8_0 blocks of 32 ONCE before matmul dispatch:
;   q8_xq[0..K-1]  : int8 in [-127, 127] (fits in L1D)
;   q8_xa[0..K-1]  : |q8_xq| as uint8. It does not depend on the weight row,
;                    so it is computed here once instead of per row.
;   q8_xs[0..K/32] : float32 scale = max_abs / 127.0f
; Ivy Bridge: int32 -> int8 packing runs on 128-bit halves, which keeps the
; bytes in linear order (no vpermd fix-up needed).
; ----------------------------------------------------------------------------
quantize_x_q8_0:
    lea     r9, [rel q8_xq]
    lea     r10, [rel q8_xs]
    lea     r11, [rel q8_xa]
    lea     rdx, [rel q8_xc]
    lea     r8, [rel q8_xf]
; quantize_core: rdi = x, rsi = K, r9 = xq, r10 = xs, r11 = xa (0 = skip |x|),
; rdx = xc, r8 = xf (written only while g_q4_on). Keeps rdi and rsi.
; Clobbers rax, rcx, rdx, r8-r11 and SIMD registers only.
quantize_core:
    cmp     dword [rel g_q4_on], 0
    jne     .q4_sums
    xor     edx, edx                    ; Q8_0 weights only: no x sums
.q4_sums:
    mov     rcx, rsi
    shr     rcx, 5                      ; nb = K / 32

    vbroadcastss ymm12, [rel q8_abs_mask]
    vmovss  xmm13, [rel q8_inv_127]
    vmovss  xmm14, [rel q8_f127]
    vxorps  xmm15, xmm15, xmm15
    vmovdqa xmm10, [rel q8_min_i8x16]
    vmovdqa xmm9, [rel q4_eights]

    xor     eax, eax                    ; x byte offset (b * 128)
.qlp:
    test    rcx, rcx
    jz      .qdone

    vmovups ymm0, [rdi + rax]
    vmovups ymm1, [rdi + rax + 32]
    vmovups ymm2, [rdi + rax + 64]
    vmovups ymm3, [rdi + rax + 96]

    vandps  ymm4, ymm0, ymm12
    vandps  ymm5, ymm1, ymm12
    vandps  ymm6, ymm2, ymm12
    vandps  ymm7, ymm3, ymm12
    vmaxps  ymm4, ymm4, ymm5
    vmaxps  ymm6, ymm6, ymm7
    vmaxps  ymm4, ymm4, ymm6

    vextractf128 xmm5, ymm4, 1
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x0E
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x01
    vmaxss  xmm4, xmm4, xmm5            ; xmm4 = max_abs

    vmulss  xmm11, xmm4, xmm13          ; scale_x = max_abs / 127.0f
    vmovss  [r10], xmm11

    vxorps  xmm6, xmm6, xmm6            ; inv_scale = 0.0f if max_abs == 0
    vucomiss xmm4, xmm15
    jbe     .qinv_ok
    vdivss  xmm6, xmm14, xmm4           ; inv_scale = 127.0f / max_abs
.qinv_ok:
    vshufps xmm6, xmm6, xmm6, 0
    vinsertf128 ymm6, ymm6, xmm6, 1

    vmulps  ymm0, ymm0, ymm6
    vmulps  ymm1, ymm1, ymm6
    vmulps  ymm2, ymm2, ymm6
    vmulps  ymm3, ymm3, ymm6

    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3

    vextractf128 xmm4, ymm0, 1
    vextractf128 xmm5, ymm1, 1
    vextractf128 xmm6, ymm2, 1
    vextractf128 xmm7, ymm3, 1
    vpackssdw xmm0, xmm0, xmm4          ; x[0..7]   int16
    vpackssdw xmm1, xmm1, xmm5          ; x[8..15]
    vpackssdw xmm2, xmm2, xmm6          ; x[16..23]
    vpackssdw xmm3, xmm3, xmm7          ; x[24..31]
    vpacksswb xmm0, xmm0, xmm1          ; x[0..15]  int8
    vpacksswb xmm2, xmm2, xmm3          ; x[16..31] int8
    vpmaxsb xmm0, xmm0, xmm10           ; clamp >= -127 (prevents -128 overflow)
    vpmaxsb xmm2, xmm2, xmm10

    vmovdqa [r9], xmm0                  ; q8_xq[b*32 .. b*32+31]
    vmovdqa [r9 + 16], xmm2
    test    rdx, rdx
    jz      .qabs
    ; Q4 weights: lane i of a block's int32 dot product covers x[4i..4i+3]
    ; and x[16+4i..16+4i+3]; xc gets 8 * their sum per lane, xf scale * sum(x)
    vpmaddubsw xmm1, xmm9, xmm0         ; 8 * (x[2k] + x[2k+1])
    vpmaddubsw xmm3, xmm9, xmm2
    vpmaddwd   xmm1, xmm1, [rel q8_one16x8]
    vpmaddwd   xmm3, xmm3, [rel q8_one16x8]
    vpaddd     xmm1, xmm1, xmm3
    vmovdqu    [rdx], xmm1
    vphaddd    xmm1, xmm1, xmm1
    vphaddd    xmm1, xmm1, xmm1
    vpsrad     xmm1, xmm1, 3            ; sum of the 32 x (exact)
    vcvtdq2ps  xmm1, xmm1
    vmulss     xmm1, xmm1, xmm11
    vmovss     [r8], xmm1
    add     rdx, 16
    add     r8, 4
.qabs:
    test    r11, r11
    jz      .qnext                      ; batch slots keep no |x|
    vpabsb  xmm0, xmm0
    vpabsb  xmm2, xmm2
    vmovdqa [r11], xmm0                 ; q8_xa[b*32 .. b*32+31]
    vmovdqa [r11 + 16], xmm2
    add     r11, 32
.qnext:
    add     rax, 128
    add     r9, 32
    add     r10, 4
    dec     rcx
    jmp     .qlp
.qdone:
    ret

; Software prefetch of the decode GEMVs (Q8_0, Q4_0, Q4_K). A row holds its
; codes (r15 = Kb bytes) and then its scales, which the kernel reads from the
; row's first block on. Upstream's stream ran Kb bytes ahead of the codes
; being read, so it asked for a row's scales only when that row began, and
; a Q4 row of K = 1024 (576 bytes) was all the distance it had. Now the
; stream runs rdi = max(2048, stride + Kb / 2) bytes ahead, so the scales of
; the next row are on their way while the current one runs, and it stops at
; the last row of the item (rsi rows left, this one included): past it lie
; rows that another thread will read, and with 16 threads asking for them
; early cost 1-2% of decode. GEMV_PF_SETUP after the first row's address
; (rax; r14 = stride, r15 = Kb; clobbers rcx), GEMV_PF_ROW at each row:
; rcx = the base of its stream.
%macro GEMV_PF_SETUP 0
    mov     rdi, r15
    shr     rdi, 1
    add     rdi, r14
    mov     ecx, 2048
    cmp     rdi, rcx
    cmovb   rdi, rcx
%endmacro
%macro GEMV_PF_ROW 0
    lea     rcx, [rsi - 1]
    imul    rcx, r14                    ; bytes of the item after this row
    cmp     rcx, rdi
    cmova   rcx, rdi
    add     rcx, rax
%endmacro

; Macro: one 32-byte Q8_0 block of the current row, AVX1 (128-bit integer).
;   %1 = byte offset of the block inside the 128-byte group (0/32/64/96)
;   %2 = f32x4 accumulator, %3 = vpermilps immediate picking the block scale
; Preconditions:
;   rax = w (current row), rbx = byte offset into the row (multiple of 32)
;   r11 = q8_xq (signed x), r10 = q8_xa (|x|), xmm12 = 4 combined scales
;   xmm15 = 8x int16(1)
; The two 16-byte halves are summed in int32 before conversion; this is
; exact because |sum| <= 8 * 127 * 127.
%macro INT8_BLK_AVX1 3
    vmovdqu    xmm6, [rax + rbx + %1]
    vmovdqu    xmm7, [rax + rbx + %1 + 16]
    vpsignb    xmm6, xmm6, [r11 + rbx + %1]       ; w * sign(x)
    vpsignb    xmm7, xmm7, [r11 + rbx + %1 + 16]
    vmovdqa    xmm4, [r10 + rbx + %1]             ; |x|
    vmovdqa    xmm5, [r10 + rbx + %1 + 16]
    vpmaddubsw xmm6, xmm4, xmm6                   ; 8x int16 pair sums
    vpmaddubsw xmm7, xmm5, xmm7
    vpmaddwd   xmm6, xmm6, xmm15                  ; 4x int32
    vpmaddwd   xmm7, xmm7, xmm15
    vpaddd     xmm6, xmm6, xmm7
    vcvtdq2ps  xmm6, xmm6
    vpermilps  xmm8, xmm12, %3
    vmulps     xmm6, xmm6, xmm8
    vaddps     %2, %2, xmm6
%endmacro

; 1 row x 4 blocks (128 bytes = 2 cache lines), and the two lines of the
; prefetch stream that far ahead (GEMV_PF_SETUP).
%macro INT8_1ROW_4BLK 0
    Q8_PREFETCH [rcx + rbx]
    Q8_PREFETCH [rcx + rbx + 64]
    INT8_BLK_AVX1 0,  xmm0, 0x00
    INT8_BLK_AVX1 32, xmm1, 0x55
    INT8_BLK_AVX1 64, xmm2, 0xAA
    INT8_BLK_AVX1 96, xmm3, 0xFF
%endmacro

%macro ROW_REDUCE_STORE 0
    vaddps  xmm0, xmm0, xmm1
    vaddps  xmm2, xmm2, xmm3
    vaddps  xmm0, xmm0, xmm2
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss  [rdx], xmm0
    add     rdx, 4
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=1, Ivy Bridge: 1-row sequential 4-block INT8xINT8 kernel on 128-bit
; integer SIMD (SSSE3 vpsignb/vpmaddubsw + vpmaddwd), F16C scales, separate
; multiply and add instead of FMA. Every row is computed by exactly one thread
; in a fixed order, so results do not depend on the thread count.
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    cmp     dword [rel g_wtype], 0
    jne     matmul_q4_range             ; Q4_0 / Q4_K weights, same arguments
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rsi = rows_left = r1 - r0
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; rdx = out_ptr = out + r0 * 4
    vmovdqa xmm15, [rel q8_one16x8]     ; 8x int16(1)
    lea     r11, [rel q8_xq]
    lea     r10, [rel q8_xa]
    lea     rbp, [rel q8_xs]
    mov     r15, rcx                    ; r15 = K
    mov     r13, rcx
    and     r13, -128                   ; r13 = K_128 = K & ~127

    cmp     dword [rel g_fp16_scales], 0
    jne     .fast_fp16

    ; ========================================================================
    ; v1 FP32 scales: row_stride = K + (K >> 3)
    ; ========================================================================
    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride
    GEMV_PF_SETUP

align 16
.row_f32:
    lea     r12, [rax + r14]            ; r12 = w_next
    GEMV_PF_ROW
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp32)
    vxorps  xmm0, xmm0, xmm0
    vxorps  xmm1, xmm1, xmm1
    vxorps  xmm2, xmm2, xmm2
    vxorps  xmm3, xmm3, xmm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 16, ... (fp32 scale & xs offset)
    test    r13, r13
    jz      .tail_f32

align 16
.blk4_f32:
    vmovups xmm12, [r8 + r9]            ; 4x fp32 scale_w
    vmulps  xmm12, xmm12, [rbp + r9]    ; * 4x fp32 scale_x
    INT8_1ROW_4BLK
    add     rbx, 128
    add     r9, 16
    cmp     rbx, r13
    jb      .blk4_f32

.tail_f32:
    cmp     rbx, r15
    jae     .red_f32
    vmovss  xmm12, [r8 + r9]
    vmulss  xmm12, xmm12, [rbp + r9]
    INT8_BLK_AVX1 0, xmm0, 0x00
    add     rbx, 32
    add     r9, 4
    jmp     .tail_f32

.red_f32:
    ROW_REDUCE_STORE
    mov     rax, r12
    dec     rsi
    jnz     .row_f32
    jmp     .exit

    ; ========================================================================
    ; v2 FP16 scales: row_stride = K + (K >> 4)
    ; ========================================================================
.fast_fp16:
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride
    GEMV_PF_SETUP

align 16
.row_f16:
    lea     r12, [rax + r14]            ; r12 = w_next
    GEMV_PF_ROW
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp16)
    vxorps  xmm0, xmm0, xmm0
    vxorps  xmm1, xmm1, xmm1
    vxorps  xmm2, xmm2, xmm2
    vxorps  xmm3, xmm3, xmm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 8, ... (fp16 scale offset; xs = r9*2)
    test    r13, r13
    jz      .tail_f16

align 16
.blk4_f16:
    vmovq      xmm12, qword [r8 + r9]   ; 4x fp16 scale_w
    vcvtph2ps  xmm12, xmm12             ; -> 4x fp32
    vmulps     xmm12, xmm12, [rbp + r9*2] ; * 4x fp32 scale_x
    INT8_1ROW_4BLK
    add     rbx, 128
    add     r9, 8
    cmp     rbx, r13
    jb      .blk4_f16

.tail_f16:
    cmp     rbx, r15
    jae     .red_f16
    movzx   ecx, word [r8 + r9]
    vmovd   xmm12, ecx
    vcvtph2ps xmm12, xmm12
    vmulss  xmm12, xmm12, [rbp + r9*2]
    INT8_BLK_AVX1 0, xmm0, 0x00
    add     rbx, 32
    add     r9, 2
    jmp     .tail_f16

.red_f16:
    ROW_REDUCE_STORE
    mov     rax, r12
    dec     rsi
    jnz     .row_f16

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void quantize_x_batch(const float *X, uint64 K, uint64 B, uint64 x_stride_bytes)
; Quantizes B activation vectors into the per-token slots of set q8b_x with
; exactly the same code as quantize_x_q8_0.
; ----------------------------------------------------------------------------
quantize_x_batch:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    xor     ebx, ebx
.qb_lp:
    cmp     rbx, r14
    jae     .qb_done
    mov     rdi, r12
    mov     rsi, r13
    imul    rax, rbx, XQ_STRIDE
    lea     r9, [rel q8b_x]
    add     r9, rax
    lea     rdx, [r9 + Q8B_XC]
    xor     r11d, r11d                  ; no |x| slot: the tiled kernel does not read it
    imul    rax, rbx, XS_STRIDE
    lea     r10, [rel q8b_x + Q8B_XS]
    add     r10, rax
    lea     r8, [r10 + Q8B_XF - Q8B_XS]
    call    quantize_core
    add     r12, r15
    inc     rbx
    jmp     .qb_lp
.qb_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void quantize_x_slot(const float *x, uint64 n, uint64 t, uint64 k0, void *set)
; Quantizes x[0..n) into elements k0 .. k0 + n - 1 of the slot of token t in
; slot set q8b_x or q8b_x2 (k0 and n multiples of 32). Blocks are independent,
; so a token quantized in parts gets the same bytes as quantize_x_batch.
; Clobbers rax, rcx, rdx, r8-r11 and SIMD registers.
; ----------------------------------------------------------------------------
quantize_x_slot:
    imul    rax, rdx, XQ_STRIDE
    lea     r9, [r8 + rax]
    lea     r11, [r9 + Q8B_XC]
    add     r9, rcx                     ; int8 of element k0
    imul    rax, rdx, XS_STRIDE
    lea     r10, [r8 + rax + Q8B_XS]
    shr     rcx, 1
    lea     rdx, [r11 + rcx]            ; x sums of block k0 / 32 (16 bytes each)
    shr     rcx, 2                      ; scale of block k0 / 32
    add     r10, rcx
    lea     r8, [r10 + Q8B_XF - Q8B_XS]
    xor     r11d, r11d                  ; no |x| slot
    jmp     quantize_core

; ----------------------------------------------------------------------------
; Batched prefill GEMM with a 1 row x 2 token register tile (v2 fp16 scales).
; Per 32-byte block the pair shares |w|, and each token forms x * sign(w):
; vpmaddubsw(|w|, x * sign(w)) yields exactly the int16 pair sums that the
; GEMV kernel gets from vpmaddubsw(|x|, w * sign(x)) (all values are in
; [-127, 127], so neither form saturates). The float part runs on ymm with
; token A in the low and token B in the high 128 bits: one IEEE operation per
; lane, in the GEMV order, so every output is bit-identical to
; matmul_q8_0_range. Only the slots are read (|x| is not needed).
;   ymm0..3  per-block accumulators [A | B]     ymm12  combined scales [A | B]
;   xmm13/14 |w| halves   xmm15 int16 ones      xmm4..8 temporaries
; ----------------------------------------------------------------------------
%macro PAIR_BLK 3                       ; byte offset in group, ymm acc, vpermilps imm
    vpabsb     xmm14, [rax + %1]
    vpabsb     xmm13, [rax + %1 + 16]
    vmovdqu    xmm4, [r11 + %1]
    vmovdqu    xmm5, [r11 + %1 + 16]
    vpsignb    xmm4, xmm4, [rax + %1]
    vpsignb    xmm5, xmm5, [rax + %1 + 16]
    vpmaddubsw xmm4, xmm14, xmm4
    vpmaddubsw xmm5, xmm13, xmm5
    vpmaddwd   xmm4, xmm4, xmm15
    vpmaddwd   xmm5, xmm5, xmm15
    vpaddd     xmm4, xmm4, xmm5
    vmovdqu    xmm5, [r11 + r12 + %1]
    vmovdqu    xmm6, [r11 + r12 + %1 + 16]
    vpsignb    xmm5, xmm5, [rax + %1]
    vpsignb    xmm6, xmm6, [rax + %1 + 16]
    vpmaddubsw xmm5, xmm14, xmm5
    vpmaddubsw xmm6, xmm13, xmm6
    vpmaddwd   xmm5, xmm5, xmm15
    vpmaddwd   xmm6, xmm6, xmm15
    vpaddd     xmm5, xmm5, xmm6
    vinsertf128 ymm4, ymm4, xmm5, 1
    vcvtdq2ps  ymm4, ymm4
    vpermilps  ymm5, ymm12, %3
    vmulps     ymm4, ymm4, ymm5
    vaddps     %2, %2, ymm4
%endmacro

; The batch kernels run software-pipelined over groups of four blocks: an
; iteration forms the int32 sums [A | B] of its group (PIPE_INT here, its Q4
; forms in matmul_q4.inc) in ymm7..10 and finishes the group before it
; (PIPE_FLT: convert, scale, add into the accumulators ymm0..3) with that
; group's scales in ymm11. In program order each block's float steps waited
; at the end of a chain of about 30 cycles (load, sign, two multiplies,
; convert, multiply, add), and these waiting uops filled the scheduler; now
; their inputs are ready when they issue. The operations and the order of
; the additions into each accumulator are those of PAIR_BLK, so the results
; keep their bits (Q8_0 kernel alone 6.2-6.8 -> 5.3-5.7 cycles per row,
; token and block; results/prefill-pipeline.txt).
;   PIPE_INT %1 = byte offset of the block in the group, %2 = ymm index
;   PIPE_FLT %1 = ymm index of the sums, %2 = vpermilps immediate, %3 = acc
; ymm12 = the scales [A | B] of the 4 blocks at r8 (fp16) and rbp / rbp + r13
%macro Q8P_SCALES 0
    vmovq      xmm4, qword [r8]
    vcvtph2ps  xmm4, xmm4
    vmulps     xmm12, xmm4, [rbp]
    vmulps     xmm5, xmm4, [rbp + r13]
    vinsertf128 ymm12, ymm12, xmm5, 1
%endmacro
%macro PIPE_INT 2
    vpabsb     xmm14, [rax + %1]
    vpabsb     xmm13, [rax + %1 + 16]
    vmovdqu    xmm4, [r11 + %1]
    vmovdqu    xmm5, [r11 + %1 + 16]
    vpsignb    xmm4, xmm4, [rax + %1]
    vpsignb    xmm5, xmm5, [rax + %1 + 16]
    vpmaddubsw xmm4, xmm14, xmm4
    vpmaddubsw xmm5, xmm13, xmm5
    vpmaddwd   xmm4, xmm4, xmm15
    vpmaddwd   xmm5, xmm5, xmm15
    vpaddd     xmm4, xmm4, xmm5
    vmovdqu    xmm5, [r11 + r12 + %1]
    vmovdqu    xmm6, [r11 + r12 + %1 + 16]
    vpsignb    xmm5, xmm5, [rax + %1]
    vpsignb    xmm6, xmm6, [rax + %1 + 16]
    vpmaddubsw xmm5, xmm14, xmm5
    vpmaddubsw xmm6, xmm13, xmm6
    vpmaddwd   xmm5, xmm5, xmm15
    vpmaddwd   xmm6, xmm6, xmm15
    vpaddd     xmm5, xmm5, xmm6
    vinsertf128 ymm%2, ymm4, xmm5, 1
%endmacro
%macro PIPE_FLT 3
    vcvtdq2ps  ymm%1, ymm%1
    vpermilps  ymm6, ymm11, %2
    vmulps     ymm%1, ymm%1, ymm6
    vaddps     ymm%3, ymm%3, ymm%1
%endmacro
; the float steps of the group in ymm7..10 (scales ymm11)
%macro PIPE_FLT4 0
    PIPE_FLT   7, 0x00, 0
    PIPE_FLT   8, 0x55, 1
    PIPE_FLT   9, 0xAA, 2
    PIPE_FLT   10, 0xFF, 3
%endmacro

; void matmul_q8_0_batch_range(const void *W, const void *set, float *out,
;                              uint64 K, uint64 r0, uint64 r1)
; out[t * M + r] for t < g_mm_b, token stride M * 4 in g_mm_m4; activations
; from slot set q8b_x or q8b_x2.
matmul_q8_0_batch_range:
    cmp     dword [rel g_wtype], 0
    jne     matmul_q4_batch_range       ; Q4_0 / Q4_K weights, same arguments
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; [rsp] out row, [+8] row base, [+16] xq A, [+24] xs A
    mov     [rsp + 32], rsi             ; [+32] slot set
    mov     rsi, r9
    sub     rsi, r8                     ; rows
    jle     .p_exit
    lea     rdx, [rdx + r8 * 4]
    mov     [rsp], rdx
    vmovdqa xmm15, [rel q8_one16x8]
    mov     r15, rcx                    ; K
    mov     rbx, rcx
    and     rbx, -128                   ; K_128
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
    mov     [rsp + 8], rax
    mov     rcx, [rel g_mm_m4]          ; token stride in out (bytes)

.p_row:
    mov     rdx, [rsp]
    mov     r11, [rsp + 32]             ; int8 slot of token 0
    lea     rbp, [r11 + Q8B_XS]         ; its scales
    mov     rdi, [rel g_mm_b]
.p_pair:
    mov     r12d, XQ_STRIDE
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
    lea     r8, [rax + r15]             ; fp16 scales of the row
    lea     r9, [rax + rbx]             ; end of the 4-block part
    mov     r10, r8                     ; end of the int8 part
    cmp     rax, r9
    jae     .p_tail
    Q8_PREFETCH [rax + r14]             ; the first group: sums only
    Q8_PREFETCH [rax + r14 + 64]
    Q8P_SCALES
    PIPE_INT   0, 7
    PIPE_INT   32, 8
    PIPE_INT   64, 9
    PIPE_INT   96, 10
    jmp     .p_next
align 16
.p_blk4:                                ; sums of this group, floats of the last
    Q8_PREFETCH [rax + r14]
    Q8_PREFETCH [rax + r14 + 64]
    Q8P_SCALES
    PIPE_FLT   7, 0x00, 0
    PIPE_INT   0, 7
    PIPE_FLT   8, 0x55, 1
    PIPE_INT   32, 8
    PIPE_FLT   9, 0xAA, 2
    PIPE_INT   64, 9
    PIPE_FLT   10, 0xFF, 3
    PIPE_INT   96, 10
.p_next:
    vmovaps ymm11, ymm12
    add     rax, 128
    add     r11, 128
    add     r8, 8
    add     rbp, 16
    cmp     rax, r9
    jb      .p_blk4
    PIPE_FLT4                           ; the floats of the last group
.p_tail:
    cmp     rax, r10
    jae     .p_red
    movzx   r9d, word [r8]
    vmovd   xmm7, r9d
    vcvtph2ps xmm7, xmm7
    vmulss  xmm12, xmm7, [rbp]
    vmulss  xmm8, xmm7, [rbp + r13]
    vinsertf128 ymm12, ymm12, xmm8, 1
    PAIR_BLK 0, ymm0, 0x00
    add     rax, 32
    add     r11, 32
    add     r8, 2
    add     rbp, 4
    jmp     .p_tail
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
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%include "matmul_q4.inc"

%else
%error "FAST_Q8=0 (FP32-activation path) is not ported to AVX1 / Ivy Bridge; build with FAST_Q8=1"
%endif

; ----------------------------------------------------------------------------
; float dot_f32_avx2(const float *a, const float *b, uint64 n) -> xmm0
; rdi = a, rsi = b, rdx = n (multiple of 32, e.g. head_dim = 128)
; ----------------------------------------------------------------------------
dot_f32_avx2:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .red
    vmovups ymm4, [rdi + rax]
    vmovups ymm5, [rdi + rax + 32]
    vmovups ymm6, [rdi + rax + 64]
    vmovups ymm7, [rdi + rax + 96]
    vmulps  ymm4, ymm4, [rsi + rax]
    vmulps  ymm5, ymm5, [rsi + rax + 32]
    vmulps  ymm6, ymm6, [rsi + rax + 64]
    vmulps  ymm7, ymm7, [rsi + rax + 96]
    vaddps  ymm0, ymm0, ymm4
    vaddps  ymm1, ymm1, ymm5
    vaddps  ymm2, ymm2, ymm6
    vaddps  ymm3, ymm3, ymm7
    add     rax, 128
    jmp     .lp
.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void saxpy_f32_avx2(float *dst, const float *src, uint64 n, float alpha)
; rdi = dst, rsi = src, rdx = n (multiple of 32, e.g. head_dim = 128), xmm0 = alpha
; dst[i] += alpha * src[i]
; ----------------------------------------------------------------------------
saxpy_f32_avx2:
    vshufps xmm0, xmm0, xmm0, 0
    vinsertf128 ymm0, ymm0, xmm0, 1
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .done
    vmulps  ymm1, ymm0, [rsi + rax]
    vmulps  ymm2, ymm0, [rsi + rax + 32]
    vmulps  ymm3, ymm0, [rsi + rax + 64]
    vmulps  ymm4, ymm0, [rsi + rax + 96]
    vaddps  ymm1, ymm1, [rdi + rax]
    vaddps  ymm2, ymm2, [rdi + rax + 32]
    vaddps  ymm3, ymm3, [rdi + rax + 64]
    vaddps  ymm4, ymm4, [rdi + rax + 96]
    vmovups [rdi + rax], ymm1
    vmovups [rdi + rax + 32], ymm2
    vmovups [rdi + rax + 64], ymm3
    vmovups [rdi + rax + 96], ymm4
    add     rax, 128
    jmp     .lp
.done:
    ret

%if FAST_Q8
section .rodata
align 32
q8_one16x8:   times 8 dw 1
q8_min_i8x16: times 16 db -127
q8_abs_mask:  dd 0x7FFFFFFF
q8_f127:      dd 127.0
q8_inv_127:   dd 0.007874015748031496       ; 1.0f / 127.0f
align 16
q4_eights:    times 16 db 8
q4_mask0f:    times 16 db 0x0F
q4k_hsel:     db 12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15
q4k_k0:       times 4 db 0x30, 0, 0, 0  ; positions of the bits 0..1 of their byte
q4k_k1:       times 4 db 0, 0x30, 0, 0  ; bits 2..3
q4k_k2:       times 4 db 0, 0, 0x30, 0  ; bits 4..5
q4k_k3:       times 4 db 0, 0, 0, 0x30  ; bits 6..7
%endif

section .bss
alignb 64
g_fp16_scales: resd 1
g_wtype:      resd 1                    ; 0 = Q8_0, 1 = Q4_0, 2 = Q4_K (job parameter)
g_q4_on:      resd 1                    ; the model has Q4 weights: write x sums
%if FAST_Q8
alignb 64
q8_xq:        resb Q8_MAX_K
alignb 64
q8_xa:        resb Q8_MAX_K
alignb 64
q8_xs:        resb (Q8_MAX_K / 32) * 4
alignb 64
q8_xc:        resb (Q8_MAX_K / 32) * 16  ; Q4: 8 * x sums per int32 lane
alignb 64
q8_xf:        resb (Q8_MAX_K / 32) * 4   ; Q4_K: scale * sum(x) per block
alignb 64
q8b_x:        resb Q8B_SET              ; slot sets of the batched prefill
q8b_x2:       resb Q8B_SET
g_mm_b:       resq 1
g_mm_m4:      resq 1
%endif
