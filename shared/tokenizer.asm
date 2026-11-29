; ============================================================================
; tokenizer.asm — Pure x86-64 BPE Encoder, UTF-8 Decoder & Qwen3 Chat Template
;
; Uses the pre-built Fibonacci-hashed open-addressing merge table directly
; from the mmap'd .asmbin file (zero heap allocations, zero libc). Added
; tokens and the pre-tokenizer split of tokenizer.json come before BPE, with
; the Unicode letter/number/whitespace classes of unicode_table.inc.
; ============================================================================

bits 64
default rel

%include "constants.inc"

section .rodata
%include "unicode_table.inc"            ; uc_ranges, nfc_ccc, nfc_decomp, nfc_comp

%define NFC_SEG     256                 ; code points of one starter + its marks
%define NFC_MAX_IN  131072              ; longest text NFC is applied to (an argv string)

extern g_ctx
extern sys_write_all
extern str_len

section .text

global tok_encode_bpe
global tok_build_chat_prompt
global tok_write_stdout
global tok_continue_prompt

; ----------------------------------------------------------------------------
; uint64 tok_encode_bpe(const uint8 *text, uint64 len, uint32 *out_toks, uint64 max_toks)
; rdi = text, rsi = len, rdx = out_toks, rcx = max_toks -> rax = n_tokens
; The pipeline of the model's tokenizer.json, as the Hugging Face tokenizer
; runs it: added tokens (special tokens, <think> and the like, "python" of
; LFM2) are taken from the text first, the longest one at the leftmost
; position; the text between them is cut into pre-tokenizer pieces
; (pretok_len) and every piece is BPE-encoded on its own. Encoding stops
; before a piece that does not fit. Not done: the NFC normalization of Qwen3,
; which leaves NFC text (nearly all text) unchanged.
; ----------------------------------------------------------------------------
tok_encode_bpe:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; [rsp] pos, [rsp+8] token, [rsp+16] bytes
    mov     rbx, rdi                    ; text
    mov     r12, rsi                    ; len
    mov     r13, rdx                    ; out
    mov     r14, rcx                    ; max
    xor     r15d, r15d                  ; tokens written
    xor     ebp, ebp                    ; start of the current plain segment
    call    added_first_bytes
    mov     qword [rsp], 0
.scan:
    mov     rax, [rsp]
    cmp     rax, r12
    jae     .tail
    movzx   ecx, byte [rbx + rax]
    lea     rdx, [rel tok_first]
    cmp     byte [rdx + rcx], 0         ; can an added token start with this byte?
    je      .next
    lea     rdi, [rbx + rax]
    mov     rsi, r12
    sub     rsi, rax
    call    added_match
    test    edx, edx
    jz      .next
    mov     [rsp + 8], eax
    mov     [rsp + 16], rdx
    lea     rdi, [rbx + rbp]            ; the plain text before it
    mov     rsi, [rsp]
    sub     rsi, rbp
    mov     rdx, r13
    mov     rcx, r15
    mov     r8, r14
    call    plain_encode
    mov     r15, rax
    test    edx, edx
    jnz     .done
    cmp     r15, r14
    jae     .done
    mov     eax, [rsp + 8]
    mov     [r13 + r15*4], eax
    inc     r15
    mov     rax, [rsp]
    add     rax, [rsp + 16]
    mov     [rsp], rax
    mov     rbp, rax
    jmp     .scan
.next:
    inc     qword [rsp]
    jmp     .scan
.tail:
    lea     rdi, [rbx + rbp]
    mov     rsi, r12
    sub     rsi, rbp
    mov     rdx, r13
    mov     rcx, r15
    mov     r8, r14
    call    plain_encode
    mov     r15, rax
.done:
    mov     rax, r15
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; (rax = tokens, edx = 1 if out is full) = plain_encode(rdi = text, rsi = len,
;     rdx = out_toks, rcx = tokens already in out, r8 = max_toks)
; Pre-tokenizer pieces of a text without added tokens, BPE per piece. For
; Qwen3, whose tokenizer.json normalizes with NFC, the text is normalized
; first (nfc_normalize); only bytes from 0xC3 on (U+00C0 and up) can change.
; ----------------------------------------------------------------------------
plain_encode:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     r15, r8
    cmp     dword [rel g_ctx + CTX_IS_LFM2], 0
    jne     .lp                         ; LFM2 has no normalizer
    cmp     r12, NFC_MAX_IN
    ja      .lp
    xor     eax, eax
.scan:
    cmp     rax, r12
    jae     .lp                         ; nothing NFC could change
    cmp     byte [rbx + rax], 0xC3
    jae     .nfc
    inc     rax
    jmp     .scan
.nfc:
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [rel nfc_buf]
    call    nfc_normalize
    lea     rbx, [rel nfc_buf]
    mov     r12, rax
.lp:
    test    r12, r12
    jz      .ok
    mov     rdi, rbx
    mov     rsi, r12
    call    pretok_len
    mov     rbp, rax
    lea     rcx, [r14 + rax]            ; a piece needs up to one ID per byte
    cmp     rcx, r15
    ja      .full
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [r13 + r14*4]
    call    bpe_piece
    add     r14, rax
    add     rbx, rbp
    sub     r12, rbp
    jmp     .lp
.ok:
    xor     edx, edx
    jmp     .ret
.full:
    mov     edx, 1
.ret:
    mov     rax, r14
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 nfc_normalize(const uint8 *in, uint64 len, uint8 *out) -> rax = bytes
; NFC of UTF-8 text as the normalizer of the Qwen3 tokenizer.json computes it
; (UAX #15 with the data of the tokenizers library, unicode_table.inc): every
; character is decomposed (Hangul algorithmically), the non-starters after a
; starter are kept in canonical order, and when the next starter comes they
; are composed with it, then that starter with the next one. A malformed byte
; ends the segment and is copied as it is. out needs 3 * len bytes. Runs of
; more than NFC_SEG - 1 non-starters are not reordered across that limit.
; State of the helpers: r13 = output position, r14 = code points in nfc_seg,
; r15 = nfc_seg (entries ccc << 24 | cp).
; ----------------------------------------------------------------------------
nfc_normalize:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi                    ; input position
    lea     r12, [rdi + rsi]            ; input end
    mov     r13, rdx
    mov     rbp, rdx                    ; output start
    xor     r14d, r14d
    lea     r15, [rel nfc_seg]
.lp:
    cmp     rbx, r12
    jae     .end
    mov     rdi, rbx
    mov     rsi, r12
    sub     rsi, rbx
    call    char_info                   ; eax = code point, edx = bytes
    cmp     eax, -1
    je      .raw
    add     rbx, rdx
    mov     edi, eax
    call    nfc_expand
    jmp     .lp
.raw:
    call    nfc_flush
    call    nfc_emit
    mov     al, [rbx]
    mov     [r13], al
    inc     r13
    inc     rbx
    jmp     .lp
.end:
    call    nfc_flush
    call    nfc_emit
    mov     rax, r13
    sub     rax, rbp
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; void nfc_expand(uint32 cp edi): its full canonical decomposition into nfc_feed
nfc_expand:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     eax, [rdi - 0xAC00]
    cmp     eax, 11172
    jae     .table
    xor     edx, edx                    ; Hangul syllable: L V [T]
    mov     ecx, 28
    div     ecx
    mov     r12d, edx                   ; T index
    xor     edx, edx
    mov     ecx, 21
    div     ecx
    mov     ebx, edx                    ; V index
    lea     edi, [rax + 0x1100]
    call    nfc_feed
    lea     edi, [rbx + 0x1161]
    call    nfc_feed
    test    r12d, r12d
    jz      .ret
    lea     edi, [r12 + 0x11A7]
    call    nfc_feed
    jmp     .ret
.table:
    mov     ebx, edi
    call    nfc_find
    test    rax, rax
    jz      .leaf
    mov     rbx, rax
    mov     rdi, rax
    shr     rdi, 18
    and     edi, 0x3FFFF
    call    nfc_expand
    mov     edi, ebx
    and     edi, 0x3FFFF
    test    edi, edi
    jz      .ret
    call    nfc_expand
    jmp     .ret
.leaf:
    mov     edi, ebx
    call    nfc_feed
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; void nfc_feed(uint32 cp edi): one code point of the decomposed stream
nfc_feed:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    call    nfc_class
    test    eax, eax
    jnz     .mark
    call    nfc_flush                   ; a starter: compose the segment first
    cmp     r14, 1
    jne     .new
    mov     edi, [r15]
    test    edi, 0xFF000000
    jnz     .new
    mov     esi, ebx                    ; then starter + starter (Hangul, some vowel signs)
    call    nfc_pair
    test    eax, eax
    jz      .new
    mov     [r15], eax
    jmp     .ret
.new:
    call    nfc_emit
    mov     [r15], ebx
    mov     r14d, 1
    jmp     .ret
.mark:
    mov     r12d, eax                   ; its class
    cmp     r14, NFC_SEG
    jb      .room
    call    nfc_flush                   ; overlong run of marks
    call    nfc_emit
.room:
    xor     ecx, ecx                    ; never before a starter in front
    test    r14, r14
    jz      .ins
    test    dword [r15], 0xFF000000
    jnz     .ins
    mov     ecx, 1
.ins:
    mov     rdx, r14                    ; stable insertion by class
.shift:
    cmp     rdx, rcx
    jbe     .put
    mov     eax, [r15 + rdx*4 - 4]
    mov     r8d, eax
    shr     r8d, 24
    cmp     r8d, r12d
    jbe     .put
    mov     [r15 + rdx*4], eax
    dec     rdx
    jmp     .shift
.put:
    shl     r12d, 24
    or      r12d, ebx
    mov     [r15 + rdx*4], r12d
    inc     r14
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; void nfc_flush(void): compose the starter of the segment with its marks; a
; mark is blocked when a mark kept before it has the same or a higher class
nfc_flush:
    test    r14, r14
    jz      .out
    test    dword [r15], 0xFF000000
    jnz     .out                        ; no starter in front
    push    rbx
    push    rbp
    push    r12
    sub     rsp, 16
    mov     ebx, [r15]                  ; the starter
    mov     r12d, 1                     ; entries kept
    mov     dword [rsp], 0              ; class of the last kept mark
    mov     ebp, 1
.lp:
    cmp     rbp, r14
    jae     .done
    mov     eax, [r15 + rbp*4]
    mov     [rsp + 4], eax
    cmp     r12d, 1
    je      .try
    shr     eax, 24
    cmp     [rsp], eax
    jae     .keep
.try:
    mov     edi, ebx
    mov     esi, [rsp + 4]
    and     esi, 0xFFFFFF
    call    nfc_pair
    test    eax, eax
    jz      .keep
    mov     ebx, eax
    inc     rbp
    jmp     .lp
.keep:
    mov     eax, [rsp + 4]
    mov     [r15 + r12*4], eax
    inc     r12d
    shr     eax, 24
    mov     [rsp], eax
    inc     rbp
    jmp     .lp
.done:
    mov     [r15], ebx
    mov     r14d, r12d
    add     rsp, 16
    pop     r12
    pop     rbp
    pop     rbx
.out:
    ret

; void nfc_emit(void): the segment as UTF-8 at r13, then empty
nfc_emit:
    xor     ecx, ecx
.lp:
    cmp     rcx, r14
    jae     .done
    mov     eax, [r15 + rcx*4]
    and     eax, 0xFFFFFF
    cmp     eax, 0x80
    jae     .two
    mov     [r13], al
    inc     r13
    jmp     .next
.two:
    cmp     eax, 0x800
    jae     .three
    mov     edx, eax
    shr     edx, 6
    or      edx, 0xC0
    mov     [r13], dl
    and     eax, 0x3F
    or      eax, 0x80
    mov     [r13 + 1], al
    add     r13, 2
    jmp     .next
.three:
    cmp     eax, 0x10000
    jae     .four
    mov     edx, eax
    shr     edx, 12
    or      edx, 0xE0
    mov     [r13], dl
    mov     edx, eax
    shr     edx, 6
    and     edx, 0x3F
    or      edx, 0x80
    mov     [r13 + 1], dl
    and     eax, 0x3F
    or      eax, 0x80
    mov     [r13 + 2], al
    add     r13, 3
    jmp     .next
.four:
    mov     edx, eax
    shr     edx, 18
    or      edx, 0xF0
    mov     [r13], dl
    mov     edx, eax
    shr     edx, 12
    and     edx, 0x3F
    or      edx, 0x80
    mov     [r13 + 1], dl
    mov     edx, eax
    shr     edx, 6
    and     edx, 0x3F
    or      edx, 0x80
    mov     [r13 + 2], dl
    and     eax, 0x3F
    or      eax, 0x80
    mov     [r13 + 3], al
    add     r13, 4
.next:
    inc     rcx
    jmp     .lp
.done:
    xor     r14d, r14d
    ret

; uint32 nfc_class(uint32 cp edi) -> eax = canonical combining class
; (as the tokenizers library has it); clobbers ecx, edx, r8-r10
nfc_class:
    xor     eax, eax
    cmp     edi, 0x300
    jb      .ret
    cmp     edi, 0x3FFFF
    ja      .ret
    lea     r8, [rel nfc_ccc]
    mov     ecx, [r8]
    shr     ecx, 14
    cmp     edi, ecx
    jb      .ret
    xor     r9d, r9d                    ; the last run with first <= cp is in [lo, hi)
    mov     r10d, NFC_N_CCC
.bs:
    lea     ecx, [r9 + 1]
    cmp     ecx, r10d
    jae     .found
    lea     ecx, [r9 + r10]
    shr     ecx, 1
    mov     edx, [r8 + rcx*4]
    shr     edx, 14
    cmp     edx, edi
    ja      .hi
    mov     r9d, ecx
    jmp     .bs
.hi:
    mov     r10d, ecx
    jmp     .bs
.found:
    mov     ecx, [r8 + r9*4]
    mov     edx, ecx
    shr     edx, 14
    mov     r10d, edi
    sub     r10d, edx                   ; cp - first
    mov     edx, ecx
    shr     edx, 8
    and     edx, 0x3F                   ; count - 1
    cmp     r10d, edx
    ja      .ret
    movzx   eax, cl
.ret:
    ret

; uint64 nfc_find(uint32 cp edi) -> rax = its nfc_decomp entry, or 0
nfc_find:
    xor     eax, eax
    cmp     edi, 0xC0
    jb      .ret
    cmp     edi, 0x3FFFF
    ja      .ret
    lea     r8, [rel nfc_decomp]
    xor     r9d, r9d
    mov     r10d, NFC_N_DECOMP
.bs:
    cmp     r9d, r10d
    jae     .ret
    lea     ecx, [r9 + r10]
    shr     ecx, 1
    mov     rdx, [r8 + rcx*8]
    shr     rdx, 36
    cmp     edx, edi
    je      .hit
    jb      .lo
    mov     r10d, ecx
    jmp     .bs
.lo:
    lea     r9d, [rcx + 1]
    jmp     .bs
.hit:
    mov     rax, [r8 + rcx*8]
.ret:
    ret

; uint32 nfc_pair(uint32 a edi, uint32 b esi) -> eax = primary composite, or 0
nfc_pair:
    lea     eax, [rdi - 0x1100]         ; Hangul L + V
    cmp     eax, 19
    jae     .lvt
    lea     ecx, [rsi - 0x1161]
    cmp     ecx, 21
    jae     .none
    imul    eax, eax, 21 * 28
    imul    ecx, ecx, 28
    lea     eax, [rax + rcx + 0xAC00]
    ret
.lvt:
    lea     eax, [rdi - 0xAC00]         ; Hangul LV + T
    cmp     eax, 11172
    jae     .table
    xor     edx, edx
    mov     ecx, 28
    div     ecx
    test    edx, edx
    jnz     .none
    lea     ecx, [rsi - 0x11A8]
    cmp     ecx, 27
    jae     .none
    lea     eax, [rdi + rcx + 1]
    ret
.table:
    mov     r11d, edi
    shl     r11, 18
    or      r11, rsi                    ; key a << 18 | b
    lea     r8, [rel nfc_comp]
    lea     r9, [rel nfc_decomp]
    xor     ecx, ecx                    ; [lo, hi)
    mov     r10d, NFC_N_COMP
.bs:
    cmp     ecx, r10d
    jae     .none
    lea     edx, [rcx + r10]
    shr     edx, 1
    movzx   eax, word [r8 + rdx*2]
    mov     rax, [r9 + rax*8]
    mov     rdi, rax
    shl     rdi, 28
    shr     rdi, 28                     ; first << 18 | second of the entry
    cmp     rdi, r11
    je      .hit
    jb      .lo
    mov     r10d, edx
    jmp     .bs
.lo:
    lea     ecx, [rdx + 1]
    jmp     .bs
.hit:
    shr     rax, 36
    ret
.none:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; uint64 pretok_len(const uint8 *p, uint64 rem) -> rax = bytes of the next
; piece (rem >= 1) under the pre-tokenizer pattern of Qwen3 and LFM2:
;   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,D} |
;    ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
; D = 1 for Qwen3 and 3 for LFM2. The first alternative that matches wins and
; each one is greedy, so one forward pass decides it without a regex engine.
; The case-insensitive letters are the ASCII ones plus the long s (U+017F),
; as in the Hugging Face tokenizers library.
; ----------------------------------------------------------------------------
pretok_len:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    ; contractions
    cmp     byte [rbx], 0x27
    jne     .info0
    cmp     r12, 1
    jbe     .info0
    movzx   eax, byte [rbx + 1]
    or      eax, 0x20
    mov     r13d, 2
    cmp     eax, 's'
    je      .ret13
    cmp     eax, 't'
    je      .ret13
    cmp     eax, 'm'
    je      .ret13
    cmp     eax, 'd'
    je      .ret13
    cmp     r12, 2
    jbe     .info0
    mov     r13d, 3
    movzx   ecx, byte [rbx + 2]
    cmp     byte [rbx + 1], 0xC5        ; U+017F = C5 BF
    jne     .ap2
    cmp     ecx, 0xBF
    je      .ret13
.ap2:
    or      ecx, 0x20
    cmp     eax, 'l'
    jne     .ap3
    cmp     ecx, 'l'
    je      .ret13
.ap3:
    cmp     ecx, 'e'
    jne     .info0
    cmp     eax, 'r'
    je      .ret13
    cmp     eax, 'v'
    je      .ret13
.info0:
    mov     rdi, rbx
    mov     rsi, r12
    call    char_info
    mov     r13d, eax                   ; first code point
    mov     r14, rdx                    ; its bytes
    mov     r15d, ecx                   ; its class
    ; letters, optionally after one character that is no CR/LF/letter/number
    cmp     r15d, 1
    je      .letters
    cmp     r15d, 2
    je      .digits
    cmp     r13d, 10
    je      .punct
    cmp     r13d, 13
    je      .punct
    cmp     r12, r14
    jbe     .punct
    lea     rdi, [rbx + r14]
    mov     rsi, r12
    sub     rsi, r14
    call    char_info
    cmp     ecx, 1
    jne     .punct
.letters:
    lea     rdi, [rbx + r14]
    mov     rsi, r12
    sub     rsi, r14
    mov     edx, 1
    mov     ecx, -1
    call    class_run
    add     rax, r14
    jmp     .ret
.digits:
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, 2
    mov     ecx, 1
    mov     eax, 3
    cmp     dword [rel g_ctx + CTX_IS_LFM2], 0
    cmovne  ecx, eax
    call    class_run
    jmp     .ret
.punct:
    ; an optional space, other characters, then CR/LF
    xor     ebp, ebp
    test    r15d, r15d
    jz      .punct_run
    cmp     r13d, 0x20
    jne     .space
    cmp     r12, 1
    jbe     .space
    lea     rdi, [rbx + 1]
    lea     rsi, [r12 - 1]
    call    char_info
    test    ecx, ecx
    jnz     .space
    mov     ebp, 1
.punct_run:
    lea     rdi, [rbx + rbp]
    mov     rsi, r12
    sub     rsi, rbp
    xor     edx, edx
    mov     ecx, -1
    call    class_run
    add     rax, rbp
.punct_nl:
    cmp     rax, r12
    jae     .ret
    movzx   ecx, byte [rbx + rax]
    cmp     ecx, 10
    je      .punct_nl1
    cmp     ecx, 13
    jne     .ret
.punct_nl1:
    inc     rax
    jmp     .punct_nl
.space:
    ; whitespace: up to its last CR/LF if it has one; else all of it at the
    ; end of the text or when it is one character; else all but the last
    xor     r14d, r14d                  ; bytes scanned
    xor     r15d, r15d                  ; end of the last CR/LF
    xor     r13d, r13d                  ; characters
.space_lp:
    cmp     r14, r12
    jae     .space_end
    lea     rdi, [rbx + r14]
    mov     rsi, r12
    sub     rsi, r14
    call    char_info
    cmp     ecx, 3
    jne     .space_end
    inc     r13d
    mov     ebp, edx                    ; bytes of the last one
    add     r14, rdx
    cmp     eax, 10
    je      .space_nl
    cmp     eax, 13
    jne     .space_lp
.space_nl:
    mov     r15, r14
    jmp     .space_lp
.space_end:
    mov     rax, r15
    test    r15, r15
    jnz     .ret
    mov     rax, r14
    cmp     r14, r12
    jae     .ret
    cmp     r13d, 1
    jbe     .ret
    sub     rax, rbp
    jmp     .ret
.ret13:
    mov     eax, r13d
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 class_run(const uint8 *p, uint64 rem, uint32 class edx, uint32 max ecx)
; -> rax = bytes of the longest prefix of at most ecx characters of that class
; ----------------------------------------------------------------------------
class_run:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, edx
    mov     r15d, ecx
    xor     r14d, r14d
.lp:
    test    r15d, r15d
    jz      .done
    cmp     r14, r12
    jae     .done
    lea     rdi, [rbx + r14]
    mov     rsi, r12
    sub     rsi, r14
    call    char_info
    cmp     ecx, r13d
    jne     .done
    add     r14, rdx
    dec     r15d
    jmp     .lp
.done:
    mov     rax, r14
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; (eax = code point, edx = bytes, ecx = class) = char_info(rdi = p, rsi = rem >= 1)
; UTF-8 decoding; a malformed or cut sequence is one byte of class 0. Class
; from uc_ranges (binary search): 0 other, 1 letter, 2 number, 3 whitespace.
; Clobbers r8-r11.
; ----------------------------------------------------------------------------
char_info:
    movzx   eax, byte [rdi]
    mov     edx, 1
    cmp     eax, 0x80
    jb      .class
    cmp     eax, 0xC2
    jb      .bad
    mov     ecx, 1
    and     eax, 0x1F
    cmp     byte [rdi], 0xE0
    jb      .cont
    mov     ecx, 2
    and     eax, 0x0F
    cmp     byte [rdi], 0xF0
    jb      .cont
    mov     ecx, 3
    and     eax, 0x07
    cmp     byte [rdi], 0xF5
    jae     .bad
.cont:
    cmp     rsi, rcx
    jbe     .bad
.cont_lp:
    movzx   r8d, byte [rdi + rdx]
    mov     r9d, r8d
    and     r9d, 0xC0
    cmp     r9d, 0x80
    jne     .bad
    shl     eax, 6
    and     r8d, 0x3F
    or      eax, r8d
    inc     edx
    dec     ecx
    jnz     .cont_lp
.class:
    xor     ecx, ecx
    cmp     eax, 0x3FFFF
    ja      .ret
    lea     r8, [rel uc_ranges]
    mov     r9d, [r8]
    shr     r9d, 14
    cmp     eax, r9d
    jb      .ret
    xor     r10d, r10d                  ; last entry with first <= cp is in [lo, hi)
    mov     r11d, UC_N_RANGES
.bs:
    lea     r9d, [r10 + 1]
    cmp     r9d, r11d
    jae     .found
    lea     r9d, [r10 + r11]
    shr     r9d, 1
    mov     ecx, [r8 + r9*4]
    shr     ecx, 14
    cmp     ecx, eax
    ja      .bs_hi
    mov     r10d, r9d
    jmp     .bs
.bs_hi:
    mov     r11d, r9d
    jmp     .bs
.found:
    mov     ecx, [r8 + r10*4]
    mov     r9d, ecx
    shr     r9d, 14
    mov     r11d, eax
    sub     r11d, r9d                   ; cp - first
    mov     r9d, ecx
    shr     r9d, 2
    and     r9d, 0xFFF                  ; count - 1
    and     ecx, 3
    cmp     r11d, r9d
    jbe     .ret
    xor     ecx, ecx
.ret:
    ret
.bad:
    mov     eax, -1
    mov     edx, 1
    xor     ecx, ecx
    ret

; ----------------------------------------------------------------------------
; (r8 = first/last ID pairs, r9 = pair count) of the added tokens of the model
; (special tokens and the other added_tokens of tokenizer.json; checked by the
; exporters)
; ----------------------------------------------------------------------------
added_ranges:
    lea     r8, [rel added_qwen3]
    mov     r9d, 1
    cmp     dword [rel g_ctx + CTX_IS_LFM2], 0
    je      .ret
    lea     r8, [rel added_lfm2]
    mov     r9d, 5
.ret:
    ret

; void added_first_bytes(void) — tok_first[b] = 1 if an added token starts with b
added_first_bytes:
    lea     rdi, [rel tok_first]
    xor     eax, eax
    mov     ecx, 32
    rep stosq
    call    added_ranges
    lea     r10, [rel g_ctx]
    mov     r11, [r10 + CTX_TOK_BYTES_PTR]
    mov     r10, [r10 + CTX_TOK_OFFS_PTR]
    lea     rdi, [rel tok_first]
.pair:
    test    r9d, r9d
    jz      .ret
    mov     ecx, [r8]
.id:
    cmp     ecx, [r8 + 4]
    ja      .pair_next
    mov     eax, [r10 + rcx*4]
    cmp     eax, [r10 + rcx*4 + 4]
    jae     .id_next
    movzx   eax, byte [r11 + rax]
    mov     byte [rdi + rax], 1
.id_next:
    inc     ecx
    jmp     .id
.pair_next:
    add     r8, 8
    dec     r9d
    jmp     .pair
.ret:
    ret

; ----------------------------------------------------------------------------
; (eax = token, edx = bytes, 0 if none) = added_match(rdi = p, rsi = rem):
; the longest added token whose text starts at p
; ----------------------------------------------------------------------------
added_match:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, rsi
    xor     r13d, r13d                  ; best bytes
    xor     r14d, r14d                  ; best token
    call    added_ranges
    lea     r10, [rel g_ctx]
    mov     r11, [r10 + CTX_TOK_BYTES_PTR]
    mov     r10, [r10 + CTX_TOK_OFFS_PTR]
.pair:
    test    r9d, r9d
    jz      .done
    mov     ecx, [r8]
    mov     r15d, [r8 + 4]
.id:
    cmp     ecx, r15d
    ja      .pair_next
    mov     eax, [r10 + rcx*4]
    mov     edx, [r10 + rcx*4 + 4]
    sub     edx, eax                    ; length of its text
    jz      .id_next
    cmp     rdx, r12
    ja      .id_next
    cmp     edx, r13d
    jbe     .id_next
    lea     rsi, [r11 + rax]
    xor     ebp, ebp
.cmp:
    movzx   eax, byte [rsi + rbp]
    cmp     al, [rbx + rbp]
    jne     .id_next
    inc     ebp
    cmp     ebp, edx
    jb      .cmp
    mov     r13d, edx
    mov     r14d, ecx
.id_next:
    inc     ecx
    jmp     .id
.pair_next:
    add     r8, 8
    dec     r9d
    jmp     .pair
.done:
    mov     eax, r14d
    mov     edx, r13d
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 bpe_piece(const uint8 *piece, uint64 len, uint32 *out_toks)
; rdi = piece, rsi = len, rdx = out_toks (room for len IDs) -> rax = n_tokens
; Byte -> base token, then repeatedly the lowest-rank merge (the first pair on
; equal ranks), as the Hugging Face BPE model does within one piece.
; ----------------------------------------------------------------------------
bpe_piece:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    test    rsi, rsi
    jz      .ret_zero

    lea     r12, [rel g_ctx]
    mov     r8,  [r12 + CTX_B2T_PTR]    ; uint32 byte_to_tok[256]
    mov     r13, [r12 + CTX_HT_PTR]     ; MergeEntry[524288]
    mov     r14, [r12 + CTX_HT_MASK]    ; 524287
    mov     r15, rdx                    ; out_toks
    mov     rbx, rsi                    ; n = len

    ; Step 1: map each raw UTF-8 byte -> single-byte base token ID
    xor     eax, eax
.map_lp:
    cmp     rax, rbx
    jae     .bpe_loop
    movzx   ecx, byte [rdi + rax]
    mov     ecx, [r8 + rcx*4]
    mov     [r15 + rax*4], ecx
    inc     rax
    jmp     .map_lp

    ; Step 2: Greedy lowest-rank BPE merge loop
.bpe_loop:
    cmp     rbx, 2
    jb      .done

    mov     ebp, HT_EMPTY_RANK          ; best_rank = 0xFFFFFFFF
    mov     r9, -1                      ; best_idx = -1
    xor     r10d, r10d                  ; best_merged = 0

    lea     r11, [rbx - 1]              ; limit = n - 1
    xor     ecx, ecx                    ; i = 0
    mov     rsi, FIB_MULT_64            ; Fibonacci multiplier
.scan_lp:
    cmp     rcx, r11
    jae     .scan_done

    ; key = ((uint64)toks[i] << 32) | toks[i + 1]
    mov     eax, [r15 + rcx*4]
    shl     rax, 32
    mov     edx, [r15 + rcx*4 + 4]
    or      rax, rdx                    ; rax = key

    ; slot = (key * FIB_MULT_64) >> 45
    mov     rdx, rax
    imul    rdx, rsi
    shr     rdx, HT_SHIFT

.probe_lp:
    mov     rdi, rdx
    shl     rdi, 4                      ; slot * 16 bytes
    mov     r8d, [r13 + rdi + HT_RANK]
    cmp     r8d, HT_EMPTY_RANK
    je      .scan_next                  ; empty slot -> pair not in merge table
    cmp     [r13 + rdi + HT_KEY], rax
    je      .found_pair
    inc     rdx
    and     rdx, r14                    ; (slot + 1) & ht_mask
    jmp     .probe_lp

.found_pair:
    cmp     r8d, ebp                    ; rank < best_rank?
    jae     .scan_next
    mov     ebp, r8d
    mov     r9, rcx
    mov     r10d, [r13 + rdi + HT_MERGED]

.scan_next:
    inc     rcx
    jmp     .scan_lp

.scan_done:
    cmp     r9, 0
    jl      .done                       ; no mergeable pair found!

    ; Apply best merge: toks[best_idx] = best_merged, shift tail left by 1
    mov     [r15 + r9*4], r10d
    lea     rcx, [r9 + 1]
    lea     rdx, [rbx - 1]
.shift_lp:
    cmp     rcx, rdx
    jae     .shift_done
    mov     eax, [r15 + rcx*4 + 4]
    mov     [r15 + rcx*4], eax
    inc     rcx
    jmp     .shift_lp
.shift_done:
    dec     rbx
    jmp     .bpe_loop

.ret_zero:
    xor     eax, eax
    jmp     .exit
.done:
    mov     rax, rbx
.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
;                              uint64 max_toks, int raw_mode, int think_mode)
; rdi = prompt, rsi = out_toks, rdx = max_toks, rcx = raw_mode, r8 = think_mode
; Returns total number of tokens written to out_toks.
; ----------------------------------------------------------------------------
tok_build_chat_prompt:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes -> 16B aligned

    mov     r12, rdi                    ; prompt
    mov     r13, rsi                    ; out_toks
    mov     r14, rdx                    ; max_toks
    mov     r15, rcx                    ; raw_mode
    mov     rbx, r8                     ; think_mode

    mov     rdi, r12
    call    str_len                     ; rax = prompt byte length

    cmp     dword [rel g_ctx + CTX_IS_LFM2], 0
    jne     .liquid
    test    r15, r15
    jz      .chat_mode

    ; Raw mode: encode prompt directly without chat tags
    mov     rdi, r12
    mov     rsi, rax
    mov     rdx, r13
    mov     rcx, r14
    call    tok_encode_bpe
    jmp     .done

.chat_mode:
    ; Prefix: <|im_start|> user \n  (3 tokens)
    mov     dword [r13 + 0], TOK_IM_START
    mov     dword [r13 + 4], TOK_USER
    mov     dword [r13 + 8], TOK_NL

    ; Encode user message into out_toks + 3
    mov     rdi, r12
    mov     rsi, rax
    lea     rdx, [r13 + 12]
    lea     rcx, [r14 - 16]
    call    tok_encode_bpe
    lea     rcx, [rax + 3]              ; current count

    ; Suffix: <|im_end|> \n <|im_start|> assistant \n (5 tokens)
    mov     dword [r13 + rcx*4 + 0],  TOK_IM_END
    mov     dword [r13 + rcx*4 + 4],  TOK_NL
    mov     dword [r13 + rcx*4 + 8],  TOK_IM_START
    mov     dword [r13 + rcx*4 + 12], TOK_ASSISTANT
    mov     dword [r13 + rcx*4 + 16], TOK_NL
    add     rcx, 5

    ; If think_mode == 0, append empty think block: <think>\n\n</think>\n\n (4 tokens)
    test    rbx, rbx
    jnz     .ret_cnt
    mov     dword [r13 + rcx*4 + 0],  TOK_THINK_START
    mov     dword [r13 + rcx*4 + 4],  TOK_NL2
    mov     dword [r13 + rcx*4 + 8],  TOK_THINK_END
    mov     dword [r13 + rcx*4 + 12], TOK_NL2
    add     rcx, 4

.ret_cnt:
    mov     rax, rcx
    jmp     .done
.liquid:
    ; The pinned template begins with BOS. For continued conversations
    ; tok_continue_prompt removes the extra BOS after any context reset decision.
    cmp     r14, 9
    jb      .empty
    mov     dword [r13], LFM_BOS
    mov     rsi, rax
    mov     rdi, r12
    test    r15, r15
    jz      .liquid_chat
    lea     rdx, [r13+4]
    lea     rcx, [r14-1]
    call    tok_encode_bpe
    inc     rax
    jmp     .done
.liquid_chat:
    mov     dword [r13+4], LFM_IM_START
    mov     dword [r13+8], LFM_USER
    mov     dword [r13+12], LFM_NL
    lea     rdx, [r13+16]
    lea     rcx, [r14-9]
    call    tok_encode_bpe
    lea     rdx, [r13+rax*4+16]
    mov     dword [rdx], LFM_IM_END
    mov     dword [rdx+4], LFM_NL
    mov     dword [rdx+8], LFM_IM_START
    mov     dword [rdx+12], LFM_ASSISTANT
    mov     dword [rdx+16], LFM_NL
    add     rax, 9
    jmp     .done
.empty:
    xor     ecx, ecx
    mov     rax, rcx
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 tok_continue_prompt(uint32 *prompt, uint64 n, uint64 current_pos).
; Only LFM2 wraps fresh prompts in a BOS. Shift overlapping IDs toward start.
tok_continue_prompt:
    mov     rax, rsi
    test    rdx, rdx
    jz      .done
    test    rax, rax
    jz      .done
    cmp     dword [rel g_ctx + CTX_IS_LFM2], 0
    je      .done
    dec     rax
    mov     rcx, rax
    lea     rsi, [rdi+4]
    rep movsd
.done:
    ret

; void tok_write_stdout(uint32 token_id)
; rdi = token_id -> writes raw UTF-8 token bytes directly to stdout (fd=1).
; ----------------------------------------------------------------------------
tok_write_stdout:
    lea     rax, [rel g_ctx]
    cmp     rdi, [rax + CTX_VOCAB_SIZE]
    jae     .ret
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rdi*4]          ; start offset
    mov     r8d, [rcx + rdi*4 + 4]      ; end offset
    sub     r8, rdx                     ; byte length
    jz      .ret
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, rdx                    ; buf ptr
    mov     edi, 1                      ; stdout
    mov     rdx, r8                     ; len
    jmp     sys_write_all               ; tail call!
.ret:
    ret

section .rodata
align 4
added_qwen3:    dd 151643, 151668       ; <|endoftext|> .. </think>
added_lfm2:     dd 0, 13, 16, 500, 64011, 64011, 64014, 64014, 64394, 64399

section .bss
tok_first:      resb 256
alignb 4
nfc_seg:        resd NFC_SEG
nfc_buf:        resb 3 * NFC_MAX_IN
