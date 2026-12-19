// ============================================================================
// gxtile.s — the weight tiles of the GPU's expert kernels (shaders/KERNELS.md
// sections 2 and 3: G4K for Q4_K, G5K for Q5_K; G8 for IQ4_XS gate/up, the
// kernel mm_iq4_gu), made from the CPU's 4-row repack of a matrix
// (repack_q4k_4x4, repack_q5k_4x4, repack_iq4xs_4x4) by the GPU thread and
// its helpers (gpux.s). G4K and G5K checked against scripts/valhall_qk.py's
// gpu_tiles bit for bit, G8 against its gpu_tiles_iq4 and, on all of Qwen4's
// IQ4_XS experts, against a model of G8 (GPU-DESIGN.md).
// ============================================================================
        .include "constants.s"

        .text
        .global gx_tiles, gx_tiles8

// GX_ROW lo, hi, g, e: row r's 32 bytes of k-groups (lo: c[0..15], hi:
// c[16..31], c[4 kg + b] = byte b of the row's word of k-group kg) -> g: the
// row's 16 G4K bytes of sub-block e of the pair (e = 0: the low nibbles, 1:
// the high), byte 4 n + b = q[8 n + b] | q[8 n + 4 + b] << 4: the even 4-byte
// words of q (UZP1) with the odd ones above them (UZP2, SLI #4). Needs v8 =
// 0x0F; clobbers v4-v6.
        .macro  GX_ROW lo, hi, g, e
        .if \e == 0
        and     v4.16b, \lo\().16b, v8.16b
        and     v5.16b, \hi\().16b, v8.16b
        .else
        ushr    v4.16b, \lo\().16b, #4
        ushr    v5.16b, \hi\().16b, #4
        .endif
        uzp1    \g\().4s, v4.4s, v5.4s
        uzp2    v6.4s, v4.4s, v5.4s
        sli     \g\().16b, v6.16b, #4
        .endm

// GX_SUB e, s, m: sub-block e of the pair into the record at [x16] (lane's
// pieces at + 16 L): the codes of rows 0-1 and 2-3 for weights 0..15 (+0,
// +256) and 16..31 (+512, +768), Sj (q-register s, +1024), Mj (m, +1280); for
// G5K (x4 != 0) the fifth bits F (+1536) from v0 / v1 (parts 0 / 1 of the
// pair's fifth bits, bytes [row][b]): F's byte b of row r holds bits e, 2+e,
// 4+e, 6+e of part 0's byte, then those of part 1's (KERNELS.md section 3)
        .macro  GX_SUB e, s, m
        GX_ROW  v24, v28, v16, \e
        GX_ROW  v25, v29, v17, \e
        GX_ROW  v26, v30, v18, \e
        GX_ROW  v27, v31, v19, \e
        zip1    v4.2d, v16.2d, v17.2d
        zip1    v5.2d, v18.2d, v19.2d
        zip2    v6.2d, v16.2d, v17.2d
        zip2    v7.2d, v18.2d, v19.2d
        str     q4, [x16]
        str     q5, [x16, #256]
        str     q6, [x16, #512]
        str     q7, [x16, #768]
        str     \s, [x16, #1024]
        str     \m, [x16, #1280]
        cbz     x4, .Lgx_f\@
        .if \e == 0
        mov     v4.16b, v0.16b
        mov     v5.16b, v1.16b
        .else
        ushr    v4.16b, v0.16b, #1
        ushr    v5.16b, v1.16b, #1
        .endif
        and     v4.16b, v4.16b, v3.16b          // bits 0, 2, 4, 6
        and     v5.16b, v5.16b, v3.16b
        usra    v4.16b, v4.16b, #1              // into 0..3: (x | x >> 1) & 0x33,
        usra    v5.16b, v5.16b, #1              // then (x | x >> 2) & 0x0F (the
        and     v4.16b, v4.16b, v2.16b          // bits do not overlap, so + is |)
        and     v5.16b, v5.16b, v2.16b
        usra    v4.16b, v4.16b, #2
        usra    v5.16b, v5.16b, #2
        and     v4.16b, v4.16b, v8.16b
        and     v5.16b, v5.16b, v8.16b
        sli     v4.16b, v5.16b, #4
        str     q4, [x16, #1536]
.Lgx_f\@:
        add     x16, x16, x9
        .endm

// GX_PAIR sc, mn, lo: the next block pair of the group's super-block at
// [x0] (two sub-blocks): Sj, Mj of both (the CPU's Q4K_SM2: f32(sc) * d,
// f32(m) * dmin; lo = 1: bytes 0..7 of sc / mn, else 8..15), the 128 bytes of
// k-groups, for G5K its 32 bytes of fifth bits, then GX_SUB of both
        .macro  GX_PAIR sc, mn, lo
        .if \lo
        uxtl    v21.8h, \sc\().8b
        uxtl    v23.8h, \mn\().8b
        .else
        uxtl2   v21.8h, \sc\().16b
        uxtl2   v23.8h, \mn\().16b
        .endif
        uxtl    v20.4s, v21.4h
        uxtl2   v21.4s, v21.8h
        uxtl    v22.4s, v23.4h
        uxtl2   v23.4s, v23.8h
        ucvtf   v20.4s, v20.4s
        ucvtf   v21.4s, v21.4s
        ucvtf   v22.4s, v22.4s
        ucvtf   v23.4s, v23.4s
        fmul    v20.4s, v20.4s, v14.4s
        fmul    v21.4s, v21.4s, v14.4s
        fmul    v22.4s, v22.4s, v15.4s
        fmul    v23.4s, v23.4s, v15.4s
        ld4     {v24.4s, v25.4s, v26.4s, v27.4s}, [x0], #64     // rows' words of
        ld4     {v28.4s, v29.4s, v30.4s, v31.4s}, [x0], #64     // k-groups 0-3, 4-7
        cbz     x4, .Lgx_p\@
        ldp     q0, q1, [x0], #32                               // G5K: fifth bits
        movi    v2.16b, #0x33
        movi    v3.16b, #0x55
.Lgx_p\@:
        GX_SUB  0, q20, q22
        GX_SUB  1, q21, q23
        .endm

// void gx_tiles(const void *src x0, void *dst x1, uint64 M x2, uint64 K x3,
// uint64 g5k x4): the G4K (g5k = 0) or G5K tiles of a matrix of M rows (a
// multiple of 64) of K weights (a multiple of 256) from its CPU repack: per
// group of 4 rows and super-block, 64 bytes of rearranged headers, then 4
// block pairs of 128 bytes of k-groups (Q5_K: and 32 bytes of fifth bits).
// Tile T (rows 64 T .. 64 T + 63) is K / 32 records of 1536 bytes (G5K
// 1792), one per sub-block; group g is lane L = g % 16 of tile g / 16. The
// source is read once, in order. Leaf; clobbers x0-x17, v0-v31.
gx_tiles:
        mov     x9, #1536               // a record
        cbz     x4, .Lgt_rec
        mov     x9, #1792
.Lgt_rec:
        lsr     x10, x3, #5
        mul     x10, x10, x9            // a tile
        lsr     x11, x3, #8             // super-blocks
        lsr     x12, x2, #2             // groups
        movi    v8.16b, #0x0F
        movi    v9.16b, #0x3F
        mov     x13, #0                 // g
.Lgt_group:
        cmp     x13, x12
        b.hs    .Lgt_done
        lsr     x14, x13, #4
        madd    x14, x14, x10, x1       // its tile
        and     x15, x13, #15
        add     x14, x14, x15, lsl #4   // its lane's pieces
        mov     x15, #0                 // super-block
.Lgt_sb:
        cmp     x15, x11
        b.hs    .Lgt_next
        lsl     x16, x15, #3            // its first sub-block's record
        madd    x16, x16, x9, x14
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x0], #64     // Q4K_DECODE
        and     v10.16b, v0.16b, v9.16b         // sc, sub-blocks 0..3 [j][r]
        and     v11.16b, v1.16b, v9.16b         // 4..7
        ushr    v12.16b, v0.16b, #2             // m: high bits at 4..5,
        ushr    v13.16b, v1.16b, #2
        bit     v12.16b, v2.16b, v8.16b         // low bits from the low nibble
        sri     v13.16b, v2.16b, #4             // (j < 4), the high one (j >= 4)
        fcvtl   v14.4s, v3.4h                   // d of rows 0..3
        fcvtl2  v15.4s, v3.8h                   // dmin
        GX_PAIR v10, v12, 1                     // sub-blocks 0, 1
        GX_PAIR v10, v12, 0                     // 2, 3
        GX_PAIR v11, v13, 1                     // 4, 5
        GX_PAIR v11, v13, 0                     // 6, 7
        add     x15, x15, #1
        b       .Lgt_sb
.Lgt_next:
        add     x13, x13, #1
        b       .Lgt_group
.Lgt_done:
        ret

// ----------------------------------------------------------------------------
// G8 (IQ4_XS gate/up, mm_iq4_gu): the weights as int8, kv[q] of the IQ4_NL
// grid, so the kernel's IDPADD takes them as they are, and S_j per row and
// sub-block. A record of a sub-block is 9 chunks of 256 bytes, lane L's 16 at
// + 16 L of each: chunk 4 h + r the 16 int8 of row 4 L + r for k = 32 s + 16 h
// .. + 15 in k order, chunk 8 S_j of rows 4 L .. 4 L + 3 (the f32 bits of
// IQ4X_S2's fmul in matmuliq.s). 2304 bytes a record, 72 K a tile of 64 rows
// (9 bits a weight against the asm IQ4_XS rows' 4.5; shaders/KERNELS.md
// section 14).
// ----------------------------------------------------------------------------

// GX8_SUB e, s: sub-block e of the pair (0: the codes' low nibbles, 1: the
// high ones) into the record at [x16] (the lane's pieces at + 16 L): the
// values of rows 0..3, half 0 (v24-v27, as LD4 left them) at + 0 .. + 768,
// half 1 (v28-v31) at + 1024 .. + 1792, each a TBL of its 16 codes in kv; S_j
// (q-register s) at + 2048. Needs v8 = 0x0F, v9 = kv; clobbers v0-v7.
        .macro  GX8_SUB e, s
        .if \e == 0
        and     v0.16b, v24.16b, v8.16b
        and     v1.16b, v25.16b, v8.16b
        and     v2.16b, v26.16b, v8.16b
        and     v3.16b, v27.16b, v8.16b
        .else
        ushr    v0.16b, v24.16b, #4
        ushr    v1.16b, v25.16b, #4
        ushr    v2.16b, v26.16b, #4
        ushr    v3.16b, v27.16b, #4
        .endif
        tbl     v0.16b, {v9.16b}, v0.16b
        tbl     v1.16b, {v9.16b}, v1.16b
        tbl     v2.16b, {v9.16b}, v2.16b
        tbl     v3.16b, {v9.16b}, v3.16b
        .if \e == 0
        and     v4.16b, v28.16b, v8.16b
        and     v5.16b, v29.16b, v8.16b
        and     v6.16b, v30.16b, v8.16b
        and     v7.16b, v31.16b, v8.16b
        .else
        ushr    v4.16b, v28.16b, #4
        ushr    v5.16b, v29.16b, #4
        ushr    v6.16b, v30.16b, #4
        ushr    v7.16b, v31.16b, #4
        .endif
        str     q0, [x16]
        str     q1, [x16, #256]
        str     q2, [x16, #512]
        str     q3, [x16, #768]
        tbl     v4.16b, {v9.16b}, v4.16b
        tbl     v5.16b, {v9.16b}, v5.16b
        tbl     v6.16b, {v9.16b}, v6.16b
        tbl     v7.16b, {v9.16b}, v7.16b
        str     q4, [x16, #1024]
        str     q5, [x16, #1280]
        str     q6, [x16, #1536]
        str     q7, [x16, #1792]
        str     \s, [x16, #2048]
        add     x16, x16, x9
        .endm

// GX8_PAIR sc, lo: the next block pair of the group's super-block at [x0]
// (two sub-blocks): S_j of both as the CPU's IQ4X_S2 forms them (sxtl, scvtf
// of the signed scales sc_j, bytes [j][r]; lo = 1: bytes 0..7 of sc, else
// 8..15; fmul by d of rows 0..3 in v14), the 128 bytes of k-groups as rows
// (LD4: v24-v27 row 0..3's code bytes c[0..15], v28-v31 c[16..31], c[4 kg
// + b] = byte b of the row's word of k-group kg), then GX8_SUB of both
        .macro  GX8_PAIR sc, lo
        .if \lo
        sxtl    v21.8h, \sc\().8b
        .else
        sxtl2   v21.8h, \sc\().16b
        .endif
        ld4     {v24.4s, v25.4s, v26.4s, v27.4s}, [x0], #64     // rows' words of
        sxtl    v20.4s, v21.4h                                  // k-groups 0-3,
        sxtl2   v21.4s, v21.8h                                  // then 4-7
        ld4     {v28.4s, v29.4s, v30.4s, v31.4s}, [x0], #64
        scvtf   v20.4s, v20.4s
        scvtf   v21.4s, v21.4s
        fmul    v20.4s, v20.4s, v14.4s
        fmul    v21.4s, v21.4s, v14.4s
        GX8_SUB 0, q20
        GX8_SUB 1, q21
        .endm

// void gx_tiles8(const void *src x0, void *dst x1, uint64 M x2, uint64 K x3):
// the G8 tiles of an IQ4_XS matrix of M rows (a multiple of 64) of K weights
// (a multiple of 256) from its CPU repack (repack_iq4xs_4x4): per group of 4
// rows and super-block, 64 bytes of headers (sc_j of rows 0..3 as signed
// bytes [j][r], j < 4 then j >= 4; fp16 d of rows 0..3; zeros), then 4 block
// pairs of 128 bytes of k-groups (sub-block 2 p's codes the low nibbles of
// pair p, 2 p + 1's the high ones). Tile T (rows 64 T .. 64 T + 63) is K / 32
// records of 2304 bytes, one per sub-block; group g is lane L = g % 16 of
// tile g / 16. 576 bytes of source give 8 records' lane pieces, 1152 bytes.
// The 4 lanes 4 m .. 4 m + 3 fill the same 64-byte lines, so they go
// together: per super-block, groups 4 m .. 4 m + 3 in turn, each line written
// whole within 4.5 KiB of stores (a group alone writes 16 bytes of each of its
// tile's 9 K / 32 lines: 36 KiB at K = 2048, more than an A55's L1). The
// source is read once, in 4 streams. Leaf; clobbers x0-x17, v0-v31.
gx_tiles8:
        mov     x9, #2304               // a record
        lsr     x10, x3, #5
        mul     x10, x10, x9            // a tile
        lsr     x11, x3, #8             // super-blocks
        cbz     x11, .Lg8_done
        lsr     x12, x2, #2             // groups
        lsr     x17, x3, #1             // a group's source: 4 rows of K/2 +
        add     x17, x17, x3, lsr #4    // K/16 bytes
        lsl     x17, x17, #2
        movi    v8.16b, #0x0F
        ADR_L   x13, iq4_kv             // the IQ4_NL grid (matmuliq.s)
        ldr     q9, [x13]
        mov     x2, x0                  // the quad's source (group g's)
        mov     x13, #0                 // g, the quad's first group
.Lg8_quad:
        cmp     x13, x12
        b.hs    .Lg8_done
        lsr     x14, x13, #4
        madd    x14, x14, x10, x1       // its tile
        and     x15, x13, #15
        add     x5, x14, x15, lsl #4    // lane g % 16's pieces of the first
        mov     x4, #0                  // super-block's first record; that
        mov     x15, x11                // super-block's source offset
.Lg8_sb:
        mov     x3, #0                  // i: group g + i, lane g % 16 + i
.Lg8_lane:
        madd    x0, x3, x17, x2
        add     x0, x0, x4
        add     x16, x5, x3, lsl #4
        ld1     {v10.16b, v11.16b, v12.16b, v13.16b}, [x0], #64     // headers
        fcvtl   v14.4s, v12.4h                  // d of rows 0..3
        GX8_PAIR v10, 1                         // sub-blocks 0, 1
        GX8_PAIR v10, 0                         // 2, 3
        GX8_PAIR v11, 1                         // 4, 5
        GX8_PAIR v11, 0                         // 6, 7
        add     x3, x3, #1
        cmp     x3, #4
        b.lo    .Lg8_lane
        add     x4, x4, #576                    // the next super-block: its
        add     x5, x5, x9, lsl #3              // source, its 8 records
        subs    x15, x15, #1
        b.ne    .Lg8_sb
        add     x2, x2, x17, lsl #2             // the next 4 groups
        add     x13, x13, #4
        b       .Lg8_quad
.Lg8_done:
        ret
