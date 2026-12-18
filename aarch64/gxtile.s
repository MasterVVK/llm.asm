// ============================================================================
// gxtile.s — the weight tiles of the GPU's expert kernels (shaders/KERNELS.md
// sections 2 and 3: G4K for Q4_K, G5K for Q5_K), made from the CPU's 4-row
// repack of a matrix (repack_q4k_4x4, repack_q5k_4x4) by the GPU thread
// (gpux.s). Checked against scripts/valhall_qk.py's gpu_tiles bit for bit.
// ============================================================================
        .include "constants.s"

        .text
        .global gx_tiles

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
