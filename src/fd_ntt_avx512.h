#ifndef HEADER_FD_NTT_AVX512_H
#define HEADER_FD_NTT_AVX512_H

#include <immintrin.h>
#include <stdint.h>
#include "fd_mldsa44_params.h"

/* 16-lane AVX-512 signed Montgomery multiplication: a * b * 2^{-32} mod q */
static inline __m512i
fd_fqmul_avx512( __m512i a, __m512i b ) {
  const __m512i v_q    = _mm512_set1_epi32( FD_MLDSA44_Q );
  const __m512i v_qinv = _mm512_set1_epi32( FD_MLDSA44_QINV );

  /* Even lanes (0, 2, 4, 6, 8, 10, 12, 14) */
  __m512i prod_e = _mm512_mul_epi32( a, b );
  __m512i t_e    = _mm512_mul_epi32( prod_e, v_qinv );
  __m512i tq_e   = _mm512_mul_epi32( t_e, v_q );
  __m512i res_e  = _mm512_sub_epi64( prod_e, tq_e );

  /* Odd lanes (1, 3, 5, 7, 9, 11, 13, 15) */
  __m512i a_o    = _mm512_srli_epi64( a, 32 );
  __m512i b_o    = _mm512_srli_epi64( b, 32 );
  __m512i prod_o = _mm512_mul_epi32( a_o, b_o );
  __m512i t_o    = _mm512_mul_epi32( prod_o, v_qinv );
  __m512i tq_o   = _mm512_mul_epi32( t_o, v_q );
  __m512i res_o  = _mm512_sub_epi64( prod_o, tq_o );

  /* High 32 bits of res_e shift to even slots; high 32 bits of res_o already sit in odd slots */
  return _mm512_mask_blend_epi32( 0xAAAA, _mm512_srli_epi64( res_e, 32 ), res_o );
}

/* 16-lane AVX-512 Barrett reduction: reduces int32 to [-q/2, q/2] */
static inline __m512i
fd_reduce32_avx512( __m512i a ) {
  const __m512i v_q    = _mm512_set1_epi32( FD_MLDSA44_Q );
  const __m512i v_half = _mm512_set1_epi32( 1 << 22 );
  __m512i t = _mm512_srai_epi32( _mm512_add_epi32( a, v_half ), 23 );
  return _mm512_sub_epi32( a, _mm512_mullo_epi32( t, v_q ) );
}

/* 16-lane AVX-512 conditional add q: maps [-q, q-1] -> [0, q-1] */
static inline __m512i
fd_caddq_avx512( __m512i a ) {
  const __m512i v_q = _mm512_set1_epi32( FD_MLDSA44_Q );
  __m512i mask = _mm512_srai_epi32( a, 31 );
  return _mm512_add_epi32( a, _mm512_and_si512( mask, v_q ) );
}

/* Forward Cooley-Tukey NTT in-place on 256 int32 coefficients (all 16 ZMM regs, zero lazy-red overflows) */
static void
fd_mldsa44_ntt_avx512( int32_t a[256] ) {
  __m512i r[16];
  for( int i = 0; i < 16; i++ ) r[i] = _mm512_loadu_si512( &a[16 * i] );

  /* Layer 0: len = 128 (1 zeta) */
  {
    __m512i z = _mm512_set1_epi32( fd_mldsa44_zetas[1] );
    for( int j = 0; j < 8; j++ ) {
      __m512i t = fd_fqmul_avx512( z, r[j + 8] );
      r[j + 8]  = _mm512_sub_epi32( r[j], t );
      r[j]      = _mm512_add_epi32( r[j], t );
    }
  }

  /* Layer 1: len = 64 (2 zetas) */
  for( int g = 0; g < 2; g++ ) {
    __m512i z = _mm512_set1_epi32( fd_mldsa44_zetas[2 + g] );
    int base = g * 8;
    for( int j = 0; j < 4; j++ ) {
      __m512i t      = fd_fqmul_avx512( z, r[base + j + 4] );
      r[base + j + 4] = _mm512_sub_epi32( r[base + j], t );
      r[base + j]     = _mm512_add_epi32( r[base + j], t );
    }
  }

  /* Layer 2: len = 32 (4 zetas) */
  for( int g = 0; g < 4; g++ ) {
    __m512i z = _mm512_set1_epi32( fd_mldsa44_zetas[4 + g] );
    int base = g * 4;
    for( int j = 0; j < 2; j++ ) {
      __m512i t      = fd_fqmul_avx512( z, r[base + j + 2] );
      r[base + j + 2] = _mm512_sub_epi32( r[base + j], t );
      r[base + j]     = _mm512_add_epi32( r[base + j], t );
    }
  }

  /* Layer 3: len = 16 (8 zetas) */
  for( int g = 0; g < 8; g++ ) {
    __m512i z = _mm512_set1_epi32( fd_mldsa44_zetas[8 + g] );
    int base = g * 2;
    __m512i t      = fd_fqmul_avx512( z, r[base + 1] );
    r[base + 1]    = _mm512_sub_epi32( r[base], t );
    r[base]        = _mm512_add_epi32( r[base], t );
  }

  /* Layer 4: len = 8 (16 zetas, paired across r[2k], r[2k+1]) */
  for( int k = 0; k < 8; k++ ) {
    __m512i v0 = r[2 * k];
    __m512i v1 = r[2 * k + 1];
    __m512i av = _mm512_shuffle_i64x2( v0, v1, 0x44 );
    __m512i bv = _mm512_shuffle_i64x2( v0, v1, 0xEE );
    __m512i zv = _mm512_mask_blend_epi32( 0xFF00,
                   _mm512_set1_epi32( fd_mldsa44_zetas[16 + 2 * k] ),
                   _mm512_set1_epi32( fd_mldsa44_zetas[16 + 2 * k + 1] ) );
    __m512i t  = fd_fqmul_avx512( zv, bv );
    __m512i lo = _mm512_add_epi32( av, t );
    __m512i hi = _mm512_sub_epi32( av, t );
    r[2 * k]     = _mm512_shuffle_i64x2( lo, hi, 0x44 );
    r[2 * k + 1] = _mm512_shuffle_i64x2( lo, hi, 0xEE );
  }

  /* Layer 5: len = 4 (32 zetas) */
  {
    const __m512i idx_unp0 = _mm512_setr_epi32( 0,1,2,3, 16,17,18,19, 4,5,6,7, 20,21,22,23 );
    const __m512i idx_unp1 = _mm512_setr_epi32( 8,9,10,11, 24,25,26,27, 12,13,14,15, 28,29,30,31 );
    const __m512i idx_z4   = _mm512_setr_epi32( 0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3 );
    for( int k = 0; k < 8; k++ ) {
      __m512i v0 = r[2 * k];
      __m512i v1 = r[2 * k + 1];
      __m512i av = _mm512_shuffle_i32x4( v0, v1, 0x88 );
      __m512i bv = _mm512_shuffle_i32x4( v0, v1, 0xDD );
      __m512i zraw = _mm512_castsi128_si512( _mm_loadu_si128( (const __m128i *)&fd_mldsa44_zetas[32 + 4 * k] ) );
      __m512i zv = _mm512_permutexvar_epi32( idx_z4, zraw );
      __m512i t  = fd_fqmul_avx512( zv, bv );
      __m512i lo = _mm512_add_epi32( av, t );
      __m512i hi = _mm512_sub_epi32( av, t );
      r[2 * k]     = _mm512_permutex2var_epi32( lo, idx_unp0, hi );
      r[2 * k + 1] = _mm512_permutex2var_epi32( lo, idx_unp1, hi );
    }
  }

  /* Layer 6: len = 2 (64 zetas) */
  {
    const __m512i idx_a2   = _mm512_setr_epi32( 0,1, 4,5, 8,9, 12,13, 16,17, 20,21, 24,25, 28,29 );
    const __m512i idx_b2   = _mm512_setr_epi32( 2,3, 6,7, 10,11, 14,15, 18,19, 22,23, 26,27, 30,31 );
    const __m512i idx_unp0 = _mm512_setr_epi32( 0,1, 16,17, 2,3, 18,19, 4,5, 20,21, 6,7, 22,23 );
    const __m512i idx_unp1 = _mm512_setr_epi32( 8,9, 24,25, 10,11, 26,27, 12,13, 28,29, 14,15, 30,31 );
    const __m512i idx_z2   = _mm512_setr_epi32( 0,0, 1,1, 2,2, 3,3, 4,4, 5,5, 6,6, 7,7 );
    for( int k = 0; k < 8; k++ ) {
      __m512i v0 = r[2 * k];
      __m512i v1 = r[2 * k + 1];
      __m512i av = _mm512_permutex2var_epi32( v0, idx_a2, v1 );
      __m512i bv = _mm512_permutex2var_epi32( v0, idx_b2, v1 );
      __m512i zraw = _mm512_castsi256_si512( _mm256_loadu_si256( (const __m256i *)&fd_mldsa44_zetas[64 + 8 * k] ) );
      __m512i zv = _mm512_permutexvar_epi32( idx_z2, zraw );
      __m512i t  = fd_fqmul_avx512( zv, bv );
      __m512i lo = _mm512_add_epi32( av, t );
      __m512i hi = _mm512_sub_epi32( av, t );
      r[2 * k]     = _mm512_permutex2var_epi32( lo, idx_unp0, hi );
      r[2 * k + 1] = _mm512_permutex2var_epi32( lo, idx_unp1, hi );
    }
  }

  /* Layer 7: len = 1 (128 zetas) */
  {
    const __m512i idx_a1   = _mm512_setr_epi32( 0,2,4,6,8,10,12,14, 16,18,20,22,24,26,28,30 );
    const __m512i idx_b1   = _mm512_setr_epi32( 1,3,5,7,9,11,13,15, 17,19,21,23,25,27,29,31 );
    const __m512i idx_unp0 = _mm512_setr_epi32( 0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23 );
    const __m512i idx_unp1 = _mm512_setr_epi32( 8,24, 9,25, 10,26, 11,27, 12,28, 13,29, 14,30, 15,31 );
    for( int k = 0; k < 8; k++ ) {
      __m512i v0 = r[2 * k];
      __m512i v1 = r[2 * k + 1];
      __m512i av = _mm512_permutex2var_epi32( v0, idx_a1, v1 );
      __m512i bv = _mm512_permutex2var_epi32( v0, idx_b1, v1 );
      __m512i zv = _mm512_loadu_si512( &fd_mldsa44_zetas[128 + 16 * k] );
      __m512i t  = fd_fqmul_avx512( zv, bv );
      __m512i lo = _mm512_add_epi32( av, t );
      __m512i hi = _mm512_sub_epi32( av, t );
      r[2 * k]     = _mm512_permutex2var_epi32( lo, idx_unp0, hi );
      r[2 * k + 1] = _mm512_permutex2var_epi32( lo, idx_unp1, hi );
    }
  }

  for( int i = 0; i < 16; i++ ) _mm512_storeu_si512( &a[16 * i], r[i] );
}

/* Inverse Gentleman-Sande NTT in-place on 256 int32 coefficients + multiply by 256^{-1}*R^2 mod q.
   Expects input reduced via reduce32 (magnitude <= q/2) so all 8 layers stay overflow-free. */
static void
fd_mldsa44_intt_avx512( int32_t a[256] ) {
  __m512i r[16];
  for( int i = 0; i < 16; i++ ) r[i] = _mm512_loadu_si512( &a[16 * i] );

  const __m512i v_zero = _mm512_setzero_si512();

  /* Layer 0 (inverse): len = 1, zetas[255..128] negated */
  {
    const __m512i idx_a1   = _mm512_setr_epi32( 0,2,4,6,8,10,12,14, 16,18,20,22,24,26,28,30 );
    const __m512i idx_b1   = _mm512_setr_epi32( 1,3,5,7,9,11,13,15, 17,19,21,23,25,27,29,31 );
    const __m512i idx_unp0 = _mm512_setr_epi32( 0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23 );
    const __m512i idx_unp1 = _mm512_setr_epi32( 8,24, 9,25, 10,26, 11,27, 12,28, 13,29, 14,30, 15,31 );
    const __m512i idx_rev  = _mm512_setr_epi32( 15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0 );
    for( int k = 0; k < 8; k++ ) {
      __m512i v0 = r[2 * k];
      __m512i v1 = r[2 * k + 1];
      __m512i av = _mm512_permutex2var_epi32( v0, idx_a1, v1 );
      __m512i bv = _mm512_permutex2var_epi32( v0, idx_b1, v1 );
      __m512i zraw = _mm512_loadu_si512( &fd_mldsa44_zetas[240 - 16 * k] );
      __m512i zv = _mm512_sub_epi32( v_zero, _mm512_permutexvar_epi32( idx_rev, zraw ) );
      __m512i lo = _mm512_add_epi32( av, bv );
      __m512i hi = fd_fqmul_avx512( zv, _mm512_sub_epi32( av, bv ) );
      r[2 * k]     = _mm512_permutex2var_epi32( lo, idx_unp0, hi );
      r[2 * k + 1] = _mm512_permutex2var_epi32( lo, idx_unp1, hi );
    }
  }

  /* Layer 1 (inverse): len = 2, zetas[127..64] negated */
  {
    const __m512i idx_a2   = _mm512_setr_epi32( 0,1, 4,5, 8,9, 12,13, 16,17, 20,21, 24,25, 28,29 );
    const __m512i idx_b2   = _mm512_setr_epi32( 2,3, 6,7, 10,11, 14,15, 18,19, 22,23, 26,27, 30,31 );
    const __m512i idx_unp0 = _mm512_setr_epi32( 0,1, 16,17, 2,3, 18,19, 4,5, 20,21, 6,7, 22,23 );
    const __m512i idx_unp1 = _mm512_setr_epi32( 8,9, 24,25, 10,11, 26,27, 12,13, 28,29, 14,15, 30,31 );
    const __m512i idx_z2r  = _mm512_setr_epi32( 7,7, 6,6, 5,5, 4,4, 3,3, 2,2, 1,1, 0,0 );
    for( int k = 0; k < 8; k++ ) {
      __m512i v0 = r[2 * k];
      __m512i v1 = r[2 * k + 1];
      __m512i av = _mm512_permutex2var_epi32( v0, idx_a2, v1 );
      __m512i bv = _mm512_permutex2var_epi32( v0, idx_b2, v1 );
      __m512i zraw = _mm512_castsi256_si512( _mm256_loadu_si256( (const __m256i *)&fd_mldsa44_zetas[120 - 8 * k] ) );
      __m512i zv = _mm512_sub_epi32( v_zero, _mm512_permutexvar_epi32( idx_z2r, zraw ) );
      __m512i lo = _mm512_add_epi32( av, bv );
      __m512i hi = fd_fqmul_avx512( zv, _mm512_sub_epi32( av, bv ) );
      r[2 * k]     = _mm512_permutex2var_epi32( lo, idx_unp0, hi );
      r[2 * k + 1] = _mm512_permutex2var_epi32( lo, idx_unp1, hi );
    }
  }

  /* Layer 2 (inverse): len = 4, zetas[63..32] negated */
  {
    const __m512i idx_unp0 = _mm512_setr_epi32( 0,1,2,3, 16,17,18,19, 4,5,6,7, 20,21,22,23 );
    const __m512i idx_unp1 = _mm512_setr_epi32( 8,9,10,11, 24,25,26,27, 12,13,14,15, 28,29,30,31 );
    const __m512i idx_z4r  = _mm512_setr_epi32( 3,3,3,3, 2,2,2,2, 1,1,1,1, 0,0,0,0 );
    for( int k = 0; k < 8; k++ ) {
      __m512i v0 = r[2 * k];
      __m512i v1 = r[2 * k + 1];
      __m512i av = _mm512_shuffle_i32x4( v0, v1, 0x88 );
      __m512i bv = _mm512_shuffle_i32x4( v0, v1, 0xDD );
      __m512i zraw = _mm512_castsi128_si512( _mm_loadu_si128( (const __m128i *)&fd_mldsa44_zetas[60 - 4 * k] ) );
      __m512i zv = _mm512_sub_epi32( v_zero, _mm512_permutexvar_epi32( idx_z4r, zraw ) );
      __m512i lo = _mm512_add_epi32( av, bv );
      __m512i hi = fd_fqmul_avx512( zv, _mm512_sub_epi32( av, bv ) );
      r[2 * k]     = _mm512_permutex2var_epi32( lo, idx_unp0, hi );
      r[2 * k + 1] = _mm512_permutex2var_epi32( lo, idx_unp1, hi );
    }
  }

  /* Layer 3 (inverse): len = 8, zetas[31..16] negated */
  for( int k = 0; k < 8; k++ ) {
    __m512i v0 = r[2 * k];
    __m512i v1 = r[2 * k + 1];
    __m512i av = _mm512_shuffle_i64x2( v0, v1, 0x44 );
    __m512i bv = _mm512_shuffle_i64x2( v0, v1, 0xEE );
    __m512i zv = _mm512_mask_blend_epi32( 0xFF00,
                   _mm512_set1_epi32( -fd_mldsa44_zetas[31 - 2 * k] ),
                   _mm512_set1_epi32( -fd_mldsa44_zetas[30 - 2 * k] ) );
    __m512i lo = _mm512_add_epi32( av, bv );
    __m512i hi = fd_fqmul_avx512( zv, _mm512_sub_epi32( av, bv ) );
    r[2 * k]     = _mm512_shuffle_i64x2( lo, hi, 0x44 );
    r[2 * k + 1] = _mm512_shuffle_i64x2( lo, hi, 0xEE );
  }

  /* Layer 4 (inverse): len = 16, zetas[15..8] negated */
  for( int g = 0; g < 8; g++ ) {
    __m512i z = _mm512_set1_epi32( -fd_mldsa44_zetas[15 - g] );
    int base = g * 2;
    __m512i t      = r[base];
    r[base]        = _mm512_add_epi32( t, r[base + 1] );
    r[base + 1]    = fd_fqmul_avx512( z, _mm512_sub_epi32( t, r[base + 1] ) );
  }

  /* Layer 5 (inverse): len = 32, zetas[7..4] negated */
  for( int g = 0; g < 4; g++ ) {
    __m512i z = _mm512_set1_epi32( -fd_mldsa44_zetas[7 - g] );
    int base = g * 4;
    for( int j = 0; j < 2; j++ ) {
      __m512i t       = r[base + j];
      r[base + j]     = _mm512_add_epi32( t, r[base + j + 2] );
      r[base + j + 2] = fd_fqmul_avx512( z, _mm512_sub_epi32( t, r[base + j + 2] ) );
    }
  }

  /* Layer 6 (inverse): len = 64, zetas[3..2] negated */
  for( int g = 0; g < 2; g++ ) {
    __m512i z = _mm512_set1_epi32( -fd_mldsa44_zetas[3 - g] );
    int base = g * 8;
    for( int j = 0; j < 4; j++ ) {
      __m512i t       = r[base + j];
      r[base + j]     = _mm512_add_epi32( t, r[base + j + 4] );
      r[base + j + 4] = fd_fqmul_avx512( z, _mm512_sub_epi32( t, r[base + j + 4] ) );
    }
  }

  /* Layer 7 (inverse): len = 128, zetas[1] negated, plus final scaling by INTT_F = 256^{-1}*R^2 mod q */
  {
    __m512i z = _mm512_set1_epi32( -fd_mldsa44_zetas[1] );
    __m512i f = _mm512_set1_epi32( FD_MLDSA44_INTT_F );
    for( int j = 0; j < 8; j++ ) {
      __m512i t  = r[j];
      __m512i lo = _mm512_add_epi32( t, r[j + 8] );
      __m512i hi = fd_fqmul_avx512( z, _mm512_sub_epi32( t, r[j + 8] ) );
      r[j]       = fd_fqmul_avx512( f, lo );
      r[j + 8]   = fd_fqmul_avx512( f, hi );
    }
  }

  /* Normalize directly to [0, q-1] via caddq(reduce32(r)) */
  for( int i = 0; i < 16; i++ ) {
    __m512i v = fd_caddq_avx512( fd_reduce32_avx512( r[i] ) );
    _mm512_storeu_si512( &a[16 * i], v );
  }
}

/* Pointwise multiply-accumulate: acc[i] += fqmul(a[i], b[i]) */
static inline void
fd_poly_pointwise_acc_avx512( int32_t acc[256], int32_t const a[256], int32_t const b[256] ) {
  for( int i = 0; i < 256; i += 16 ) {
    __m512i va = _mm512_loadu_si512( &a[i] );
    __m512i vb = _mm512_loadu_si512( &b[i] );
    __m512i vc = _mm512_loadu_si512( &acc[i] );
    _mm512_storeu_si512( &acc[i], _mm512_add_epi32( vc, fd_fqmul_avx512( va, vb ) ) );
  }
}

/* Pointwise multiply-subtract + reduce32: acc[i] = reduce32(acc[i] - fqmul(a[i], b[i])) */
static inline void
fd_poly_pointwise_sub_reduce_avx512( int32_t acc[256], int32_t const a[256], int32_t const b[256] ) {
  for( int i = 0; i < 256; i += 16 ) {
    __m512i va = _mm512_loadu_si512( &a[i] );
    __m512i vb = _mm512_loadu_si512( &b[i] );
    __m512i vc = _mm512_loadu_si512( &acc[i] );
    __m512i vd = _mm512_sub_epi32( vc, fd_fqmul_avx512( va, vb ) );
    _mm512_storeu_si512( &acc[i], fd_reduce32_avx512( vd ) );
  }
}

/* FIPS 204 Algorithm 36 Decompose for ML-DSA-44 (gamma2 = (q-1)/88 = 95232).
   Input a in [0, q-1]. Returns r1 in [0, 43] and sets *a0 = r0 in (-gamma2, gamma2]. */
static inline int32_t
fd_mldsa44_decompose( int32_t *a0, int32_t a ) {
  int32_t a1 = (a + 127) >> 7;
  a1 = (a1 * 11275 + (1 << 23)) >> 24;
  a1 ^= ((43 - a1) >> 31) & a1;
  *a0 = a - a1 * 2 * FD_MLDSA44_GAMMA2;
  *a0 -= (((FD_MLDSA44_Q - 1) / 2 - *a0) >> 31) & FD_MLDSA44_Q;
  return a1;
}

/* FIPS 204 Algorithm 39 UseHint for ML-DSA-44 */
static inline int32_t
fd_mldsa44_use_hint( int32_t a, uint8_t hint ) {
  int32_t a0;
  int32_t a1 = fd_mldsa44_decompose( &a0, a );
  if( hint == 0 ) return a1;
  if( a0 > 0 ) return (a1 == 43) ? 0 : (a1 + 1);
  else         return (a1 == 0) ? 43 : (a1 - 1);
}


/* 16-lane branchless AVX-512 Decompose + UseHint for ML-DSA-44 (all 256 coeffs) */
static inline void
fd_mldsa44_poly_use_hint_avx512( int32_t       w1[256],
                                 int32_t const w[256],
                                 uint8_t const hints[256] ) {
  const __m512i v_127   = _mm512_set1_epi32( 127 );
  const __m512i v_11275 = _mm512_set1_epi32( 11275 );
  const __m512i v_half24 = _mm512_set1_epi32( 1 << 23 );
  const __m512i v_43    = _mm512_set1_epi32( 43 );
  const __m512i v_2g2   = _mm512_set1_epi32( 2 * FD_MLDSA44_GAMMA2 );
  const __m512i v_qhalf = _mm512_set1_epi32( (FD_MLDSA44_Q - 1) / 2 );
  const __m512i v_q     = _mm512_set1_epi32( FD_MLDSA44_Q );
  const __m512i v_zero  = _mm512_setzero_si512();
  const __m512i v_one   = _mm512_set1_epi32( 1 );

  for( int i = 0; i < 256; i += 16 ) {
    __m512i a  = _mm512_loadu_si512( &w[i] );
    __m512i r1 = _mm512_srai_epi32( _mm512_add_epi32( a, v_127 ), 7 );
    r1 = _mm512_srai_epi32( _mm512_add_epi32( _mm512_mullo_epi32( r1, v_11275 ), v_half24 ), 24 );
    /* If r1 > 43 (i.e. 44), wrap to 0 */
    __mmask16 m_wrap = _mm512_cmpgt_epi32_mask( r1, v_43 );
    r1 = _mm512_mask_blend_epi32( m_wrap, r1, v_zero );

    __m512i r0 = _mm512_sub_epi32( a, _mm512_mullo_epi32( r1, v_2g2 ) );
    __mmask16 m_hi = _mm512_cmpgt_epi32_mask( r0, v_qhalf );
    r0 = _mm512_mask_sub_epi32( r0, m_hi, r0, v_q );

    /* Load 16 hint bytes -> mask */
    __m512i vh = _mm512_cvtepu8_epi32( _mm_loadu_si128( (const __m128i *)&hints[i] ) );
    __mmask16 m_hint = _mm512_test_epi32_mask( vh, vh );
    __mmask16 m_pos  = _mm512_cmpgt_epi32_mask( r0, v_zero );

    __m512i r1_inc = _mm512_add_epi32( r1, v_one );
    r1_inc = _mm512_mask_blend_epi32( _mm512_cmpeq_epi32_mask( r1, v_43 ), r1_inc, v_zero );

    __m512i r1_dec = _mm512_sub_epi32( r1, v_one );
    r1_dec = _mm512_mask_blend_epi32( _mm512_cmpeq_epi32_mask( r1, v_zero ), r1_dec, v_43 );

    __m512i r1_h = _mm512_mask_blend_epi32( m_pos, r1_dec, r1_inc );
    __m512i out  = _mm512_mask_blend_epi32( m_hint, r1, r1_h );
    _mm512_storeu_si512( &w1[i], out );
  }
}

#endif /* HEADER_FD_NTT_AVX512_H */

