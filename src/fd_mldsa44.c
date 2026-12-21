#define _POSIX_C_SOURCE 200809L
#include "../include/fd_mldsa44.h"
#include "fd_mldsa44_params.h"
#include "fd_keccak_avx512.h"
#include "fd_ntt_avx512.h"

#include <string.h>
#include <time.h>

static inline uint64_t
fd_now_ns( void ) {
  struct timespec ts;
  clock_gettime( CLOCK_MONOTONIC, &ts );
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* Decode and validate FIPS 204 ML-DSA-44 hint vector (84 bytes: 80 indices + 4 cumulative counts).
   Returns 0 on valid, -1 on invalid. */
static inline int
fd_mldsa44_unpack_hints( uint8_t       hints[FD_MLDSA44_K][FD_MLDSA44_N],
                         uint8_t const h_enc[FD_MLDSA44_OMEGA + FD_MLDSA44_K] ) {
  memset( hints, 0, FD_MLDSA44_K * FD_MLDSA44_N );

  unsigned int k = 0;
  for( unsigned int i = 0; i < FD_MLDSA44_K; i++ ) {
    unsigned int end = h_enc[FD_MLDSA44_OMEGA + i];
    if( end < k || end > FD_MLDSA44_OMEGA ) return -1;

    unsigned int j = k;
    for( ; j < end; j++ ) {
      if( j > k && h_enc[j] <= h_enc[j - 1] ) return -1;
      hints[i][h_enc[j]] = 1;
    }
    k = end;
  }

  /* All trailing bytes in [k, OMEGA) MUST be zero */
  uint8_t nonzero = 0;
  for( unsigned int j = k; j < FD_MLDSA44_OMEGA; j++ ) {
    nonzero |= h_enc[j];
  }
  return (nonzero != 0) ? -1 : 0;
}

/* Unpack 18-bit z polynomial and check ||z||_inf < gamma1 - beta (130994) in one pass.
   Valid 18-bit raw value v satisfies 79 <= v <= 262065, i.e., (uint32_t)(v - 79) <= 261986.
   Returns 0 on valid, -1 on norm failure. */
static inline int
fd_mldsa44_unpack_z_check( int32_t       z[FD_MLDSA44_N],
                           uint8_t const in[FD_MLDSA44_POLY_Z_SZ] ) {
  const uint32_t max_shifted = 262065U - 79U; /* 261986 */
  for( int i = 0; i < FD_MLDSA44_N / 4; i++ ) {
    uint8_t const *p = in + 9 * i;
    uint64_t lo;
    memcpy( &lo, p, 8 );
    uint32_t hi = p[8];

    uint32_t v0 = (uint32_t)( lo        & 0x3FFFFU);
    uint32_t v1 = (uint32_t)((lo >> 18) & 0x3FFFFU);
    uint32_t v2 = (uint32_t)((lo >> 36) & 0x3FFFFU);
    uint32_t v3 = (uint32_t)(((lo >> 54) | ((uint64_t)hi << 10)) & 0x3FFFFU);

    if( ((v0 - 79U) > max_shifted) |
        ((v1 - 79U) > max_shifted) |
        ((v2 - 79U) > max_shifted) |
        ((v3 - 79U) > max_shifted) ) {
      return -1;
    }

    z[4 * i + 0] = FD_MLDSA44_GAMMA1 - (int32_t)v0;
    z[4 * i + 1] = FD_MLDSA44_GAMMA1 - (int32_t)v1;
    z[4 * i + 2] = FD_MLDSA44_GAMMA1 - (int32_t)v2;
    z[4 * i + 3] = FD_MLDSA44_GAMMA1 - (int32_t)v3;
  }
  return 0;
}

/* Unpack 10-bit t1 polynomial and pre-shift left by d = 13 */
static inline void
fd_mldsa44_unpack_t1_shift13( int32_t       t1[FD_MLDSA44_N],
                              uint8_t const in[FD_MLDSA44_POLY_T1_SZ] ) {
  for( int i = 0; i < FD_MLDSA44_N / 4; i++ ) {
    uint8_t const *p = in + 5 * i;
    uint32_t lo;
    memcpy( &lo, p, 4 );
    uint32_t hi = p[4];

    t1[4 * i + 0] = (int32_t)(( lo        & 0x3FFU) << FD_MLDSA44_D);
    t1[4 * i + 1] = (int32_t)(((lo >> 10) & 0x3FFU) << FD_MLDSA44_D);
    t1[4 * i + 2] = (int32_t)(((lo >> 20) & 0x3FFU) << FD_MLDSA44_D);
    t1[4 * i + 3] = (int32_t)((((lo >> 30) | (hi << 2)) & 0x3FFU) << FD_MLDSA44_D);
  }
}

/* Pack 6-bit w1 polynomial (coefficients in [0, 43]) into 192 bytes */
static inline void
fd_mldsa44_pack_w1( uint8_t out[FD_MLDSA44_POLY_W1_SZ], int32_t const w1[FD_MLDSA44_N] ) {
  for( int i = 0; i < FD_MLDSA44_N / 4; i++ ) {
    uint32_t a0 = (uint32_t)w1[4 * i + 0];
    uint32_t a1 = (uint32_t)w1[4 * i + 1];
    uint32_t a2 = (uint32_t)w1[4 * i + 2];
    uint32_t a3 = (uint32_t)w1[4 * i + 3];
    out[3 * i + 0] = (uint8_t)(a0 | (a1 << 6));
    out[3 * i + 1] = (uint8_t)((a1 >> 2) | (a2 << 4));
    out[3 * i + 2] = (uint8_t)((a2 >> 4) | (a3 << 2));
  }
}

/* FIPS 204 Algorithm 29 SampleInBall(c_tilde) using lazy-squeeze SHAKE256 */
static inline void
fd_mldsa44_sample_in_ball( int32_t c[FD_MLDSA44_N], uint8_t const c_tilde[FD_MLDSA44_CTILDE_SZ] ) {
  fd_shake256_ctx_t ctx;
  fd_shake256_init( &ctx );
  fd_shake256_absorb( &ctx, c_tilde, FD_MLDSA44_CTILDE_SZ );
  fd_shake256_finalize( &ctx );

  uint8_t buf[FD_SHAKE256_RATE];
  fd_shake256_squeeze( &ctx, buf, FD_SHAKE256_RATE );

  uint64_t signs;
  memcpy( &signs, buf, 8 );
  size_t pos = 8;

  memset( c, 0, FD_MLDSA44_N * sizeof(int32_t) );
  for( unsigned int i = FD_MLDSA44_N - FD_MLDSA44_TAU; i < FD_MLDSA44_N; i++ ) {
    unsigned int b;
    do {
      if( pos >= FD_SHAKE256_RATE ) {
        fd_shake256_squeeze( &ctx, buf, FD_SHAKE256_RATE );
        pos = 0;
      }
      b = buf[pos++];
    } while( b > i );

    c[i] = c[b];
    c[b] = 1 - 2 * (int32_t)(signs & 1ULL);
    signs >>= 1;
  }
}

/* AVX-512 VBMI + vpcompressd branchless rejection sampler for one 168-byte SHAKE128 block (56 samples).
   Requires buf to have >= 192 bytes readable (24 B padding) and a to have >= 272 int32s writable. */
static inline unsigned int
fd_rej_uniform_block_avx512( int32_t       *a,
                             unsigned int   ctr,
                             uint8_t const *buf ) {
  /* Gather 16 x 3-byte little-endian values from bytes [0..47] into 16 x 32-bit lanes.
     Lane k gets bytes [3k, 3k+1, 3k+2, 0] (top byte masked off by 0x007FFFFF). */
  static const uint8_t shuf_bytes[64] __attribute__((aligned(64))) = {
     0, 1, 2, 0,   3, 4, 5, 0,   6, 7, 8, 0,   9,10,11, 0,
    12,13,14, 0,  15,16,17, 0,  18,19,20, 0,  21,22,23, 0,
    24,25,26, 0,  27,28,29, 0,  30,31,32, 0,  33,34,35, 0,
    36,37,38, 0,  39,40,41, 0,  42,43,44, 0,  45,46,47, 0
  };
  const __m512i shuf = _mm512_load_si512( (const void *)shuf_bytes );
  const __m512i v_mask23 = _mm512_set1_epi32( 0x007FFFFF );
  const __m512i v_q      = _mm512_set1_epi32( FD_MLDSA44_Q );

  /* 3 full chunks of 16 samples (48 bytes each = 144 bytes) */
  for( int c = 0; c < 3; c++ ) {
    __m512i raw  = _mm512_loadu_si512( (const void *)(buf + c * 48) );
    __m512i vals = _mm512_and_si512( _mm512_permutexvar_epi8( shuf, raw ), v_mask23 );
    __mmask16 m  = _mm512_cmplt_epu32_mask( vals, v_q );
    _mm512_mask_compressstoreu_epi32( &a[ctr], m, vals );
    ctr += (unsigned int)__builtin_popcount( (unsigned int)m );
    if( ctr >= FD_MLDSA44_N ) return FD_MLDSA44_N;
  }

  /* Final 8 samples (24 bytes at offset 144..167), mask to low 8 lanes (0x00FF) */
  {
    __m512i raw  = _mm512_loadu_si512( (const void *)(buf + 144) );
    __m512i vals = _mm512_and_si512( _mm512_permutexvar_epi8( shuf, raw ), v_mask23 );
    __mmask16 m  = _mm512_mask_cmplt_epu32_mask( 0x00FF, vals, v_q );
    _mm512_mask_compressstoreu_epi32( &a[ctr], m, vals );
    ctr += (unsigned int)__builtin_popcount( (unsigned int)m );
    if( ctr >= FD_MLDSA44_N ) return FD_MLDSA44_N;
  }
  return ctr;
}

/* 8-way AVX-512 ExpandA for 2 rows (row_base and row_base + 1) with immediate
   streaming multiply-accumulate into w_hat[row_base] and w_hat[row_base + 1]. */
static void
fd_mldsa44_expand_a_2rows_mac( int32_t       w_hat_r0[FD_MLDSA44_N],
                               int32_t       w_hat_r1[FD_MLDSA44_N],
                               int32_t const z_hat[FD_MLDSA44_L][FD_MLDSA44_N],
                               uint8_t const rho[FD_MLDSA44_SEED_SZ],
                               uint8_t       row_base ) {
  __m512i st[25];
  uint64_t rho_w[4];
  memcpy( rho_w, rho, 32 );

  st[0] = _mm512_set1_epi64( (long long)rho_w[0] );
  st[1] = _mm512_set1_epi64( (long long)rho_w[1] );
  st[2] = _mm512_set1_epi64( (long long)rho_w[2] );
  st[3] = _mm512_set1_epi64( (long long)rho_w[3] );

  /* Word 4 per lane: byte 32 = col j (0..3), byte 33 = row i (row_base or row_base+1), byte 34 = 0x1F */
  uint64_t r0 = (uint64_t)row_base;
  uint64_t r1 = (uint64_t)(row_base + 1);
  st[4] = _mm512_setr_epi64(
    (long long)(0ULL | (r0 << 8) | (0x1FULL << 16)),
    (long long)(1ULL | (r0 << 8) | (0x1FULL << 16)),
    (long long)(2ULL | (r0 << 8) | (0x1FULL << 16)),
    (long long)(3ULL | (r0 << 8) | (0x1FULL << 16)),
    (long long)(0ULL | (r1 << 8) | (0x1FULL << 16)),
    (long long)(1ULL | (r1 << 8) | (0x1FULL << 16)),
    (long long)(2ULL | (r1 << 8) | (0x1FULL << 16)),
    (long long)(3ULL | (r1 << 8) | (0x1FULL << 16))
  );

  __m512i vzero = _mm512_setzero_si512();
  for( int w = 5; w < 20; w++ ) st[w] = vzero;
  st[20] = _mm512_set1_epi64( (long long)0x8000000000000000ULL );
  for( int w = 21; w < 25; w++ ) st[w] = vzero;

  int32_t      a_poly[8][FD_MLDSA44_N + 16] __attribute__((aligned(64)));
  uint8_t      blk[8][192] __attribute__((aligned(64)));
  unsigned int ctr[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

  /* 5 blocks (280 samples) complete >99.999999% of all 8 lanes */
  for( int b = 0; b < 5; b++ ) {
    fd_keccak_f1600_x8_avx512( st );
    fd_shake128_x8_extract_block( st, blk );
    for( int lane = 0; lane < 8; lane++ ) {
      if( ctr[lane] < FD_MLDSA44_N ) {
        ctr[lane] = fd_rej_uniform_block_avx512( a_poly[lane], ctr[lane], blk[lane] );
      }
    }
  }

  /* Rare fallback if any lane still needs a 6th+ block */
  while( (ctr[0] < FD_MLDSA44_N) | (ctr[1] < FD_MLDSA44_N) |
         (ctr[2] < FD_MLDSA44_N) | (ctr[3] < FD_MLDSA44_N) |
         (ctr[4] < FD_MLDSA44_N) | (ctr[5] < FD_MLDSA44_N) |
         (ctr[6] < FD_MLDSA44_N) | (ctr[7] < FD_MLDSA44_N) ) {
    fd_keccak_f1600_x8_avx512( st );
    fd_shake128_x8_extract_block( st, blk );
    for( int lane = 0; lane < 8; lane++ ) {
      if( ctr[lane] < FD_MLDSA44_N ) {
        ctr[lane] = fd_rej_uniform_block_avx512( a_poly[lane], ctr[lane], blk[lane] );
      }
    }
  }

  /* Stream-accumulate A_hat[row][j] * z_hat[j] directly into w_hat */
  memset( w_hat_r0, 0, FD_MLDSA44_N * sizeof(int32_t) );
  memset( w_hat_r1, 0, FD_MLDSA44_N * sizeof(int32_t) );
  for( int j = 0; j < FD_MLDSA44_L; j++ ) {
    fd_poly_pointwise_acc_avx512( w_hat_r0, a_poly[j],     z_hat[j] );
    fd_poly_pointwise_acc_avx512( w_hat_r1, a_poly[4 + j], z_hat[j] );
  }
}

/* Core verifier implementation, optionally recording phase timings */
static int
fd_mldsa44_verify_core( uint8_t const         pk[FD_MLDSA44_PK_SZ],
                        uint8_t const         sig[FD_MLDSA44_SIG_SZ],
                        uint8_t const        *msg,
                        size_t                msg_len,
                        uint8_t const        *ctx,
                        size_t                ctx_len,
                        fd_mldsa44_timings_t *timings ) {
  uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0, t6 = 0;
  if( timings ) {
    memset( timings, 0, sizeof(*timings) );
    t0 = fd_now_ns();
  }

  /* 0. Validate context length <= 255 */
  if( ctx_len > FD_MLDSA44_CTX_MAX ) {
    return FD_MLDSA44_ERR_CTX_LEN;
  }

  /* 1. Sig-first early reject: validate hints (84 B) BEFORE z, pk, SHAKE, or NTT */
  uint8_t hints[FD_MLDSA44_K][FD_MLDSA44_N];
  if( fd_mldsa44_unpack_hints( hints, sig + FD_MLDSA44_CTILDE_SZ + FD_MLDSA44_L * FD_MLDSA44_POLY_Z_SZ ) != 0 ) {
    if( timings ) {
      uint64_t tn = fd_now_ns();
      timings->ns_sig_decode = tn - t0;
      timings->ns_total      = tn - t0;
    }
    return FD_MLDSA44_ERR_HINT;
  }

  /* 2. Unpack z and enforce ||z||_inf < gamma1 - beta BEFORE touching pk/SHAKE/NTT */
  int32_t z[FD_MLDSA44_L][FD_MLDSA44_N] __attribute__((aligned(64)));
  for( int j = 0; j < FD_MLDSA44_L; j++ ) {
    if( fd_mldsa44_unpack_z_check( z[j], sig + FD_MLDSA44_CTILDE_SZ + (size_t)j * FD_MLDSA44_POLY_Z_SZ ) != 0 ) {
      if( timings ) {
        uint64_t tn = fd_now_ns();
        timings->ns_sig_decode = tn - t0;
        timings->ns_total      = tn - t0;
      }
      return FD_MLDSA44_ERR_Z_NORM;
    }
  }
  if( timings ) t1 = fd_now_ns();

  /* 3. Compute tr = SHAKE256(pk, 64), mu = SHAKE256(tr || 0x00 || len(ctx) || ctx || msg, 64),
        and c = SampleInBall(c_tilde) */
  uint8_t tr[FD_MLDSA44_TR_SZ];
  uint8_t mu[FD_MLDSA44_TR_SZ];
  {
    fd_shake256_ctx_t sctx;
    fd_shake256_init( &sctx );
    fd_shake256_absorb( &sctx, pk, FD_MLDSA44_PK_SZ );
    fd_shake256_finalize( &sctx );
    fd_shake256_squeeze( &sctx, tr, FD_MLDSA44_TR_SZ );

    uint8_t dom[2] = { 0x00, (uint8_t)ctx_len };
    fd_shake256_init( &sctx );
    fd_shake256_absorb( &sctx, tr, FD_MLDSA44_TR_SZ );
    fd_shake256_absorb( &sctx, dom, 2 );
    if( ctx_len > 0 ) fd_shake256_absorb( &sctx, ctx, ctx_len );
    if( msg_len > 0 ) fd_shake256_absorb( &sctx, msg, msg_len );
    fd_shake256_finalize( &sctx );
    fd_shake256_squeeze( &sctx, mu, FD_MLDSA44_TR_SZ );
  }

  int32_t c_poly[FD_MLDSA44_N] __attribute__((aligned(64)));
  fd_mldsa44_sample_in_ball( c_poly, sig );
  if( timings ) t2 = fd_now_ns();

  /* 4. Forward NTT of z[0..3] and c */
  for( int j = 0; j < FD_MLDSA44_L; j++ ) {
    fd_mldsa44_ntt_avx512( z[j] );
  }
  fd_mldsa44_ntt_avx512( c_poly );
  if( timings ) t3 = fd_now_ns();

  /* 5. 8-way AVX-512 ExpandA (2 batches of 8 streams) + streaming A_hat * z_hat */
  int32_t w_hat[FD_MLDSA44_K][FD_MLDSA44_N] __attribute__((aligned(64)));
  fd_mldsa44_expand_a_2rows_mac( w_hat[0], w_hat[1], (int32_t const (*)[FD_MLDSA44_N])z, pk, 0 );
  fd_mldsa44_expand_a_2rows_mac( w_hat[2], w_hat[3], (int32_t const (*)[FD_MLDSA44_N])z, pk, 2 );
  if( timings ) t4 = fd_now_ns();

  /* 6. For each row i = 0..3: unpack t1<<13, NTT, subtract c_hat*t1_hat, INTT, UseHint, pack w1 */
  uint8_t w1_packed[FD_MLDSA44_K * FD_MLDSA44_POLY_W1_SZ];
  int32_t t1_poly[FD_MLDSA44_N] __attribute__((aligned(64)));
  int32_t w1_poly[FD_MLDSA44_N];

  for( int i = 0; i < FD_MLDSA44_K; i++ ) {
    fd_mldsa44_unpack_t1_shift13( t1_poly, pk + FD_MLDSA44_SEED_SZ + (size_t)i * FD_MLDSA44_POLY_T1_SZ );
    fd_mldsa44_ntt_avx512( t1_poly );
    fd_poly_pointwise_sub_reduce_avx512( w_hat[i], c_poly, t1_poly );
    fd_mldsa44_intt_avx512( w_hat[i] );

    fd_mldsa44_poly_use_hint_avx512( w1_poly, w_hat[i], hints[i] );
    fd_mldsa44_pack_w1( w1_packed + (size_t)i * FD_MLDSA44_POLY_W1_SZ, w1_poly );
  }
  if( timings ) t5 = fd_now_ns();

  /* 7. Final commitment check: c'_tilde = SHAKE256(mu || w1_packed, 32) == sig[0..32] */
  uint8_t c_prime[FD_MLDSA44_CTILDE_SZ];
  {
    fd_shake256_ctx_t sctx;
    fd_shake256_init( &sctx );
    fd_shake256_absorb( &sctx, mu, FD_MLDSA44_TR_SZ );
    fd_shake256_absorb( &sctx, w1_packed, sizeof(w1_packed) );
    fd_shake256_finalize( &sctx );
    fd_shake256_squeeze( &sctx, c_prime, FD_MLDSA44_CTILDE_SZ );
  }

  uint8_t diff = 0;
  for( size_t i = 0; i < FD_MLDSA44_CTILDE_SZ; i++ ) {
    diff |= (uint8_t)(c_prime[i] ^ sig[i]);
  }

  if( timings ) {
    t6 = fd_now_ns();
    timings->ns_sig_decode   = t1 - t0;
    timings->ns_shake_tr_mu  = t2 - t1;
    timings->ns_ntt_z_c      = t3 - t2;
    timings->ns_expand_a_mac = t4 - t3;
    timings->ns_t1_intt_hint = t5 - t4;
    timings->ns_shake_cprime = t6 - t5;
    timings->ns_total        = t6 - t0;
  }

  return (diff == 0) ? FD_MLDSA44_SUCCESS : FD_MLDSA44_ERR_COMMIT;
}

int
fd_mldsa44_verify( uint8_t const pk[FD_MLDSA44_PK_SZ],
                   uint8_t const sig[FD_MLDSA44_SIG_SZ],
                   uint8_t const *msg,
                   size_t         msg_len,
                   uint8_t const *ctx,
                   size_t         ctx_len ) {
  return fd_mldsa44_verify_core( pk, sig, msg, msg_len, ctx, ctx_len, NULL );
}

int
fd_mldsa44_verify_timed( uint8_t const         pk[FD_MLDSA44_PK_SZ],
                         uint8_t const         sig[FD_MLDSA44_SIG_SZ],
                         uint8_t const        *msg,
                         size_t                msg_len,
                         uint8_t const        *ctx,
                         size_t                ctx_len,
                         fd_mldsa44_timings_t *timings ) {
  return fd_mldsa44_verify_core( pk, sig, msg, msg_len, ctx, ctx_len, timings );
}
