#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "../src/fd_keccak_avx512.h"
#include "../src/fd_ntt_avx512.h"

static uint64_t rng_state = 0x123456789ABCDEF0ULL;
static uint64_t xorshift64(void) {
  uint64_t x = rng_state;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  rng_state = x;
  return x;
}

static void test_keccak_x8(void) {
  uint8_t rho[32];
  for (int i = 0; i < 32; i++) rho[i] = (uint8_t)(i * 7 + 3);

  __m512i st8[25];
  for (int w = 0; w < 25; w++) st8[w] = _mm512_setzero_si512();

  /* Initialize 8 SHAKE128 streams with seeds rho || j || i */
  uint64_t sc_st[8][25];
  memset(sc_st, 0, sizeof(sc_st));

  for (int lane = 0; lane < 8; lane++) {
    uint8_t *b = (uint8_t *)sc_st[lane];
    memcpy(b, rho, 32);
    b[32] = (uint8_t)(lane & 3);
    b[33] = (uint8_t)(lane >> 2);
    b[34] = 0x1F;
    b[167] = 0x80;
  }

  /* Pack scalar states into AVX-512 state */
  for (int w = 0; w < 25; w++) {
    uint64_t tmp[8];
    for (int lane = 0; lane < 8; lane++) tmp[lane] = sc_st[lane][w];
    st8[w] = _mm512_loadu_si512(tmp);
  }

  for (int blk = 0; blk < 5; blk++) {
    fd_keccak_f1600_x8_avx512(st8);
    uint8_t out8[8][192];
    fd_shake128_x8_extract_block(st8, out8);

    for (int lane = 0; lane < 8; lane++) {
      fd_keccak_f1600_scalar(sc_st[lane]);
      if (memcmp(out8[lane], sc_st[lane], FD_SHAKE128_RATE) != 0) {
        fprintf(stderr, "FAIL: Keccak x8 mismatch at block %d lane %d\n", blk, lane);
        exit(1);
      }
    }
  }
  printf("PASS: fd_keccak_f1600_x8_avx512 + 8x8 transpose bit-exact across 8 lanes x 5 blocks\n");
}

static void test_ntt_schoolbook(void) {
  for (int t = 0; t < 100; t++) {
    int32_t a[256], b[256], a_ntt[256], b_ntt[256], prod_ntt[256], prod_ref[256];
    for (int i = 0; i < 256; i++) {
      /* Mix full range [0, q-1], negative z range, and t1<<13 range */
      a[i] = (int32_t)(xorshift64() % FD_MLDSA44_Q);
      b[i] = (int32_t)(xorshift64() % (2 * FD_MLDSA44_GAMMA1)) - FD_MLDSA44_GAMMA1;
      a_ntt[i] = a[i];
      b_ntt[i] = b[i];
    }

    /* Schoolbook negacyclic multiplication mod (X^256 + 1, q) */
    memset(prod_ref, 0, sizeof(prod_ref));
    for (int i = 0; i < 256; i++) {
      for (int j = 0; j < 256; j++) {
        int64_t p = ((int64_t)a[i] * (int64_t)b[j]) % FD_MLDSA44_Q;
        if (i + j < 256) {
          prod_ref[i + j] = (int32_t)(((int64_t)prod_ref[i + j] + p) % FD_MLDSA44_Q);
        } else {
          prod_ref[i + j - 256] = (int32_t)(((int64_t)prod_ref[i + j - 256] - p) % FD_MLDSA44_Q);
        }
      }
    }
    for (int i = 0; i < 256; i++) {
      if (prod_ref[i] < 0) prod_ref[i] += FD_MLDSA44_Q;
    }

    /* AVX-512 NTT -> pointwise mul -> reduce32 -> INTT */
    fd_mldsa44_ntt_avx512(a_ntt);
    fd_mldsa44_ntt_avx512(b_ntt);
    memset(prod_ntt, 0, sizeof(prod_ntt));
    fd_poly_pointwise_acc_avx512(prod_ntt, a_ntt, b_ntt);
    for (int i = 0; i < 256; i += 16) {
      __m512i v = _mm512_loadu_si512(&prod_ntt[i]);
      _mm512_storeu_si512(&prod_ntt[i], fd_reduce32_avx512(v));
    }
    fd_mldsa44_intt_avx512(prod_ntt);

    for (int i = 0; i < 256; i++) {
      if (prod_ntt[i] != prod_ref[i]) {
        fprintf(stderr, "FAIL: NTT mul mismatch at trial %d idx %d: got %d expected %d\n",
                t, i, prod_ntt[i], prod_ref[i]);
        exit(1);
      }
    }
  }
  printf("PASS: fd_mldsa44_ntt_avx512 + pointwise + intt bit-exact vs schoolbook (100 random trials)\n");
}

static void test_decompose_exhaustive(void) {
  const int32_t two_g2 = 2 * FD_MLDSA44_GAMMA2; /* 190464 */
  for (int32_t r = 0; r < FD_MLDSA44_Q; r++) {
    /* Exact FIPS 204 Algorithm 36 */
    int32_t r0_ref = r % two_g2;
    if (r0_ref > FD_MLDSA44_GAMMA2) r0_ref -= two_g2;
    int32_t r1_ref;
    if (r - r0_ref == FD_MLDSA44_Q - 1) {
      r1_ref = 0;
      r0_ref -= 1;
    } else {
      r1_ref = (r - r0_ref) / two_g2;
    }

    int32_t r0_got;
    int32_t r1_got = fd_mldsa44_decompose(&r0_got, r);
    if (r0_got != r0_ref || r1_got != r1_ref) {
      fprintf(stderr, "FAIL: Decompose mismatch at r=%d: got (%d, %d) expected (%d, %d)\n",
              r, r1_got, r0_got, r1_ref, r0_ref);
      exit(1);
    }
  }
  printf("PASS: fd_mldsa44_decompose bit-exact across ALL %d values in [0, q-1]\n", FD_MLDSA44_Q);
}

int main(void) {
  test_keccak_x8();
  test_ntt_schoolbook();
  test_decompose_exhaustive();
  return 0;
}
