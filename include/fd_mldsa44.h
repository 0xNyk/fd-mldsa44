#ifndef HEADER_FD_BALLET_MLDSA44_H
#define HEADER_FD_BALLET_MLDSA44_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* FIPS 204 ML-DSA-44 exact sizes */
#define FD_MLDSA44_PK_SZ   (1312UL)
#define FD_MLDSA44_SIG_SZ  (2420UL)
#define FD_MLDSA44_CTX_MAX (255UL)

/* Return codes (0 = valid, negative = reject) */
#define FD_MLDSA44_SUCCESS       (0)
#define FD_MLDSA44_ERR_CTX_LEN   (-1)
#define FD_MLDSA44_ERR_Z_NORM    (-2)
#define FD_MLDSA44_ERR_HINT      (-3)
#define FD_MLDSA44_ERR_COMMIT    (-4)

/* Optional phase breakdown timings in nanoseconds (RDTSC / clock_gettime) */
typedef struct {
  uint64_t ns_sig_decode;   /* Unpack z + norm check + hint decode */
  uint64_t ns_shake_tr_mu;  /* SHAKE256(pk) -> tr, SHAKE256(tr||M') -> mu, SampleInBall */
  uint64_t ns_ntt_z_c;      /* Forward NTT of z[0..3] and c */
  uint64_t ns_expand_a_mac; /* 8-way AVX-512 ExpandA + streaming A_hat * z_hat */
  uint64_t ns_t1_intt_hint; /* Unpack t1, NTT(t1<<13), sub, INTT, UseHint, pack w1 */
  uint64_t ns_shake_cprime; /* SHAKE256(mu||w1) -> c'_tilde + ct compare */
  uint64_t ns_total;
} fd_mldsa44_timings_t;

/* Zero-heap, sig-first, AVX-512 FIPS 204 ML-DSA-44 signature verification.
   Returns FD_MLDSA44_SUCCESS (0) if valid, negative error code otherwise. */
int
fd_mldsa44_verify( uint8_t const pk[FD_MLDSA44_PK_SZ],
                   uint8_t const sig[FD_MLDSA44_SIG_SZ],
                   uint8_t const *msg,
                   size_t         msg_len,
                   uint8_t const *ctx,
                   size_t         ctx_len );

/* Same as fd_mldsa44_verify, additionally recording per-phase nanosecond timings. */
int
fd_mldsa44_verify_timed( uint8_t const         pk[FD_MLDSA44_PK_SZ],
                         uint8_t const         sig[FD_MLDSA44_SIG_SZ],
                         uint8_t const        *msg,
                         size_t                msg_len,
                         uint8_t const        *ctx,
                         size_t                ctx_len,
                         fd_mldsa44_timings_t *timings );

#ifdef __cplusplus
}
#endif

#endif /* HEADER_FD_BALLET_MLDSA44_H */
