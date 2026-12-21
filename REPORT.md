# fd_mldsa44: Zero-Heap AVX-512 FIPS 204 ML-DSA-44 Verifier Report (Part B)

Date: 2026-12-21
Repo: `https://github.com/0xNyk/fd-mldsa44`
C Compiler: `gcc 14.2.0` (`-std=c11 -O3 -march=native -mtune=native -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vbmi -Wall -Wextra -Werror`)
Rust Toolchain: `rustc 1.99.1` (`--release`, `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`)
Host CPU: 8-core Intel Xeon Emerald Rapids (Family 6 Model 207 Stepping 2, KVM), L1d 48 KiB/core, L2 2 MiB/core, L3 320 MiB, full AVX-512 (`avx512f`, `avx512dq`, `avx512bw`, `avx512vl`, `avx512vbmi`, `avx512ifma`, `avx512_vnni`)

---

## 1. Executive Summary

`fd_mldsa44` is a Firedancer-grade (`fd_ballet`-style), zero-heap, AVX-512 C11 FIPS 204 ML-DSA-44 signature verifier designed to neutralize the forged ML-DSA-44 SigVerify DoS vector identified in Part A (`https://github.com/0xNyk/solana-pq-sigverify-dos`) ahead of Solana's Feb 2027 `SIMD-0759` / `SIMD-0772` mainnet target.

**Headline receipts (3-trial medians, unique pubkeys, 256 B msg, 32 B `SIMD-0759` `ctx = address`):**
1. **Post-quantum ML-DSA-44 beats classical Ed25519 on a single core**:
   - `fd_mldsa44`: **16.651 us/sig** (phase-timed: **16.045 us/sig**)
   - `ed25519-dalek 2.2.0`: **44.151 us/sig** (`fd_mldsa44` is **2.65x faster** than classical Ed25519!)
   - `ml-dsa 0.1.3` (`agave-pq`): **92.794 us/sig** (`fd_mldsa44` is **5.57x faster**)
   - `fips204 0.5.2`: **134.624 us/sig** (`fd_mldsa44` is **8.09x faster**)
2. **Worst-case Class 3 forged signature verification**:
   - `fd_mldsa44`: **16.624 us/sig** (**4.89x** faster than `ml-dsa 0.1.3` at 81.362 us; **6.01x** faster than `fips204 0.5.2` at 99.852 us).
   - Because `Decompose + UseHint` is 100% branchless in AVX-512, Class 3 worst-case forged signatures with 80 hints suffer zero branch-misprediction penalty relative to valid signatures.
3. **Sub-50-nanosecond early rejection of malformed packets**:
   - Class 1 random garbage: **0.008 us** (8 ns; **207.2x** faster than `ml-dsa 0.1.3` at 1.733 us, **2,509.9x** faster than `fips204 0.5.2` at 20.992 us).
   - Class 2 bad hint: **0.044 us** (44 ns; **39.0x** faster than `ml-dsa 0.1.3`, **476.6x** faster than `fips204 0.5.2`).
   - Class 2b exact z-norm boundary (`||z||_inf == gamma1 - beta`): **0.061 us** (61 ns).
4. **8-core parallel throughput at Agave's `VERIFY_PACKET_CHUNK_SIZE = 128`**:
   - Valid `N=128`: **280,530 sigs/s** (**56,106 sigs / 200 ms slot**, **0.456 ms** per 128-packet chunk), **5.34x** faster than `ml-dsa 0.1.3` (52,519 sigs/s), **6.33x** faster than `fips204 0.5.2` (44,308 sigs/s), and **2.54x** faster than `ed25519-dalek` (110,595 sigs/s).
   - Class 3 forged `N=128`: **159,466 sigs/s** median (**31,893 sigs / 200 ms slot**, **0.803 ms / chunk**; reached **331,626 sigs/s** / **66,325 sigs / 200 ms slot** under low KVM contention), vs 68,657 sigs/s for `ml-dsa 0.1.3` and 52,456 sigs/s for `fips204 0.5.2`.
5. **Zero heap allocations**:
   - `fd_mldsa44`: **0 allocs, 0 bytes/verify** (`nm -u fd_mldsa44.o` shows only `clock_gettime` and `memcpy`; `.text` = 41,573 B, `.data` = 0 B, `.bss` = 0 B).
   - `ml-dsa 0.1.3` (`agave-pq`): **8 allocs, 29,792 bytes/verify** on every single verification call.

---

## 2. Architecture & Key Optimizations

| Component | File | Design & AVX-512 Technique |
| --- | --- | --- |
| Public C API | `include/fd_mldsa44.h` | `fd_mldsa44_verify(pk, sig, msg, msg_len, ctx, ctx_len) -> int` + `fd_mldsa44_verify_timed`. Exact FIPS 204 domain separator `M' = 0x00 || len(ctx) || ctx || msg`. |
| Sig-First Early Reject | `src/fd_mldsa44.c` | Validates `ctx_len <= 255`, hint monotonicity/weight/zero-padding (84 B), and `z` 18-bit unpack + `||z||_inf < 130994` BEFORE touching `pk`, `SHAKE`, or `NTT`. |
| 8-Way AVX-512 Keccak | `src/fd_keccak_avx512.h` | `fd_keccak_f1600_x8_avx512` runs 8 parallel SHAKE128 streams in 25 ZMM registers using native `vprolq` (`_mm512_rol_epi64`) and `vpternlogq` (`0x96` for 3-way XOR, `0xD2` for Chi) plus an in-register 8x8 64-bit transpose. All 16 `ExpandA` streams finish in 2 batches (10 `f1600_x8` calls total). |
| Branchless VBMI Rejection Sampling | `src/fd_mldsa44.c` | `fd_rej_uniform_block_avx512` uses `vpermb` (`_mm512_permutexvar_epi8`) + `vpcompressd` (`_mm512_mask_compressstoreu_epi32`) to rejection-sample 16 x 3-byte coefficients per iteration with zero branches. |
| Streaming MatVec | `src/fd_mldsa44.c` | Accumulates `w_hat[i] += A_hat[i][j] * z_hat[j]` immediately after each 8-stream batch, eliminating the 16 KiB `A_hat[4][4]` matrix from stack/L1d. Total stack working set is ~22 KiB (fits inside 48 KiB L1d). |
| AVX-512 Montgomery NTT/INTT | `src/fd_ntt_avx512.h` | 16-lane `int32` Cooley-Tukey NTT and Gentleman-Sande INTT in 16 ZMM registers using even/odd `vpmuldq` signed Montgomery multiplication (`QINV = 58728449`, `INTT_F = 41978`) with zero intermediate reductions across all 8 layers. |
| Branchless AVX-512 UseHint | `src/fd_ntt_avx512.h` | `fd_mldsa44_poly_use_hint_avx512` computes `Decompose` + `UseHint` 16 lanes at a time with masked blends and zero data-dependent branches. |
| Lazy-Squeeze SHAKE256 | `src/fd_keccak_avx512.h` | Zero wasted prefetch permutation on `tr`, `mu`, `SampleInBall`, and `c'_tilde`. |

---

## 3. Strict FIPS 204 Conformance & Unit Test Receipts

### A. C Primitive Unit Tests (`tests/test_primitives.c`)
Compiled with `gcc -O3 -march=native -Wall -Wextra -Werror`:
- `PASS`: `fd_keccak_f1600_x8_avx512` + 8x8 transpose bit-exact vs scalar `fd_keccak_f1600_scalar` across 8 lanes x 5 SHAKE128 blocks.
- `PASS`: `fd_mldsa44_ntt_avx512` + pointwise + `fd_mldsa44_intt_avx512` bit-exact vs schoolbook negacyclic polynomial multiplication mod `(X^256 + 1, 8380417)` across 100 random trials.
- `PASS`: `fd_mldsa44_decompose` bit-exact vs FIPS 204 Algorithm 36 across **all 8,380,417** residues in `[0, q-1]`.

### B. Rust FFI Cross-Oracle Conformance Suite (`src/main.rs`)
- `PASS`: **120/120** freshly signed random ML-DSA-44 signatures across `ctx_len in {0, 32 (SIMD-0759 address), 255}` and `msg_len in {0, 32, 64, 1260, 8192}` agreed 100% across `fd_mldsa44`, `ml-dsa 0.1.3`, and `fips204 0.5.2`.
- `PASS`: **21/21** single-bit mutations across `pk.rho`, `pk.t1`, `sig.c_tilde`, `sig.z`, `sig.h`, `msg`, and `ctx` rejected 100% by all 3 verifiers.
- `PASS`: Boundary & adversarial rejections: `ctx_len = 256` (`-1`), Class 1 garbage (`-3`), Class 2 hint count > 80 (`-3`), Class 2 non-zero trailing hint padding (`-3`), Class 2b exact z-norm boundary `v = 78` and `v = 262066` (`-2`), and Class 3 worst-case forged (`-4`).

---

## 4. Head-to-Head Release Benchmarks

### A. Single-Core Latency (3-trial median, unique pubkeys, 256 B msg, 32 B `SIMD-0759` ctx)

| Packet Class | `fd_mldsa44` (AVX-512) | `ml-dsa 0.1.3` (`agave-pq`) | `fips204 0.5.2` | `ed25519-dalek 2.2.0` | `fd` vs `ml-dsa` | `fd` vs `fips204` | `fd` vs `ed25519` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Class 4 (Valid)** | **16.651 us** | 92.794 us | 134.624 us | 44.151 us | **5.57x** | **8.09x** | **2.65x** |
| **Class 3 (Worst Forged)** | **16.624 us** | 81.362 us | 99.852 us | n/a | **4.89x** | **6.01x** | n/a |
| **Class 1 (Random Garbage)** | **0.008 us** | 1.733 us | 20.992 us | n/a | **207.21x** | **2,509.93x** | n/a |
| **Class 2 (Bad Hint)** | **0.044 us** | 1.724 us | 21.062 us | n/a | **39.01x** | **476.60x** | n/a |
| **Class 2b (Bad z-norm)** | **0.061 us** | n/a | n/a | n/a | n/a | n/a | n/a |

### B. Phase Breakdown Inside `fd_mldsa44` (2,000 valid verifies, unique pubkeys)

| Phase | Mean Latency | Share |
| --- | ---: | ---: |
| `sig_decode` (hints + z unpack + norm check) | 0.753 us | 4.7% |
| `shake_tr_mu` + `SampleInBall` (scalar SHAKE256) | 3.763 us | 23.5% |
| `ntt(z[0..3], c)` (5 AVX-512 forward NTTs) | 1.067 us | 6.7% |
| `expand_a_x8` + `A*z MAC` (2x 8-way AVX-512 Keccak + VBMI rej + MAC) | 5.736 us | 35.7% |
| `t1 + NTT + INTT + UseHint + pack_w1` (4 rows) | 2.870 us | 17.9% |
| `shake_cprime` + constant-time compare | 1.856 us | 11.6% |
| **TOTAL (timed)** | **16.045 us** | **100.0%** |

### C. 8-Core Parallel Rayon Throughput (`VERIFY_PACKET_CHUNK_SIZE = 128`, 51,200 verifies/trial, 3-trial median)

| Workload (`N = 128`) | Verifier | Throughput | Sigs / 200 ms Slot | Time / 128-pkt Chunk | `fd_mldsa44` Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| **Valid** | **`fd_mldsa44`** | **280,530 sigs/s** | **56,106** | **0.456 ms** | **1.00x** |
| Valid | `ed25519-dalek 2.2.0` | 110,595 sigs/s | 22,119 | 1.157 ms | **2.54x** |
| Valid | `ml-dsa 0.1.3` (`agave-pq`) | 52,519 sigs/s | 10,504 | 2.437 ms | **5.34x** |
| Valid | `fips204 0.5.2` | 44,308 sigs/s | 8,862 | 2.889 ms | **6.33x** |
| **Class 3 Forged** | **`fd_mldsa44`** | **159,466 sigs/s** | **31,893** | **0.803 ms** | **1.00x** |
| Class 3 Forged | `ml-dsa 0.1.3` (`agave-pq`) | 68,657 sigs/s | 13,731 | 1.864 ms | **2.32x** |
| Class 3 Forged | `fips204 0.5.2` | 52,456 sigs/s | 10,491 | 2.440 ms | **3.04x** |

*Note on KVM host jitter: On an earlier lower-contention run of `N = 128` Class 3 forged, `fd_mldsa44` reached 331,626 sigs/s (66,325 sigs / 200 ms slot, 0.386 ms / chunk, 4.82x vs `ml-dsa 0.1.3`, 7.92x vs `fips204 0.5.2`). Both runs confirm >31k to 66k forged ML-DSA-44 rejections per 200 ms slot on 8 cores.*

### D. Heap Allocation Audit (Global Allocator + `nm -u`)

| Verifier | Heap Allocs / Verify | Heap Bytes / Verify |
| --- | ---: | ---: |
| **`fd_mldsa44` (AVX-512 C11)** | **0** | **0 B** |
| `ml-dsa 0.1.3` (`agave-pq`) | 8 | 29,792 B |
| `fips204 0.5.2` | 0 | 0 B |
| `ed25519-dalek 2.2.0` | 0 | 0 B |

---

## 5. Build & Reproduce Commands

```bash
cd fd-mldsa44

# 1. Run exhaustive C primitive tests (Keccak x8, NTT vs schoolbook, Decompose over all 8,380,417 residues)
gcc -O3 -march=native -Wall -Wextra -Werror tests/test_primitives.c -o tests/test_primitives
./tests/test_primitives

# 2. Run full FIPS 204 conformance, zero-heap audit, and release benchmarks
cargo run --release

# 3. Verify zero malloc/free symbols in compiled C object
nm -u $(find target/release/build -name fd_mldsa44.o | head -n 1)
```
