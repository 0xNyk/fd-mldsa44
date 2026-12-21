# fd-mldsa44

Zero-heap, AVX-512 C11 FIPS 204 ML-DSA-44 signature verifier designed for Solana TPU `sigverify` (`SIMD-0759` / `SIMD-0772`), paired with a Rust FFI conformance and benchmark harness against `ml-dsa 0.1.3`, `fips204 0.5.2`, and `ed25519-dalek 2.2.0`.

Companion DoS benchmark repo: [0xNyk/solana-pq-sigverify-dos](https://github.com/0xNyk/solana-pq-sigverify-dos).

## Headline Receipts

Measured on an 8-core Intel Xeon Emerald Rapids (AVX-512, KVM), `gcc 14.2.0` (`-O3 -march=native`), `rustc 1.99.1` (`--release`, thin LTO), 256 B message, 32 B `SIMD-0759` context (`ctx = address`), unique pubkeys, 200 ms Solana slots (5 slots/sec), Agave `VERIFY_PACKET_CHUNK_SIZE = 128`:

| Metric | `fd_mldsa44` (AVX-512 C11) | `ml-dsa 0.1.3` | `fips204 0.5.2` | `ed25519-dalek 2.2.0` |
| --- | ---: | ---: | ---: | ---: |
| Valid verify (1-core) | **15.76 us** | 84.86 us (5.39x slower) | 101.73 us (6.46x slower) | 42.17 us (2.68x slower) |
| Class 3 worst-case forged (1-core) | **15.65 us** | 80.13 us (5.12x slower) | 113.28 us (7.24x slower) | n/a |
| Class 1 random garbage reject | **8 ns** | 1.79 us (214x slower) | 21.97 us (2,629x slower) | n/a |
| Heap allocations / verify | **0 allocs, 0 B** | 8 allocs, 29,792 B | 0 allocs, 0 B | 0 allocs, 0 B |
| 8-core valid throughput (N=128) | **371,490 sigs/s** (74,298 / 200 ms slot) | 80,341 sigs/s (16,068 / slot) | 59,309 sigs/s (11,862 / slot) | 156,131 sigs/s (31,226 / slot) |
| 8-core Class 3 forged (N=128) | **265,618 sigs/s** (53,124 / 200 ms slot) | 83,415 sigs/s (16,683 / slot) | 53,126 sigs/s (10,625 / slot) | n/a |

## Architecture

- **8-way AVX-512 Keccak-f[1600]** (`src/fd_keccak_avx512.h`) for batched `ExpandA` (2 calls instead of 16 serial SHAKE128 streams).
- **16-lane AVX-512 `i32` NTT / INTT** (`src/fd_ntt_avx512.h`) and branchless `Decompose` + `UseHint`.
- **Zero heap allocations**: `nm -u fd_mldsa44.o` shows only `clock_gettime` and `memcpy`.
- **Conformance**: 120/120 valid signatures (`ctx` in `{0, 32, 255}`, `msg` in `{0, 32, 64, 1260, 8192}`) and 21/21 single-bit mutations agree 100% with `ml-dsa 0.1.3` and `fips204 0.5.2`; `Decompose` is bit-exact across all 8,380,417 residues mod `q`.

## Build & Reproduce

```bash
# 1. Run C primitive tests (Keccak x8, NTT vs schoolbook, exhaustive Decompose)
gcc -O3 -march=native -Wall -Wextra -Werror tests/test_primitives.c -o tests/test_primitives
./tests/test_primitives

# 2. Run FIPS 204 conformance, global allocator audit, and release benchmarks (requires rustc >= 1.89)
cargo run --release
```

See [REPORT.md](./REPORT.md) for the full phase breakdown and methodology.
