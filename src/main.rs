use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use ed25519_dalek::{
    Signature as EdSignature, Signer as EdSigner, SigningKey as EdSigningKey,
    Verifier as EdVerifier, VerifyingKey as EdVerifyingKey,
};
use fd_mldsa44::{
    verify as fd_verify, verify_timed as fd_verify_timed, FdMldsa44Timings,
    FD_MLDSA44_ERR_COMMIT, FD_MLDSA44_ERR_CTX_LEN, FD_MLDSA44_ERR_HINT, FD_MLDSA44_ERR_Z_NORM,
    FD_MLDSA44_PK_SZ, FD_MLDSA44_SIG_SZ, FD_MLDSA44_SUCCESS,
};
use fips204::ml_dsa_44 as fips_mldsa44;
use fips204::traits::{SerDes as FipsSerDes, Verifier as FipsVerifier};
use ml_dsa::{
    EncodedVerifyingKey, MlDsa44, Signature as MlSignature, SigningKey as MlSigningKey,
    VerifyingKey as MlVerifyingKey,
};
use rayon::prelude::*;

struct CountingAlloc;
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn reset_alloc_counters() {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
}

fn read_alloc_counters() -> (usize, usize) {
    (
        ALLOC_COUNT.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

#[derive(Clone)]
struct FastRng {
    s: [u64; 4],
}

impl FastRng {
    fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut s = [0u64; 4];
        for slot in &mut s {
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            *slot = z ^ (z >> 31);
            z = z.wrapping_add(0x9e3779b97f4a7c15);
        }
        Self { s }
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }
    #[inline]
    fn fill_bytes(&mut self, dst: &mut [u8]) {
        let mut i = 0;
        while i + 8 <= dst.len() {
            dst[i..i + 8].copy_from_slice(&self.next_u64().to_le_bytes());
            i += 8;
        }
        if i < dst.len() {
            let tail = self.next_u64().to_le_bytes();
            let rem = dst.len() - i;
            dst[i..].copy_from_slice(&tail[..rem]);
        }
    }
}

#[derive(Clone)]
struct Packet {
    pk: [u8; FD_MLDSA44_PK_SZ],
    sig: [u8; FD_MLDSA44_SIG_SZ],
    msg: Vec<u8>,
    ctx: Vec<u8>,
}

#[derive(Clone)]
struct EdPacket {
    pk: [u8; 32],
    sig: [u8; 64],
    msg: [u8; 256],
}

#[inline]
fn pack_four_18bit(out: &mut [u8], c0: u32, c1: u32, c2: u32, c3: u32) {
    out[0] = (c0 & 0xFF) as u8;
    out[1] = ((c0 >> 8) & 0xFF) as u8;
    out[2] = (((c0 >> 16) & 0x03) | ((c1 & 0x3F) << 2)) as u8;
    out[3] = ((c1 >> 6) & 0xFF) as u8;
    out[4] = (((c1 >> 14) & 0x0F) | ((c2 & 0x0F) << 4)) as u8;
    out[5] = ((c2 >> 4) & 0xFF) as u8;
    out[6] = (((c2 >> 12) & 0x3F) | ((c3 & 0x03) << 6)) as u8;
    out[7] = ((c3 >> 2) & 0xFF) as u8;
    out[8] = ((c3 >> 10) & 0xFF) as u8;
}

fn craft_class3_forged(sig: &mut [u8; FD_MLDSA44_SIG_SZ], rng: &mut FastRng) {
    rng.fill_bytes(&mut sig[0..32]);
    let z_bytes = &mut sig[32..2336];
    for chunk in z_bytes.chunks_exact_mut(9) {
        let mut c = [0u32; 4];
        for v in &mut c {
            // Valid range 79..=262065
            *v = 79 + (rng.next_u64() as u32 % (262065 - 79 + 1));
        }
        pack_four_18bit(chunk, c[0], c[1], c[2], c[3]);
    }
    // 80 valid monotonic hints (20 per polynomial)
    let h = &mut sig[2336..2420];
    for poly in 0..4 {
        for j in 0..20 {
            h[poly * 20 + j] = (j * 12) as u8;
        }
    }
    h[80] = 20;
    h[81] = 40;
    h[82] = 60;
    h[83] = 80;
}

fn craft_class1_garbage(sig: &mut [u8; FD_MLDSA44_SIG_SZ], rng: &mut FastRng) {
    rng.fill_bytes(sig);
    sig[32] = 0;
    sig[33] = 0;
    sig[34] &= 0xFC;
    sig[2419] = 255;
}

fn craft_class2_bad_hint(sig: &mut [u8; FD_MLDSA44_SIG_SZ], rng: &mut FastRng) {
    craft_class3_forged(sig, rng);
    sig[2336 + 83] = 81; // > omega = 80
}

fn craft_class2b_bad_z(sig: &mut [u8; FD_MLDSA44_SIG_SZ], rng: &mut FastRng) {
    craft_class3_forged(sig, rng);
    // Exact boundary failure: v0 = 78 -> z0 = gamma1 - 78 = 130994 (must be < 130994)
    pack_four_18bit(&mut sig[32..41], 78, 1000, 1000, 1000);
}

#[inline]
fn verify_agave_pq(pkt: &Packet) -> bool {
    let Ok(sig) = MlSignature::<MlDsa44>::try_from(pkt.sig.as_slice()) else {
        return false;
    };
    let enc_pk = EncodedVerifyingKey::<MlDsa44>::from(pkt.pk);
    let vk = MlVerifyingKey::<MlDsa44>::decode(&enc_pk);
    vk.verify_with_context(&pkt.msg, &pkt.ctx, &sig)
}

#[inline]
fn verify_fips204(pkt: &Packet) -> bool {
    let Ok(pk) = fips_mldsa44::PublicKey::try_from_bytes(pkt.pk) else {
        return false;
    };
    pk.verify(&pkt.msg, &pkt.sig, &pkt.ctx)
}

#[inline]
fn verify_ed25519(pkt: &EdPacket) -> bool {
    let Ok(vk) = EdVerifyingKey::from_bytes(&pkt.pk) else {
        return false;
    };
    let sig = EdSignature::from_bytes(&pkt.sig);
    vk.verify(&pkt.msg, &sig).is_ok()
}

fn make_valid_packet(rng: &mut FastRng, msg_len: usize, ctx_len: usize) -> Packet {
    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);
    let kp = MlSigningKey::<MlDsa44>::from_seed(&seed.into());
    let pk: [u8; FD_MLDSA44_PK_SZ] = kp.expanded_key().verifying_key().encode().into();

    let mut msg = vec![0u8; msg_len];
    rng.fill_bytes(&mut msg);
    let mut ctx = vec![0u8; ctx_len];
    rng.fill_bytes(&mut ctx);

    let sig = kp
        .expanded_key()
        .sign_deterministic(&msg, &ctx)
        .expect("sign_deterministic");
    let sig_bytes: [u8; FD_MLDSA44_SIG_SZ] = sig.encode().into();
    Packet {
        pk,
        sig: sig_bytes,
        msg,
        ctx,
    }
}

fn run_conformance_suite() {
    println!("=== 1. STRICT FIPS 204 CONFORMANCE & ADVERSARIAL SUITE ===");
    let mut rng = FastRng::new(0xC0FFEE_2026_1221);

    let ctx_lens = [0usize, 32, 255];
    let msg_lens = [0usize, 32, 64, 1260, 8192];
    let mut valid_passed = 0usize;

    // 8 signatures per (ctx_len, msg_len) pair = 120 freshly signed random ML-DSA-44 sigs
    for &cl in &ctx_lens {
        for &ml in &msg_lens {
            for _ in 0..8 {
                let pkt = make_valid_packet(&mut rng, ml, cl);
                let rc_fd = fd_verify(&pkt.pk, &pkt.sig, &pkt.msg, &pkt.ctx);
                let ok_ml = verify_agave_pq(&pkt);
                let ok_fp = verify_fips204(&pkt);
                assert_eq!(
                    rc_fd, FD_MLDSA44_SUCCESS,
                    "fd_mldsa44 rejected valid sig (ctx_len={cl}, msg_len={ml}): rc={rc_fd}"
                );
                assert!(ok_ml, "ml-dsa 0.1.3 rejected valid sig");
                assert!(ok_fp, "fips204 0.5.2 rejected valid sig");
                valid_passed += 1;
            }
        }
    }
    println!(
        "PASS: {valid_passed}/{valid_passed} freshly signed ML-DSA-44 signatures (ctx in {{0,32,255}}, msg in {{0,32,64,1260,8192}}) agreed 100% across fd_mldsa44, ml-dsa 0.1.3, fips204 0.5.2"
    );

    // Bit-flip mutation tests on EVERY section of pk, sig, msg, ctx
    let base = make_valid_packet(&mut rng, 256, 32);
    let mut mutation_tests = 0usize;

    for &idx in &[0usize, 15, 31, 32, 500, 1311] {
        let mut p = base.clone();
        p.pk[idx] ^= 0x01;
        assert_ne!(fd_verify(&p.pk, &p.sig, &p.msg, &p.ctx), 0, "pk[{idx}] flip accepted");
        assert!(!verify_agave_pq(&p));
        assert!(!verify_fips204(&p));
        mutation_tests += 1;
    }
    for &idx in &[0usize, 16, 31, 32, 1000, 2335, 2336, 2400, 2419] {
        let mut p = base.clone();
        p.sig[idx] ^= 0x01;
        assert_ne!(fd_verify(&p.pk, &p.sig, &p.msg, &p.ctx), 0, "sig[{idx}] flip accepted");
        assert!(!verify_agave_pq(&p));
        assert!(!verify_fips204(&p));
        mutation_tests += 1;
    }
    for &idx in &[0usize, 128, 255] {
        let mut p = base.clone();
        p.msg[idx] ^= 0x01;
        assert_ne!(fd_verify(&p.pk, &p.sig, &p.msg, &p.ctx), 0, "msg[{idx}] flip accepted");
        assert!(!verify_agave_pq(&p));
        assert!(!verify_fips204(&p));
        mutation_tests += 1;
    }
    for &idx in &[0usize, 15, 31] {
        let mut p = base.clone();
        p.ctx[idx] ^= 0x01;
        assert_ne!(fd_verify(&p.pk, &p.sig, &p.msg, &p.ctx), 0, "ctx[{idx}] flip accepted");
        assert!(!verify_agave_pq(&p));
        assert!(!verify_fips204(&p));
        mutation_tests += 1;
    }
    println!("PASS: {mutation_tests}/{mutation_tests} single-bit mutations across pk/sig/msg/ctx rejected 100% by all 3 verifiers");

    // Boundary & adversarial class tests
    let long_ctx = vec![0xAAu8; 256];
    assert_eq!(
        fd_verify(&base.pk, &base.sig, &base.msg, &long_ctx),
        FD_MLDSA44_ERR_CTX_LEN
    );

    let mut sig_c1 = [0u8; FD_MLDSA44_SIG_SZ];
    craft_class1_garbage(&mut sig_c1, &mut rng);
    assert_eq!(
        fd_verify(&base.pk, &sig_c1, &base.msg, &base.ctx),
        FD_MLDSA44_ERR_HINT
    );

    let mut sig_c2 = [0u8; FD_MLDSA44_SIG_SZ];
    craft_class2_bad_hint(&mut sig_c2, &mut rng);
    assert_eq!(
        fd_verify(&base.pk, &sig_c2, &base.msg, &base.ctx),
        FD_MLDSA44_ERR_HINT
    );

    // Non-zero trailing padding in hint vector
    let mut sig_c2_pad = [0u8; FD_MLDSA44_SIG_SZ];
    craft_class3_forged(&mut sig_c2_pad, &mut rng);
    sig_c2_pad[2336 + 80] = 0;
    sig_c2_pad[2336 + 81] = 0;
    sig_c2_pad[2336 + 82] = 0;
    sig_c2_pad[2336 + 83] = 0;
    sig_c2_pad[2336 + 5] = 1; // non-zero trailing byte
    assert_eq!(
        fd_verify(&base.pk, &sig_c2_pad, &base.msg, &base.ctx),
        FD_MLDSA44_ERR_HINT
    );

    // Exact z-norm boundary (v = 78 and v = 262066)
    let mut sig_c2b = [0u8; FD_MLDSA44_SIG_SZ];
    craft_class2b_bad_z(&mut sig_c2b, &mut rng);
    assert_eq!(
        fd_verify(&base.pk, &sig_c2b, &base.msg, &base.ctx),
        FD_MLDSA44_ERR_Z_NORM
    );
    pack_four_18bit(&mut sig_c2b[32..41], 262066, 1000, 1000, 1000);
    assert_eq!(
        fd_verify(&base.pk, &sig_c2b, &base.msg, &base.ctx),
        FD_MLDSA44_ERR_Z_NORM
    );

    // Class 3 worst-case forged
    let mut sig_c3 = [0u8; FD_MLDSA44_SIG_SZ];
    craft_class3_forged(&mut sig_c3, &mut rng);
    assert_eq!(
        fd_verify(&base.pk, &sig_c3, &base.msg, &base.ctx),
        FD_MLDSA44_ERR_COMMIT
    );
    println!("PASS: ctx_len=256, Class 1, Class 2 (count/padding), Class 2b (exact z-norm boundary), Class 3 forged all returned exact error codes\n");
}

fn run_heap_audit() {
    println!("=== 2. HEAP ALLOCATION AUDIT (PER VERIFY) ===");
    let mut rng = FastRng::new(0xA110C);
    let pkt = make_valid_packet(&mut rng, 256, 32);

    let mut sk_bytes = [0u8; 32];
    rng.fill_bytes(&mut sk_bytes);
    let ed_sk = EdSigningKey::from_bytes(&sk_bytes);
    let mut msg = [0u8; 256];
    rng.fill_bytes(&mut msg);
    let ed_sig = ed_sk.sign(&msg);
    let ed_pkt = EdPacket {
        pk: ed_sk.verifying_key().to_bytes(),
        sig: ed_sig.to_bytes(),
        msg,
    };

    reset_alloc_counters();
    let rc = black_box(fd_verify(&pkt.pk, &pkt.sig, &pkt.msg, &pkt.ctx));
    let (c_fd, b_fd) = read_alloc_counters();
    assert_eq!(rc, 0);

    reset_alloc_counters();
    let ok_ml = black_box(verify_agave_pq(&pkt));
    let (c_ml, b_ml) = read_alloc_counters();
    assert!(ok_ml);

    reset_alloc_counters();
    let ok_fp = black_box(verify_fips204(&pkt));
    let (c_fp, b_fp) = read_alloc_counters();
    assert!(ok_fp);

    reset_alloc_counters();
    let ok_ed = black_box(verify_ed25519(&ed_pkt));
    let (c_ed, b_ed) = read_alloc_counters();
    assert!(ok_ed);

    println!("  fd_mldsa44 (AVX-512 C11):  {c_fd} allocs, {b_fd} bytes/verify");
    println!("  ml-dsa 0.1.3 (agave-pq):   {c_ml} allocs, {b_ml} bytes/verify");
    println!("  fips204 0.5.2:             {c_fp} allocs, {b_fp} bytes/verify");
    println!("  ed25519-dalek 2.2.0:       {c_ed} allocs, {b_ed} bytes/verify\n");
}

fn bench_single<F: FnMut(usize) -> bool>(iters: usize, warmup: usize, mut f: F) -> f64 {
    for i in 0..warmup {
        black_box(f(i));
    }
    let mut samples = [0.0f64; 3];
    for s in &mut samples {
        let start = Instant::now();
        for i in 0..iters {
            black_box(f(i));
        }
        *s = (start.elapsed().as_secs_f64() * 1e6) / (iters as f64);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[1]
}

fn run_benchmarks() {
    println!("=== 3. SINGLE-CORE LATENCY BENCHMARKS (us/sig, unique pubkeys, 256 B msg, 32 B SIMD-0759 ctx) ===");
    let mut rng = FastRng::new(0xBEEF_4444);
    let n = 128usize;

    let valid_batch: Vec<Packet> = (0..n).map(|_| make_valid_packet(&mut rng, 256, 32)).collect();
    let c1_batch: Vec<Packet> = (0..n)
        .map(|_| {
            let mut pk = [0u8; FD_MLDSA44_PK_SZ];
            rng.fill_bytes(&mut pk);
            let mut sig = [0u8; FD_MLDSA44_SIG_SZ];
            craft_class1_garbage(&mut sig, &mut rng);
            let mut msg = vec![0u8; 256];
            rng.fill_bytes(&mut msg);
            let mut ctx = vec![0u8; 32];
            rng.fill_bytes(&mut ctx);
            Packet { pk, sig, msg, ctx }
        })
        .collect();
    let c2_batch: Vec<Packet> = (0..n)
        .map(|_| {
            let mut pk = [0u8; FD_MLDSA44_PK_SZ];
            rng.fill_bytes(&mut pk);
            let mut sig = [0u8; FD_MLDSA44_SIG_SZ];
            craft_class2_bad_hint(&mut sig, &mut rng);
            let mut msg = vec![0u8; 256];
            rng.fill_bytes(&mut msg);
            let mut ctx = vec![0u8; 32];
            rng.fill_bytes(&mut ctx);
            Packet { pk, sig, msg, ctx }
        })
        .collect();
    let c2b_batch: Vec<Packet> = (0..n)
        .map(|_| {
            let mut pk = [0u8; FD_MLDSA44_PK_SZ];
            rng.fill_bytes(&mut pk);
            let mut sig = [0u8; FD_MLDSA44_SIG_SZ];
            craft_class2b_bad_z(&mut sig, &mut rng);
            let mut msg = vec![0u8; 256];
            rng.fill_bytes(&mut msg);
            let mut ctx = vec![0u8; 32];
            rng.fill_bytes(&mut ctx);
            Packet { pk, sig, msg, ctx }
        })
        .collect();
    let c3_batch: Vec<Packet> = (0..n)
        .map(|_| {
            let mut pk = [0u8; FD_MLDSA44_PK_SZ];
            rng.fill_bytes(&mut pk);
            let mut sig = [0u8; FD_MLDSA44_SIG_SZ];
            craft_class3_forged(&mut sig, &mut rng);
            let mut msg = vec![0u8; 256];
            rng.fill_bytes(&mut msg);
            let mut ctx = vec![0u8; 32];
            rng.fill_bytes(&mut ctx);
            Packet { pk, sig, msg, ctx }
        })
        .collect();
    let ed_batch: Vec<EdPacket> = (0..n)
        .map(|_| {
            let mut sk_b = [0u8; 32];
            rng.fill_bytes(&mut sk_b);
            let sk = EdSigningKey::from_bytes(&sk_b);
            let mut msg = [0u8; 256];
            rng.fill_bytes(&mut msg);
            let sig = sk.sign(&msg);
            EdPacket {
                pk: sk.verifying_key().to_bytes(),
                sig: sig.to_bytes(),
                msg,
            }
        })
        .collect();

    let iters_fast = 20_000usize;
    let iters_full = 2_000usize;

    let fd_valid = bench_single(iters_full * 2, 256, |i| {
        let p = &valid_batch[i % n];
        fd_verify(&p.pk, &p.sig, &p.msg, &p.ctx) == 0
    });
    let ml_valid = bench_single(iters_full, 128, |i| verify_agave_pq(&valid_batch[i % n]));
    let fp_valid = bench_single(iters_full, 128, |i| verify_fips204(&valid_batch[i % n]));
    let ed_valid = bench_single(iters_full * 2, 256, |i| verify_ed25519(&ed_batch[i % n]));

    let fd_c3 = bench_single(iters_full * 2, 256, |i| {
        let p = &c3_batch[i % n];
        fd_verify(&p.pk, &p.sig, &p.msg, &p.ctx) == 0
    });
    let ml_c3 = bench_single(iters_full, 128, |i| verify_agave_pq(&c3_batch[i % n]));
    let fp_c3 = bench_single(iters_full, 128, |i| verify_fips204(&c3_batch[i % n]));

    let fd_c1 = bench_single(iters_fast, 1000, |i| {
        let p = &c1_batch[i % n];
        fd_verify(&p.pk, &p.sig, &p.msg, &p.ctx) == 0
    });
    let ml_c1 = bench_single(iters_fast, 1000, |i| verify_agave_pq(&c1_batch[i % n]));
    let fp_c1 = bench_single(iters_full, 128, |i| verify_fips204(&c1_batch[i % n]));

    let fd_c2 = bench_single(iters_fast, 1000, |i| {
        let p = &c2_batch[i % n];
        fd_verify(&p.pk, &p.sig, &p.msg, &p.ctx) == 0
    });
    let ml_c2 = bench_single(iters_fast, 1000, |i| verify_agave_pq(&c2_batch[i % n]));
    let fp_c2 = bench_single(iters_full, 128, |i| verify_fips204(&c2_batch[i % n]));

    let fd_c2b = bench_single(iters_fast, 1000, |i| {
        let p = &c2b_batch[i % n];
        fd_verify(&p.pk, &p.sig, &p.msg, &p.ctx) == 0
    });

    println!(
        "  Class 4 (Valid):          fd_mldsa44 = {:6.3} us | ml-dsa = {:6.3} us ({:.2}x) | fips204 = {:6.3} us ({:.2}x) | ed25519 = {:6.3} us ({:.2}x)",
        fd_valid, ml_valid, ml_valid / fd_valid, fp_valid, fp_valid / fd_valid, ed_valid, ed_valid / fd_valid
    );
    println!(
        "  Class 3 (Worst Forged):   fd_mldsa44 = {:6.3} us | ml-dsa = {:6.3} us ({:.2}x) | fips204 = {:6.3} us ({:.2}x)",
        fd_c3, ml_c3, ml_c3 / fd_c3, fp_c3, fp_c3 / fd_c3
    );
    println!(
        "  Class 1 (Random Garbage): fd_mldsa44 = {:6.3} us | ml-dsa = {:6.3} us ({:.2}x) | fips204 = {:6.3} us ({:.2}x)",
        fd_c1, ml_c1, ml_c1 / fd_c1, fp_c1, fp_c1 / fd_c1
    );
    println!(
        "  Class 2 (Bad Hint):       fd_mldsa44 = {:6.3} us | ml-dsa = {:6.3} us ({:.2}x) | fips204 = {:6.3} us ({:.2}x)",
        fd_c2, ml_c2, ml_c2 / fd_c2, fp_c2, fp_c2 / fd_c2
    );
    println!("  Class 2b (Bad z-norm):    fd_mldsa44 = {:6.3} us\n", fd_c2b);

    // Phase breakdown inside fd_mldsa44
    println!("=== 4. PHASE BREAKDOWN INSIDE fd_mldsa44 (2,000 valid verifies, unique pubkeys) ===");
    let mut sum = FdMldsa44Timings::default();
    let phase_iters = 2_000usize;
    for i in 0..256 {
        let p = &valid_batch[i % n];
        black_box(fd_verify_timed(&p.pk, &p.sig, &p.msg, &p.ctx));
    }
    for i in 0..phase_iters {
        let p = &valid_batch[i % n];
        let (rc, t) = fd_verify_timed(&p.pk, &p.sig, &p.msg, &p.ctx);
        assert_eq!(rc, 0);
        sum.ns_sig_decode += t.ns_sig_decode;
        sum.ns_shake_tr_mu += t.ns_shake_tr_mu;
        sum.ns_ntt_z_c += t.ns_ntt_z_c;
        sum.ns_expand_a_mac += t.ns_expand_a_mac;
        sum.ns_t1_intt_hint += t.ns_t1_intt_hint;
        sum.ns_shake_cprime += t.ns_shake_cprime;
        sum.ns_total += t.ns_total;
    }
    let f = phase_iters as f64 * 1000.0; // ns -> us
    let tot = sum.ns_total as f64 / f;
    let p_sig = sum.ns_sig_decode as f64 / f;
    let p_tr = sum.ns_shake_tr_mu as f64 / f;
    let p_ntt = sum.ns_ntt_z_c as f64 / f;
    let p_exp = sum.ns_expand_a_mac as f64 / f;
    let p_t1 = sum.ns_t1_intt_hint as f64 / f;
    let p_cp = sum.ns_shake_cprime as f64 / f;
    println!("  sig_decode (hints + z):   {:6.3} us ({:5.1}%)", p_sig, 100.0 * p_sig / tot);
    println!("  shake_tr_mu + SampleBall: {:6.3} us ({:5.1}%)", p_tr, 100.0 * p_tr / tot);
    println!("  ntt(z[0..3], c):          {:6.3} us ({:5.1}%)", p_ntt, 100.0 * p_ntt / tot);
    println!("  expand_a_x8 + A*z MAC:    {:6.3} us ({:5.1}%)", p_exp, 100.0 * p_exp / tot);
    println!("  t1 + NTT + INTT + Hint:   {:6.3} us ({:5.1}%)", p_t1, 100.0 * p_t1 / tot);
    println!("  shake_cprime + ct_eq:     {:6.3} us ({:5.1}%)", p_cp, 100.0 * p_cp / tot);
    println!("  TOTAL (timed):            {:6.3} us (100.0%)\n", tot);

    // 8-core parallel rayon throughput at Agave's VERIFY_PACKET_CHUNK_SIZE = 128
    println!(
        "=== 5. 8-CORE PARALLEL RAYON THROUGHPUT (chunk = 128, threads = {}) ===",
        rayon::current_num_threads()
    );
    let rounds_par = 400usize; // 400 * 128 = 51,200 verifies per trial
    let total_sigs = (rounds_par * n) as f64;

    let bench_par_pkt = |batch: &[Packet], f_v: fn(&Packet) -> bool| -> (f64, f64, f64) {
        // Warmup
        for _ in 0..10 {
            let cnt: usize = batch.par_iter().filter(|p| f_v(p)).count();
            black_box(cnt);
        }
        let mut trial_secs = [0.0f64; 3];
        for ts in &mut trial_secs {
            let start = Instant::now();
            for _ in 0..rounds_par {
                let cnt: usize = batch.par_iter().filter(|p| f_v(p)).count();
                black_box(cnt);
            }
            *ts = start.elapsed().as_secs_f64();
        }
        trial_secs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let secs = trial_secs[1];
        let sps = total_sigs / secs;
        let per_slot = sps * 0.200; // 200 ms slot
        let chunk_ms = (secs / rounds_par as f64) * 1000.0;
        (sps, per_slot, chunk_ms)
    };

    let fd_v_fn: fn(&Packet) -> bool = |p| fd_verify(&p.pk, &p.sig, &p.msg, &p.ctx) == 0;
    let (fd_v_sps, fd_v_slot, fd_v_ms) = bench_par_pkt(&valid_batch, fd_v_fn);
    let (ml_v_sps, ml_v_slot, ml_v_ms) = bench_par_pkt(&valid_batch, verify_agave_pq);
    let (fp_v_sps, fp_v_slot, fp_v_ms) = bench_par_pkt(&valid_batch, verify_fips204);

    let (fd_c3_sps, fd_c3_slot, fd_c3_ms) = bench_par_pkt(&c3_batch, fd_v_fn);
    let (ml_c3_sps, ml_c3_slot, ml_c3_ms) = bench_par_pkt(&c3_batch, verify_agave_pq);
    let (fp_c3_sps, fp_c3_slot, fp_c3_ms) = bench_par_pkt(&c3_batch, verify_fips204);

    // Ed25519 8-core
    for _ in 0..10 {
        let cnt: usize = ed_batch.par_iter().filter(|p| verify_ed25519(p)).count();
        black_box(cnt);
    }
    let mut ed_trials = [0.0f64; 3];
    for ts in &mut ed_trials {
        let start_ed = Instant::now();
        for _ in 0..rounds_par {
            let cnt: usize = ed_batch.par_iter().filter(|p| verify_ed25519(p)).count();
            black_box(cnt);
        }
        *ts = start_ed.elapsed().as_secs_f64();
    }
    ed_trials.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let secs_ed = ed_trials[1];
    let ed_sps = total_sigs / secs_ed;
    let ed_slot = ed_sps * 0.200;
    let ed_ms = (secs_ed / rounds_par as f64) * 1000.0;

    println!("  [Valid N=128]");
    println!("    fd_mldsa44:    {:9.0} sigs/s | {:7.0} sigs/200ms slot | {:5.3} ms/128-pkt chunk", fd_v_sps, fd_v_slot, fd_v_ms);
    println!("    ml-dsa 0.1.3:  {:9.0} sigs/s | {:7.0} sigs/200ms slot | {:5.3} ms/128-pkt chunk  (fd speedup: {:.2}x)", ml_v_sps, ml_v_slot, ml_v_ms, fd_v_sps / ml_v_sps);
    println!("    fips204 0.5.2: {:9.0} sigs/s | {:7.0} sigs/200ms slot | {:5.3} ms/128-pkt chunk  (fd speedup: {:.2}x)", fp_v_sps, fp_v_slot, fp_v_ms, fd_v_sps / fp_v_sps);
    println!("    ed25519-dalek: {:9.0} sigs/s | {:7.0} sigs/200ms slot | {:5.3} ms/128-pkt chunk  (fd vs ed:   {:.2}x)", ed_sps, ed_slot, ed_ms, fd_v_sps / ed_sps);

    println!("  [Class 3 Worst-Case Forged N=128]");
    println!("    fd_mldsa44:    {:9.0} sigs/s | {:7.0} sigs/200ms slot | {:5.3} ms/128-pkt chunk", fd_c3_sps, fd_c3_slot, fd_c3_ms);
    println!("    ml-dsa 0.1.3:  {:9.0} sigs/s | {:7.0} sigs/200ms slot | {:5.3} ms/128-pkt chunk  (fd speedup: {:.2}x)", ml_c3_sps, ml_c3_slot, ml_c3_ms, fd_c3_sps / ml_c3_sps);
    println!("    fips204 0.5.2: {:9.0} sigs/s | {:7.0} sigs/200ms slot | {:5.3} ms/128-pkt chunk  (fd speedup: {:.2}x)", fp_c3_sps, fp_c3_slot, fp_c3_ms, fd_c3_sps / fp_c3_sps);
}

fn main() {
    run_conformance_suite();
    run_heap_audit();
    run_benchmarks();
}
