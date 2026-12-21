use std::os::raw::c_int;

pub const FD_MLDSA44_PK_SZ: usize = 1312;
pub const FD_MLDSA44_SIG_SZ: usize = 2420;

pub const FD_MLDSA44_SUCCESS: i32 = 0;
pub const FD_MLDSA44_ERR_CTX_LEN: i32 = -1;
pub const FD_MLDSA44_ERR_Z_NORM: i32 = -2;
pub const FD_MLDSA44_ERR_HINT: i32 = -3;
pub const FD_MLDSA44_ERR_COMMIT: i32 = -4;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct FdMldsa44Timings {
    pub ns_sig_decode: u64,
    pub ns_shake_tr_mu: u64,
    pub ns_ntt_z_c: u64,
    pub ns_expand_a_mac: u64,
    pub ns_t1_intt_hint: u64,
    pub ns_shake_cprime: u64,
    pub ns_total: u64,
}

extern "C" {
    fn fd_mldsa44_verify(
        pk: *const u8,
        sig: *const u8,
        msg: *const u8,
        msg_len: usize,
        ctx: *const u8,
        ctx_len: usize,
    ) -> c_int;

    fn fd_mldsa44_verify_timed(
        pk: *const u8,
        sig: *const u8,
        msg: *const u8,
        msg_len: usize,
        ctx: *const u8,
        ctx_len: usize,
        timings: *mut FdMldsa44Timings,
    ) -> c_int;
}

#[inline]
pub fn verify(pk: &[u8; FD_MLDSA44_PK_SZ], sig: &[u8; FD_MLDSA44_SIG_SZ], msg: &[u8], ctx: &[u8]) -> i32 {
    unsafe {
        fd_mldsa44_verify(
            pk.as_ptr(),
            sig.as_ptr(),
            msg.as_ptr(),
            msg.len(),
            ctx.as_ptr(),
            ctx.len(),
        )
    }
}

#[inline]
pub fn verify_timed(
    pk: &[u8; FD_MLDSA44_PK_SZ],
    sig: &[u8; FD_MLDSA44_SIG_SZ],
    msg: &[u8],
    ctx: &[u8],
) -> (i32, FdMldsa44Timings) {
    let mut t = FdMldsa44Timings::default();
    let rc = unsafe {
        fd_mldsa44_verify_timed(
            pk.as_ptr(),
            sig.as_ptr(),
            msg.as_ptr(),
            msg.len(),
            ctx.as_ptr(),
            ctx.len(),
            &mut t as *mut FdMldsa44Timings,
        )
    };
    (rc, t)
}
