#ifndef HEADER_FD_KECCAK_AVX512_H
#define HEADER_FD_KECCAK_AVX512_H

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define FD_SHAKE128_RATE (168UL)
#define FD_SHAKE256_RATE (136UL)

static const uint64_t fd_keccak_rc[24] = {
  0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
  0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
  0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
  0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
  0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
  0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
  0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
  0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

static inline uint64_t
fd_rol64( uint64_t x, int n ) {
  return (x << n) | (x >> (64 - n));
}

/* Fast unrolled scalar Keccak-f[1600] (2 rounds per iteration, all 25 lanes in registers) */
static void
fd_keccak_f1600_scalar( uint64_t st[25] ) {
  uint64_t Aba = st[ 0], Abe = st[ 1], Abi = st[ 2], Abo = st[ 3], Abu = st[ 4];
  uint64_t Aga = st[ 5], Age = st[ 6], Agi = st[ 7], Ago = st[ 8], Agu = st[ 9];
  uint64_t Aka = st[10], Ake = st[11], Aki = st[12], Ako = st[13], Aku = st[14];
  uint64_t Ama = st[15], Ame = st[16], Ami = st[17], Amo = st[18], Amu = st[19];
  uint64_t Asa = st[20], Ase = st[21], Asi = st[22], Aso = st[23], Asu = st[24];

  for( int round = 0; round < 24; round += 2 ) {
    uint64_t BCa, BCe, BCi, BCo, BCu;
    uint64_t Da, De, Di, Do, Du;
    uint64_t Eba, Ebe, Ebi, Ebo, Ebu;
    uint64_t Ega, Ege, Egi, Ego, Egu;
    uint64_t Eka, Eke, Eki, Eko, Eku;
    uint64_t Ema, Eme, Emi, Emo, Emu;
    uint64_t Esa, Ese, Esi, Eso, Esu;

    /* Round r */
    BCa = Aba ^ Aga ^ Aka ^ Ama ^ Asa;
    BCe = Abe ^ Age ^ Ake ^ Ame ^ Ase;
    BCi = Abi ^ Agi ^ Aki ^ Ami ^ Asi;
    BCo = Abo ^ Ago ^ Ako ^ Amo ^ Aso;
    BCu = Abu ^ Agu ^ Aku ^ Amu ^ Asu;

    Da = BCu ^ fd_rol64( BCe, 1 );
    De = BCa ^ fd_rol64( BCi, 1 );
    Di = BCe ^ fd_rol64( BCo, 1 );
    Do = BCi ^ fd_rol64( BCu, 1 );
    Du = BCo ^ fd_rol64( BCa, 1 );

    Aba ^= Da; BCa = Aba;
    Age ^= De; BCe = fd_rol64( Age, 44 );
    Aki ^= Di; BCi = fd_rol64( Aki, 43 );
    Amo ^= Do; BCo = fd_rol64( Amo, 21 );
    Asu ^= Du; BCu = fd_rol64( Asu, 14 );
    Eba = BCa ^ ((~BCe) & BCi) ^ fd_keccak_rc[round];
    Ebe = BCe ^ ((~BCi) & BCo);
    Ebi = BCi ^ ((~BCo) & BCu);
    Ebo = BCo ^ ((~BCu) & BCa);
    Ebu = BCu ^ ((~BCa) & BCe);

    Abo ^= Do; BCa = fd_rol64( Abo, 28 );
    Agu ^= Du; BCe = fd_rol64( Agu, 20 );
    Aka ^= Da; BCi = fd_rol64( Aka,  3 );
    Ame ^= De; BCo = fd_rol64( Ame, 45 );
    Asi ^= Di; BCu = fd_rol64( Asi, 61 );
    Ega = BCa ^ ((~BCe) & BCi);
    Ege = BCe ^ ((~BCi) & BCo);
    Egi = BCi ^ ((~BCo) & BCu);
    Ego = BCo ^ ((~BCu) & BCa);
    Egu = BCu ^ ((~BCa) & BCe);

    Abe ^= De; BCa = fd_rol64( Abe,  1 );
    Agi ^= Di; BCe = fd_rol64( Agi,  6 );
    Ako ^= Do; BCi = fd_rol64( Ako, 25 );
    Amu ^= Du; BCo = fd_rol64( Amu,  8 );
    Asa ^= Da; BCu = fd_rol64( Asa, 18 );
    Eka = BCa ^ ((~BCe) & BCi);
    Eke = BCe ^ ((~BCi) & BCo);
    Eki = BCi ^ ((~BCo) & BCu);
    Eko = BCo ^ ((~BCu) & BCa);
    Eku = BCu ^ ((~BCa) & BCe);

    Abu ^= Du; BCa = fd_rol64( Abu, 27 );
    Aga ^= Da; BCe = fd_rol64( Aga, 36 );
    Ake ^= De; BCi = fd_rol64( Ake, 10 );
    Ami ^= Di; BCo = fd_rol64( Ami, 15 );
    Aso ^= Do; BCu = fd_rol64( Aso, 56 );
    Ema = BCa ^ ((~BCe) & BCi);
    Eme = BCe ^ ((~BCi) & BCo);
    Emi = BCi ^ ((~BCo) & BCu);
    Emo = BCo ^ ((~BCu) & BCa);
    Emu = BCu ^ ((~BCa) & BCe);

    Abi ^= Di; BCa = fd_rol64( Abi, 62 );
    Ago ^= Do; BCe = fd_rol64( Ago, 55 );
    Aku ^= Du; BCi = fd_rol64( Aku, 39 );
    Ama ^= Da; BCo = fd_rol64( Ama, 41 );
    Ase ^= De; BCu = fd_rol64( Ase,  2 );
    Esa = BCa ^ ((~BCe) & BCi);
    Ese = BCe ^ ((~BCi) & BCo);
    Esi = BCi ^ ((~BCo) & BCu);
    Eso = BCo ^ ((~BCu) & BCa);
    Esu = BCu ^ ((~BCa) & BCe);

    /* Round r + 1 */
    BCa = Eba ^ Ega ^ Eka ^ Ema ^ Esa;
    BCe = Ebe ^ Ege ^ Eke ^ Eme ^ Ese;
    BCi = Ebi ^ Egi ^ Eki ^ Emi ^ Esi;
    BCo = Ebo ^ Ego ^ Eko ^ Emo ^ Eso;
    BCu = Ebu ^ Egu ^ Eku ^ Emu ^ Esu;

    Da = BCu ^ fd_rol64( BCe, 1 );
    De = BCa ^ fd_rol64( BCi, 1 );
    Di = BCe ^ fd_rol64( BCo, 1 );
    Do = BCi ^ fd_rol64( BCu, 1 );
    Du = BCo ^ fd_rol64( BCa, 1 );

    Eba ^= Da; BCa = Eba;
    Ege ^= De; BCe = fd_rol64( Ege, 44 );
    Eki ^= Di; BCi = fd_rol64( Eki, 43 );
    Emo ^= Do; BCo = fd_rol64( Emo, 21 );
    Esu ^= Du; BCu = fd_rol64( Esu, 14 );
    Aba = BCa ^ ((~BCe) & BCi) ^ fd_keccak_rc[round + 1];
    Abe = BCe ^ ((~BCi) & BCo);
    Abi = BCi ^ ((~BCo) & BCu);
    Abo = BCo ^ ((~BCu) & BCa);
    Abu = BCu ^ ((~BCa) & BCe);

    Ebo ^= Do; BCa = fd_rol64( Ebo, 28 );
    Egu ^= Du; BCe = fd_rol64( Egu, 20 );
    Eka ^= Da; BCi = fd_rol64( Eka,  3 );
    Eme ^= De; BCo = fd_rol64( Eme, 45 );
    Esi ^= Di; BCu = fd_rol64( Esi, 61 );
    Aga = BCa ^ ((~BCe) & BCi);
    Age = BCe ^ ((~BCi) & BCo);
    Agi = BCi ^ ((~BCo) & BCu);
    Ago = BCo ^ ((~BCu) & BCa);
    Agu = BCu ^ ((~BCa) & BCe);

    Ebe ^= De; BCa = fd_rol64( Ebe,  1 );
    Egi ^= Di; BCe = fd_rol64( Egi,  6 );
    Eko ^= Do; BCi = fd_rol64( Eko, 25 );
    Emu ^= Du; BCo = fd_rol64( Emu,  8 );
    Esa ^= Da; BCu = fd_rol64( Esa, 18 );
    Aka = BCa ^ ((~BCe) & BCi);
    Ake = BCe ^ ((~BCi) & BCo);
    Aki = BCi ^ ((~BCo) & BCu);
    Ako = BCo ^ ((~BCu) & BCa);
    Aku = BCu ^ ((~BCa) & BCe);

    Ebu ^= Du; BCa = fd_rol64( Ebu, 27 );
    Ega ^= Da; BCe = fd_rol64( Ega, 36 );
    Eke ^= De; BCi = fd_rol64( Eke, 10 );
    Emi ^= Di; BCo = fd_rol64( Emi, 15 );
    Eso ^= Do; BCu = fd_rol64( Eso, 56 );
    Ama = BCa ^ ((~BCe) & BCi);
    Ame = BCe ^ ((~BCi) & BCo);
    Ami = BCi ^ ((~BCo) & BCu);
    Amo = BCo ^ ((~BCu) & BCa);
    Amu = BCu ^ ((~BCa) & BCe);

    Ebi ^= Di; BCa = fd_rol64( Ebi, 62 );
    Ego ^= Do; BCe = fd_rol64( Ego, 55 );
    Eku ^= Du; BCi = fd_rol64( Eku, 39 );
    Ema ^= Da; BCo = fd_rol64( Ema, 41 );
    Ese ^= De; BCu = fd_rol64( Ese,  2 );
    Asa = BCa ^ ((~BCe) & BCi);
    Ase = BCe ^ ((~BCi) & BCo);
    Asi = BCi ^ ((~BCo) & BCu);
    Aso = BCo ^ ((~BCu) & BCa);
    Asu = BCu ^ ((~BCa) & BCe);
  }

  st[ 0] = Aba; st[ 1] = Abe; st[ 2] = Abi; st[ 3] = Abo; st[ 4] = Abu;
  st[ 5] = Aga; st[ 6] = Age; st[ 7] = Agi; st[ 8] = Ago; st[ 9] = Agu;
  st[10] = Aka; st[11] = Ake; st[12] = Aki; st[13] = Ako; st[14] = Aku;
  st[15] = Ama; st[16] = Ame; st[17] = Ami; st[18] = Amo; st[19] = Amu;
  st[20] = Asa; st[21] = Ase; st[22] = Asi; st[23] = Aso; st[24] = Asu;
}

/* Lazy-squeeze SHAKE256 context (zero extra prefetch permutation) */
typedef struct {
  uint64_t st[25];
  size_t   pos;
} fd_shake256_ctx_t;

static inline void
fd_shake256_init( fd_shake256_ctx_t *ctx ) {
  memset( ctx->st, 0, sizeof(ctx->st) );
  ctx->pos = 0;
}

static inline void
fd_shake256_absorb( fd_shake256_ctx_t *ctx, uint8_t const *in, size_t len ) {
  uint8_t *st_bytes = (uint8_t *)ctx->st;
  size_t pos = ctx->pos;

  /* Finish partial block if pos != 0 */
  if( pos > 0 ) {
    size_t take = FD_SHAKE256_RATE - pos;
    if( len < take ) {
      for( size_t i = 0; i < len; i++ ) st_bytes[pos + i] ^= in[i];
      ctx->pos = pos + len;
      return;
    }
    for( size_t i = 0; i < take; i++ ) st_bytes[pos + i] ^= in[i];
    in  += take;
    len -= take;
    fd_keccak_f1600_scalar( ctx->st );
    pos = 0;
  }

  /* Full 136-byte blocks (17 uint64_t words) */
  while( len >= FD_SHAKE256_RATE ) {
    uint64_t tmp[17];
    memcpy( tmp, in, FD_SHAKE256_RATE );
    for( size_t i = 0; i < 17; i++ ) ctx->st[i] ^= tmp[i];
    fd_keccak_f1600_scalar( ctx->st );
    in  += FD_SHAKE256_RATE;
    len -= FD_SHAKE256_RATE;
  }

  /* Remaining tail bytes */
  for( size_t i = 0; i < len; i++ ) st_bytes[i] ^= in[i];
  ctx->pos = len;
}

/* Finalize SHAKE256: pads with 0x1F / 0x80 and runs exactly ONE permutation.
   Squeeze starts at pos = 0 (no wasted second permutation for <= 136 B output). */
static inline void
fd_shake256_finalize( fd_shake256_ctx_t *ctx ) {
  uint8_t *st_bytes = (uint8_t *)ctx->st;
  st_bytes[ctx->pos] ^= 0x1F;
  st_bytes[FD_SHAKE256_RATE - 1] ^= 0x80;
  fd_keccak_f1600_scalar( ctx->st );
  ctx->pos = 0;
}

/* Lazy squeeze: only permutes when current 136-byte block is exhausted BEFORE reading. */
static inline void
fd_shake256_squeeze( fd_shake256_ctx_t *ctx, uint8_t *out, size_t len ) {
  uint8_t const *st_bytes = (uint8_t const *)ctx->st;
  size_t pos = ctx->pos;

  while( len > 0 ) {
    if( pos == FD_SHAKE256_RATE ) {
      fd_keccak_f1600_scalar( ctx->st );
      pos = 0;
    }
    size_t avail = FD_SHAKE256_RATE - pos;
    size_t take  = (len < avail) ? len : avail;
    memcpy( out, st_bytes + pos, take );
    out += take;
    len -= take;
    pos += take;
  }
  ctx->pos = pos;
}

/* ============================================================================
   8-way AVX-512 Keccak-f[1600] using native vprolq and vpternlogq
   ============================================================================ */

#define XOR3(a, b, c)  _mm512_ternarylogic_epi64((a), (b), (c), 0x96)
#define XOR5(a,b,c,d,e) XOR3(XOR3((a), (b), (c)), (d), (e))
#define CHI(a, b, c)   _mm512_ternarylogic_epi64((a), (b), (c), 0xD2)
#define ROL64(a, n)    _mm512_rol_epi64((a), (n))

static void
fd_keccak_f1600_x8_avx512( __m512i st[25] ) {
  __m512i Aba = st[ 0], Abe = st[ 1], Abi = st[ 2], Abo = st[ 3], Abu = st[ 4];
  __m512i Aga = st[ 5], Age = st[ 6], Agi = st[ 7], Ago = st[ 8], Agu = st[ 9];
  __m512i Aka = st[10], Ake = st[11], Aki = st[12], Ako = st[13], Aku = st[14];
  __m512i Ama = st[15], Ame = st[16], Ami = st[17], Amo = st[18], Amu = st[19];
  __m512i Asa = st[20], Ase = st[21], Asi = st[22], Aso = st[23], Asu = st[24];

  for( int round = 0; round < 24; round += 2 ) {
    __m512i BCa, BCe, BCi, BCo, BCu;
    __m512i Da, De, Di, Do, Du;
    __m512i Eba, Ebe, Ebi, Ebo, Ebu;
    __m512i Ega, Ege, Egi, Ego, Egu;
    __m512i Eka, Eke, Eki, Eko, Eku;
    __m512i Ema, Eme, Emi, Emo, Emu;
    __m512i Esa, Ese, Esi, Eso, Esu;

    /* Round r */
    BCa = XOR5( Aba, Aga, Aka, Ama, Asa );
    BCe = XOR5( Abe, Age, Ake, Ame, Ase );
    BCi = XOR5( Abi, Agi, Aki, Ami, Asi );
    BCo = XOR5( Abo, Ago, Ako, Amo, Aso );
    BCu = XOR5( Abu, Agu, Aku, Amu, Asu );

    Da = _mm512_xor_si512( BCu, ROL64( BCe, 1 ) );
    De = _mm512_xor_si512( BCa, ROL64( BCi, 1 ) );
    Di = _mm512_xor_si512( BCe, ROL64( BCo, 1 ) );
    Do = _mm512_xor_si512( BCi, ROL64( BCu, 1 ) );
    Du = _mm512_xor_si512( BCo, ROL64( BCa, 1 ) );

    Aba = _mm512_xor_si512( Aba, Da ); BCa = Aba;
    Age = _mm512_xor_si512( Age, De ); BCe = ROL64( Age, 44 );
    Aki = _mm512_xor_si512( Aki, Di ); BCi = ROL64( Aki, 43 );
    Amo = _mm512_xor_si512( Amo, Do ); BCo = ROL64( Amo, 21 );
    Asu = _mm512_xor_si512( Asu, Du ); BCu = ROL64( Asu, 14 );
    Eba = _mm512_xor_si512( CHI( BCa, BCe, BCi ), _mm512_set1_epi64( (long long)fd_keccak_rc[round] ) );
    Ebe = CHI( BCe, BCi, BCo );
    Ebi = CHI( BCi, BCo, BCu );
    Ebo = CHI( BCo, BCu, BCa );
    Ebu = CHI( BCu, BCa, BCe );

    Abo = _mm512_xor_si512( Abo, Do ); BCa = ROL64( Abo, 28 );
    Agu = _mm512_xor_si512( Agu, Du ); BCe = ROL64( Agu, 20 );
    Aka = _mm512_xor_si512( Aka, Da ); BCi = ROL64( Aka,  3 );
    Ame = _mm512_xor_si512( Ame, De ); BCo = ROL64( Ame, 45 );
    Asi = _mm512_xor_si512( Asi, Di ); BCu = ROL64( Asi, 61 );
    Ega = CHI( BCa, BCe, BCi );
    Ege = CHI( BCe, BCi, BCo );
    Egi = CHI( BCi, BCo, BCu );
    Ego = CHI( BCo, BCu, BCa );
    Egu = CHI( BCu, BCa, BCe );

    Abe = _mm512_xor_si512( Abe, De ); BCa = ROL64( Abe,  1 );
    Agi = _mm512_xor_si512( Agi, Di ); BCe = ROL64( Agi,  6 );
    Ako = _mm512_xor_si512( Ako, Do ); BCi = ROL64( Ako, 25 );
    Amu = _mm512_xor_si512( Amu, Du ); BCo = ROL64( Amu,  8 );
    Asa = _mm512_xor_si512( Asa, Da ); BCu = ROL64( Asa, 18 );
    Eka = CHI( BCa, BCe, BCi );
    Eke = CHI( BCe, BCi, BCo );
    Eki = CHI( BCi, BCo, BCu );
    Eko = CHI( BCo, BCu, BCa );
    Eku = CHI( BCu, BCa, BCe );

    Abu = _mm512_xor_si512( Abu, Du ); BCa = ROL64( Abu, 27 );
    Aga = _mm512_xor_si512( Aga, Da ); BCe = ROL64( Aga, 36 );
    Ake = _mm512_xor_si512( Ake, De ); BCi = ROL64( Ake, 10 );
    Ami = _mm512_xor_si512( Ami, Di ); BCo = ROL64( Ami, 15 );
    Aso = _mm512_xor_si512( Aso, Do ); BCu = ROL64( Aso, 56 );
    Ema = CHI( BCa, BCe, BCi );
    Eme = CHI( BCe, BCi, BCo );
    Emi = CHI( BCi, BCo, BCu );
    Emo = CHI( BCo, BCu, BCa );
    Emu = CHI( BCu, BCa, BCe );

    Abi = _mm512_xor_si512( Abi, Di ); BCa = ROL64( Abi, 62 );
    Ago = _mm512_xor_si512( Ago, Do ); BCe = ROL64( Ago, 55 );
    Aku = _mm512_xor_si512( Aku, Du ); BCi = ROL64( Aku, 39 );
    Ama = _mm512_xor_si512( Ama, Da ); BCo = ROL64( Ama, 41 );
    Ase = _mm512_xor_si512( Ase, De ); BCu = ROL64( Ase,  2 );
    Esa = CHI( BCa, BCe, BCi );
    Ese = CHI( BCe, BCi, BCo );
    Esi = CHI( BCi, BCo, BCu );
    Eso = CHI( BCo, BCu, BCa );
    Esu = CHI( BCu, BCa, BCe );

    /* Round r + 1 */
    BCa = XOR5( Eba, Ega, Eka, Ema, Esa );
    BCe = XOR5( Ebe, Ege, Eke, Eme, Ese );
    BCi = XOR5( Ebi, Egi, Eki, Emi, Esi );
    BCo = XOR5( Ebo, Ego, Eko, Emo, Eso );
    BCu = XOR5( Ebu, Egu, Eku, Emu, Esu );

    Da = _mm512_xor_si512( BCu, ROL64( BCe, 1 ) );
    De = _mm512_xor_si512( BCa, ROL64( BCi, 1 ) );
    Di = _mm512_xor_si512( BCe, ROL64( BCo, 1 ) );
    Do = _mm512_xor_si512( BCi, ROL64( BCu, 1 ) );
    Du = _mm512_xor_si512( BCo, ROL64( BCa, 1 ) );

    Eba = _mm512_xor_si512( Eba, Da ); BCa = Eba;
    Ege = _mm512_xor_si512( Ege, De ); BCe = ROL64( Ege, 44 );
    Eki = _mm512_xor_si512( Eki, Di ); BCi = ROL64( Eki, 43 );
    Emo = _mm512_xor_si512( Emo, Do ); BCo = ROL64( Emo, 21 );
    Esu = _mm512_xor_si512( Esu, Du ); BCu = ROL64( Esu, 14 );
    Aba = _mm512_xor_si512( CHI( BCa, BCe, BCi ), _mm512_set1_epi64( (long long)fd_keccak_rc[round + 1] ) );
    Abe = CHI( BCe, BCi, BCo );
    Abi = CHI( BCi, BCo, BCu );
    Abo = CHI( BCo, BCu, BCa );
    Abu = CHI( BCu, BCa, BCe );

    Ebo = _mm512_xor_si512( Ebo, Do ); BCa = ROL64( Ebo, 28 );
    Egu = _mm512_xor_si512( Egu, Du ); BCe = ROL64( Egu, 20 );
    Eka = _mm512_xor_si512( Eka, Da ); BCi = ROL64( Eka,  3 );
    Eme = _mm512_xor_si512( Eme, De ); BCo = ROL64( Eme, 45 );
    Esi = _mm512_xor_si512( Esi, Di ); BCu = ROL64( Esi, 61 );
    Aga = CHI( BCa, BCe, BCi );
    Age = CHI( BCe, BCi, BCo );
    Agi = CHI( BCi, BCo, BCu );
    Ago = CHI( BCo, BCu, BCa );
    Agu = CHI( BCu, BCa, BCe );

    Ebe = _mm512_xor_si512( Ebe, De ); BCa = ROL64( Ebe,  1 );
    Egi = _mm512_xor_si512( Egi, Di ); BCe = ROL64( Egi,  6 );
    Eko = _mm512_xor_si512( Eko, Do ); BCi = ROL64( Eko, 25 );
    Emu = _mm512_xor_si512( Emu, Du ); BCo = ROL64( Emu,  8 );
    Esa = _mm512_xor_si512( Esa, Da ); BCu = ROL64( Esa, 18 );
    Aka = CHI( BCa, BCe, BCi );
    Ake = CHI( BCe, BCi, BCo );
    Aki = CHI( BCi, BCo, BCu );
    Ako = CHI( BCo, BCu, BCa );
    Aku = CHI( BCu, BCa, BCe );

    Ebu = _mm512_xor_si512( Ebu, Du ); BCa = ROL64( Ebu, 27 );
    Ega = _mm512_xor_si512( Ega, Da ); BCe = ROL64( Ega, 36 );
    Eke = _mm512_xor_si512( Eke, De ); BCi = ROL64( Eke, 10 );
    Emi = _mm512_xor_si512( Emi, Di ); BCo = ROL64( Emi, 15 );
    Eso = _mm512_xor_si512( Eso, Do ); BCu = ROL64( Eso, 56 );
    Ama = CHI( BCa, BCe, BCi );
    Ame = CHI( BCe, BCi, BCo );
    Ami = CHI( BCi, BCo, BCu );
    Amo = CHI( BCo, BCu, BCa );
    Amu = CHI( BCu, BCa, BCe );

    Ebi = _mm512_xor_si512( Ebi, Di ); BCa = ROL64( Ebi, 62 );
    Ego = _mm512_xor_si512( Ego, Do ); BCe = ROL64( Ego, 55 );
    Eku = _mm512_xor_si512( Eku, Du ); BCi = ROL64( Eku, 39 );
    Ema = _mm512_xor_si512( Ema, Da ); BCo = ROL64( Ema, 41 );
    Ese = _mm512_xor_si512( Ese, De ); BCu = ROL64( Ese,  2 );
    Asa = CHI( BCa, BCe, BCi );
    Ase = CHI( BCe, BCi, BCo );
    Asi = CHI( BCi, BCo, BCu );
    Aso = CHI( BCo, BCu, BCa );
    Asu = CHI( BCu, BCa, BCe );
  }

  st[ 0] = Aba; st[ 1] = Abe; st[ 2] = Abi; st[ 3] = Abo; st[ 4] = Abu;
  st[ 5] = Aga; st[ 6] = Age; st[ 7] = Agi; st[ 8] = Ago; st[ 9] = Agu;
  st[10] = Aka; st[11] = Ake; st[12] = Aki; st[13] = Ako; st[14] = Aku;
  st[15] = Ama; st[16] = Ame; st[17] = Ami; st[18] = Amo; st[19] = Amu;
  st[20] = Asa; st[21] = Ase; st[22] = Asi; st[23] = Aso; st[24] = Asu;
}

#undef XOR3
#undef XOR5
#undef CHI
#undef ROL64

/* Transpose 8x8 matrix of 64-bit words in AVX-512 registers:
   in[w] holds word w across lanes 0..7 -> out[lane] holds words 0..7 for lane. */
static inline void
fd_transpose_8x8_u64( __m512i const in[8], __m512i out[8] ) {
  __m512i t0 = _mm512_unpacklo_epi64( in[0], in[1] );
  __m512i t1 = _mm512_unpackhi_epi64( in[0], in[1] );
  __m512i t2 = _mm512_unpacklo_epi64( in[2], in[3] );
  __m512i t3 = _mm512_unpackhi_epi64( in[2], in[3] );
  __m512i t4 = _mm512_unpacklo_epi64( in[4], in[5] );
  __m512i t5 = _mm512_unpackhi_epi64( in[4], in[5] );
  __m512i t6 = _mm512_unpacklo_epi64( in[6], in[7] );
  __m512i t7 = _mm512_unpackhi_epi64( in[6], in[7] );

  __m512i s0 = _mm512_shuffle_i64x2( t0, t2, 0x88 );
  __m512i s1 = _mm512_shuffle_i64x2( t1, t3, 0x88 );
  __m512i s2 = _mm512_shuffle_i64x2( t0, t2, 0xDD );
  __m512i s3 = _mm512_shuffle_i64x2( t1, t3, 0xDD );
  __m512i s4 = _mm512_shuffle_i64x2( t4, t6, 0x88 );
  __m512i s5 = _mm512_shuffle_i64x2( t5, t7, 0x88 );
  __m512i s6 = _mm512_shuffle_i64x2( t4, t6, 0xDD );
  __m512i s7 = _mm512_shuffle_i64x2( t5, t7, 0xDD );

  out[0] = _mm512_shuffle_i64x2( s0, s4, 0x88 );
  out[1] = _mm512_shuffle_i64x2( s1, s5, 0x88 );
  out[2] = _mm512_shuffle_i64x2( s2, s6, 0x88 );
  out[3] = _mm512_shuffle_i64x2( s3, s7, 0x88 );
  out[4] = _mm512_shuffle_i64x2( s0, s4, 0xDD );
  out[5] = _mm512_shuffle_i64x2( s1, s5, 0xDD );
  out[6] = _mm512_shuffle_i64x2( s2, s6, 0xDD );
  out[7] = _mm512_shuffle_i64x2( s3, s7, 0xDD );
}

/* Extract one 168-byte SHAKE128 block (21 x uint64_t) for all 8 lanes into contiguous buffers. */
static inline void
fd_shake128_x8_extract_block( __m512i const st[25], uint8_t out[8][192] ) {
  __m512i b0[8], b1[8], b2[8];
  __m512i tail[8] = {
    st[16], st[17], st[18], st[19], st[20],
    _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512()
  };

  fd_transpose_8x8_u64( &st[0],  b0 );
  fd_transpose_8x8_u64( &st[8],  b1 );
  fd_transpose_8x8_u64( tail,    b2 );

  for( int lane = 0; lane < 8; lane++ ) {
    _mm512_storeu_si512( (void *)(out[lane] +   0), b0[lane] );
    _mm512_storeu_si512( (void *)(out[lane] +  64), b1[lane] );
    /* Store remaining 40 bytes (5 x uint64_t) using mask 0x1F */
    _mm512_mask_storeu_epi64( (void *)(out[lane] + 128), 0x1F, b2[lane] );
  }
}

#endif /* HEADER_FD_KECCAK_AVX512_H */
