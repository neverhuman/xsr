//! `numpy.random.default_rng(seed)`: `SeedSequence` -> `PCG64` (XSL-RR 128/64)
//! and `Generator.integers(0, n, size)` with Lemire's bounded 32-bit draws
//! (low half of each 64-bit output first, then the buffered high half).

const INIT_A: u32 = 0x43b0d7e5;
const MULT_A: u32 = 0x931e8875;
const INIT_B: u32 = 0x8b51f9dd;
const MULT_B: u32 = 0x58f38ded;
const MIX_MULT_L: u32 = 0xca01f9dd;
const MIX_MULT_R: u32 = 0x4973f715;
const XSHIFT: u32 = 16;

fn hashmix(mut value: u32, hash_const: &mut u32) -> u32 {
    value ^= *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^ (value >> XSHIFT)
}

fn mix(x: u32, y: u32) -> u32 {
    let r = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^ (r >> XSHIFT)
}

/// `SeedSequence(seed)` pool (entropy = one 32-bit word, empty spawn key).
fn seed_pool(seed: u32) -> [u32; 4] {
    let mut hash_const = INIT_A;
    let entropy = [seed];
    let mut pool = [0u32; 4];
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(
            if i < entropy.len() { entropy[i] } else { 0 },
            &mut hash_const,
        );
    }
    for i_src in 0..4 {
        for i_dst in 0..4 {
            if i_src != i_dst {
                let h = hashmix(pool[i_src], &mut hash_const);
                pool[i_dst] = mix(pool[i_dst], h);
            }
        }
    }
    pool
}

/// `SeedSequence.generate_state(n_words, np.uint64)`.
fn generate_state_u64(pool: &[u32; 4], n_words: usize) -> Vec<u64> {
    let mut hash_const = INIT_B;
    let mut st32 = Vec::with_capacity(n_words * 2);
    for i in 0..n_words * 2 {
        let mut d = pool[i % 4];
        d ^= hash_const;
        hash_const = hash_const.wrapping_mul(MULT_B);
        d = d.wrapping_mul(hash_const);
        d ^= d >> XSHIFT;
        st32.push(d);
    }
    (0..n_words)
        .map(|i| u64::from(st32[2 * i]) | (u64::from(st32[2 * i + 1]) << 32))
        .collect()
}

const PCG_MULT: u128 = ((2549297995355413924u128) << 64) | 4865540595714422341u128;

/// numpy's PCG64 bit generator.
pub struct Pcg64 {
    state: u128,
    inc: u128,
    has_u32: bool,
    u32buf: u32,
}

impl Pcg64 {
    /// `PCG64(SeedSequence(seed))`.
    pub fn new(seed: u32) -> Pcg64 {
        let v = generate_state_u64(&seed_pool(seed), 4);
        let initstate = (u128::from(v[0]) << 64) | u128::from(v[1]);
        let initseq = (u128::from(v[2]) << 64) | u128::from(v[3]);
        let mut g = Pcg64 {
            state: 0,
            inc: (initseq << 1) | 1,
            has_u32: false,
            u32buf: 0,
        };
        g.step();
        g.state = g.state.wrapping_add(initstate);
        g.step();
        g
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        (hi ^ lo).rotate_right((self.state >> 122) as u32)
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.has_u32 {
            self.has_u32 = false;
            return self.u32buf;
        }
        let n = self.next_u64();
        self.has_u32 = true;
        self.u32buf = (n >> 32) as u32;
        n as u32
    }

    /// `rng.integers(0, high)` element (int64, 32-bit Lemire path, `high - 1 <= u32::MAX`).
    pub fn bounded(&mut self, high: u32) -> u32 {
        let rng = high - 1;
        if rng == 0 {
            return 0;
        }
        let rng_excl = u64::from(rng) + 1;
        let mut m = u64::from(self.next_u32()) * rng_excl;
        let mut leftover = m & 0xFFFF_FFFF;
        if leftover < rng_excl {
            let threshold = (u64::from(u32::MAX) - u64::from(rng)) % rng_excl;
            while leftover < threshold {
                m = u64::from(self.next_u32()) * rng_excl;
                leftover = m & 0xFFFF_FFFF;
            }
        }
        (m >> 32) as u32
    }
}

/// `np.random.default_rng(seed).integers(0, n, size=(n_boot, n))`, row-major.
pub fn bootstrap_indices(n: usize, n_boot: usize, seed: u32) -> Vec<Vec<usize>> {
    let mut g = Pcg64::new(seed);
    (0..n_boot)
        .map(|_| (0..n).map(|_| g.bounded(n as u32) as usize).collect())
        .collect()
}
