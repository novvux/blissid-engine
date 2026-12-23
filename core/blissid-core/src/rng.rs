// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact port of Kotlin's `XorWowRandom`.
//!
//! The Kotlin implementation seeds `XorWowRandom(seed, seed shr 31)` and burns
//! 64 outputs in its constructor. `nextInt(bound)` and `nextDouble()` follow
//! `kotlin.random.Random`, so mood clustering and weighted sampling reproduce
//! the Kotlin results exactly for the same seed.

/// Kotlin-compatible `XorWowRandom`.
#[derive(Debug, Clone)]
pub struct XorWowRandom {
    x: i32,
    y: i32,
    z: i32,
    w: i32,
    v: i32,
    addend: i32,
}

impl XorWowRandom {
    /// Creates a generator from two seed words, exactly like the Kotlin
    /// primary constructor (including the 64 warm-up outputs).
    #[must_use]
    pub fn new(seed1: i32, seed2: i32) -> Self {
        let mut this = Self {
            x: seed1,
            y: seed2,
            z: 0,
            w: 0,
            v: !seed1,
            addend: (seed1 << 10) ^ ((seed2 as u32 >> 4) as i32),
        };
        for _ in 0..64 {
            let _ = this.next_int();
        }
        this
    }

    /// Equivalent of Kotlin `Random(seed: Int)`.
    #[must_use]
    pub fn from_seed(seed: i32) -> Self {
        Self::new(seed, seed >> 31)
    }

    /// Equivalent of Kotlin `Random(seed: Long)`.
    #[must_use]
    pub fn from_long_seed(seed: i64) -> Self {
        Self::new(seed as i32, (seed >> 32) as i32)
    }

    /// Raw 32-bit output (`XorWowRandom.nextInt()`).
    pub fn next_int(&mut self) -> i32 {
        let mut t = self.x;
        t ^= ((t as u32) >> 2) as i32;
        self.x = self.y;
        self.y = self.z;
        self.z = self.w;
        let v = self.v;
        self.w = v;
        t ^= t.wrapping_shl(1);
        t ^= v;
        t ^= v.wrapping_shl(4);
        self.v = t;
        self.addend = self.addend.wrapping_add(362_437);
        t.wrapping_add(self.addend)
    }

    /// Kotlin `nextBits(bitCount)`.
    pub fn next_bits(&mut self, bit_count: u32) -> i32 {
        ((self.next_int() as u32).wrapping_shr(32u32.wrapping_sub(bit_count))) as i32
    }

    /// Kotlin `nextInt(until)` for `until > 0`.
    pub fn next_int_bound(&mut self, until: i32) -> i32 {
        if until <= 0 {
            return 0;
        }
        let n = until;
        if n & n.wrapping_neg() == n {
            let bits = 31 - n.leading_zeros();
            return self.next_bits(bits);
        }
        loop {
            let rnd = (self.next_int() as u32 >> 1) as i32;
            let m = rnd % n;
            if rnd.wrapping_sub(m).wrapping_add(n - 1) >= 0 {
                return m;
            }
        }
    }

    /// Kotlin `nextDouble()`.
    pub fn next_double(&mut self) -> f64 {
        let hi = i64::from(self.next_bits(26));
        let lo = i64::from(self.next_bits(27));
        (hi << 27).wrapping_add(lo) as f64 / (1i64 << 53) as f64
    }
}
