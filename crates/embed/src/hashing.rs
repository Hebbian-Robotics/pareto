//! Inline FNV-1a and splitmix64 implementations.
//!
//! `std::hash::DefaultHasher` is explicitly not stable across Rust releases,
//! and pulling in a hashing crate for ~15 lines is not worth a dependency, so
//! the deterministic mock embedder and the retry jitter use these two
//! well-known, fully-specified algorithms instead.

/// FNV-1a 64-bit hash over the concatenation of `parts`.
pub(crate) fn fnv1a_64(parts: &[&[u8]]) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET_BASIS;
    for part in parts {
        for byte in *part {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }
    hash
}

/// Advances the splitmix64 state and returns the next pseudo-random word.
pub(crate) fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut mixed = *state;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^ (mixed >> 31)
}

/// Maps a pseudo-random word onto `[0, 1)` using its top 24 bits.
///
/// 24-bit numerators over 2^24 are exactly representable in both `f64` and
/// `f32`, which keeps downstream float math bit-deterministic.
pub(crate) fn unit_interval_from_word(word: u64) -> f64 {
    let high_24_bits = u32::try_from(word >> 40).expect("a u64 shifted right by 40 leaves 24 bits");
    f64::from(high_24_bits) / f64::from(1_u32 << 24)
}

#[cfg(test)]
mod tests {
    use super::{fnv1a_64, splitmix64_next, unit_interval_from_word};

    #[test]
    fn fnv1a_matches_published_test_vectors() {
        assert_eq!(fnv1a_64(&[b""]), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_64(&[b"a"]), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a_64(&[b"foobar"]), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn fnv1a_over_parts_equals_fnv1a_over_concatenation() {
        assert_eq!(fnv1a_64(&[b"foo", b"bar"]), fnv1a_64(&[b"foobar"]));
    }

    #[test]
    fn splitmix64_matches_published_test_vector() {
        let mut state = 0_u64;
        assert_eq!(splitmix64_next(&mut state), 0xe220_a839_7b1d_cdaf);
        assert_eq!(splitmix64_next(&mut state), 0x6e78_9e6a_a1b9_65f4);
    }

    #[test]
    fn unit_interval_stays_in_half_open_range() {
        for seed in [0_u64, 1, u64::MAX, 0xdead_beef] {
            let mut state = seed;
            for _ in 0..100 {
                let sample = unit_interval_from_word(splitmix64_next(&mut state));
                assert!((0.0..1.0).contains(&sample), "sample {sample} out of range");
            }
        }
    }
}
