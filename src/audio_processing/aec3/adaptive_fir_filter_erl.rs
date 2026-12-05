#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
use crate::audio_processing::aec3::aec3_common::FFT_LENGTH_BY_2;
#[cfg(target_arch = "aarch64")]
use crate::audio_processing::aec3::aec3_common::detect_neon;
use crate::audio_processing::aec3::aec3_common::{Aec3Optimization, FFT_LENGTH_BY_2_PLUS_1};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::audio_processing::aec3::aec3_common::{detect_avx2, detect_sse2};

/// Reference implementation for accumulating an echo return loss estimate from
/// frequency responses per partition.
pub fn erl_computer(h2: &[[f32; FFT_LENGTH_BY_2_PLUS_1]], erl: &mut [f32; FFT_LENGTH_BY_2_PLUS_1]) {
    assert_eq!(erl.len(), FFT_LENGTH_BY_2_PLUS_1);
    erl.fill(0.0);
    for partition in h2 {
        for (dst, &value) in erl.iter_mut().zip(partition.iter()) {
            *dst += value;
        }
    }
}

/// Selects the optimization specific implementation for computing the ERL.
pub fn compute_erl(
    optimization: Aec3Optimization,
    h2: &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    erl: &mut [f32; FFT_LENGTH_BY_2_PLUS_1],
) {
    match optimization {
        Aec3Optimization::Avx2 => compute_erl_avx2(h2, erl),
        Aec3Optimization::Sse2 => compute_erl_sse2(h2, erl),
        Aec3Optimization::Neon => compute_erl_neon(h2, erl),
        Aec3Optimization::None => erl_computer(h2, erl),
    }
}

fn compute_erl_avx2(h2: &[[f32; FFT_LENGTH_BY_2_PLUS_1]], erl: &mut [f32; FFT_LENGTH_BY_2_PLUS_1]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if detect_avx2() {
        unsafe {
            compute_erl_avx2_impl(h2, erl);
        }
        return;
    }
    erl_computer(h2, erl);
}

fn compute_erl_sse2(h2: &[[f32; FFT_LENGTH_BY_2_PLUS_1]], erl: &mut [f32; FFT_LENGTH_BY_2_PLUS_1]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if detect_sse2() {
        unsafe {
            compute_erl_sse2_impl(h2, erl);
        }
        return;
    }
    erl_computer(h2, erl);
}

fn compute_erl_neon(h2: &[[f32; FFT_LENGTH_BY_2_PLUS_1]], erl: &mut [f32; FFT_LENGTH_BY_2_PLUS_1]) {
    #[cfg(target_arch = "aarch64")]
    if detect_neon() {
        unsafe {
            compute_erl_neon_impl(h2, erl);
        }
        return;
    }
    erl_computer(h2, erl);
}

#[cfg(target_arch = "x86")]
use std::arch::x86::{
    _mm_add_ps, _mm_loadu_ps, _mm_storeu_ps, _mm256_add_ps, _mm256_loadu_ps, _mm256_storeu_ps,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _mm_add_ps, _mm_loadu_ps, _mm_storeu_ps, _mm256_add_ps, _mm256_loadu_ps, _mm256_storeu_ps,
};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
unsafe fn compute_erl_avx2_impl(
    h2: &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    erl: &mut [f32; FFT_LENGTH_BY_2_PLUS_1],
) {
    erl.fill(0.0);
    for partition in h2 {
        let mut k = 0usize;
        while k < FFT_LENGTH_BY_2 {
            let sum = _mm256_add_ps(
                _mm256_loadu_ps(erl.as_ptr().add(k)),
                _mm256_loadu_ps(partition.as_ptr().add(k)),
            );
            _mm256_storeu_ps(erl.as_mut_ptr().add(k), sum);
            k += 8;
        }
        erl[FFT_LENGTH_BY_2] += partition[FFT_LENGTH_BY_2];
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "sse2")]
unsafe fn compute_erl_sse2_impl(
    h2: &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    erl: &mut [f32; FFT_LENGTH_BY_2_PLUS_1],
) {
    erl.fill(0.0);
    for partition in h2 {
        let mut k = 0usize;
        while k < FFT_LENGTH_BY_2 {
            let sum = _mm_add_ps(
                _mm_loadu_ps(erl.as_ptr().add(k)),
                _mm_loadu_ps(partition.as_ptr().add(k)),
            );
            _mm_storeu_ps(erl.as_mut_ptr().add(k), sum);
            k += 4;
        }
        erl[FFT_LENGTH_BY_2] += partition[FFT_LENGTH_BY_2];
    }
}

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{vaddq_f32, vld1q_f32, vst1q_f32};

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "neon")]
unsafe fn compute_erl_neon_impl(
    h2: &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    erl: &mut [f32; FFT_LENGTH_BY_2_PLUS_1],
) {
    erl.fill(0.0);
    for partition in h2 {
        let mut k = 0usize;
        while k < FFT_LENGTH_BY_2 {
            let sum = vaddq_f32(
                vld1q_f32(erl.as_ptr().add(k)),
                vld1q_f32(partition.as_ptr().add(k)),
            );
            vst1q_f32(erl.as_mut_ptr().add(k), sum);
            k += 4;
        }
        erl[FFT_LENGTH_BY_2] += partition[FFT_LENGTH_BY_2];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erl_accumulates_energy() {
        let mut h2 = vec![[0.0f32; FFT_LENGTH_BY_2_PLUS_1]; 3];
        for (p, partition) in h2.iter_mut().enumerate() {
            for (k, value) in partition.iter_mut().enumerate() {
                *value = p as f32 + k as f32 * 0.1;
            }
        }
        let mut erl = [0.0f32; FFT_LENGTH_BY_2_PLUS_1];
        compute_erl(Aec3Optimization::None, &h2, &mut erl);
        for k in 0..FFT_LENGTH_BY_2_PLUS_1 {
            let expected = h2[0][k] + h2[1][k] + h2[2][k];
            assert!((erl[k] - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn erl_matches_scalar_across_optimizations() {
        let mut h2 = vec![[0.0f32; FFT_LENGTH_BY_2_PLUS_1]; 4];
        for (p, partition) in h2.iter_mut().enumerate() {
            for (k, value) in partition.iter_mut().enumerate() {
                *value = p as f32 * 0.75 + k as f32 * 0.125;
            }
        }

        let mut expected = [0.0f32; FFT_LENGTH_BY_2_PLUS_1];
        compute_erl(Aec3Optimization::None, &h2, &mut expected);

        for optimization in [
            Aec3Optimization::Sse2,
            Aec3Optimization::Avx2,
            Aec3Optimization::Neon,
        ] {
            let mut actual = [0.0f32; FFT_LENGTH_BY_2_PLUS_1];
            compute_erl(optimization, &h2, &mut actual);
            assert_eq!(expected, actual, "optimization={optimization:?}");
        }
    }

    /// Mirrors gtest's `EXPECT_FLOAT_EQ`: equal to within 4 ULPs.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    fn assert_float_eq(expected: f32, actual: f32) {
        fn biased(x: f32) -> u32 {
            let bits = x.to_bits();
            if bits & 0x8000_0000 != 0 {
                (!bits).wrapping_add(1)
            } else {
                bits | 0x8000_0000
            }
        }
        assert!(
            !expected.is_nan()
                && !actual.is_nan()
                && biased(expected).abs_diff(biased(actual)) <= 4,
            "expected {expected}, got {actual}"
        );
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    fn h2_for_optimization_tests() -> Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]> {
        const NUM_PARTITIONS: usize = 12;
        let mut h2 = vec![[0.0f32; FFT_LENGTH_BY_2_PLUS_1]; NUM_PARTITIONS];
        for (j, partition) in h2.iter_mut().enumerate() {
            for (k, value) in partition.iter_mut().enumerate() {
                *value = k as f32 + j as f32 / 3.0;
            }
        }
        h2
    }

    // Verifies that the optimized method for echo return loss computation is
    // bitexact to the reference counterpart.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn update_erl_neon_optimization() {
        let h2 = h2_for_optimization_tests();
        let mut erl = [0.0f32; FFT_LENGTH_BY_2_PLUS_1];
        let mut erl_neon = [0.0f32; FFT_LENGTH_BY_2_PLUS_1];

        erl_computer(&h2, &mut erl);
        compute_erl_neon(&h2, &mut erl_neon);

        for j in 0..erl.len() {
            assert_float_eq(erl[j], erl_neon[j]);
        }
    }

    // Verifies that the optimized method for echo return loss computation is
    // bitexact to the reference counterpart.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn update_erl_sse2_optimization() {
        if detect_sse2() {
            let h2 = h2_for_optimization_tests();
            let mut erl = [0.0f32; FFT_LENGTH_BY_2_PLUS_1];
            let mut erl_sse2 = [0.0f32; FFT_LENGTH_BY_2_PLUS_1];

            erl_computer(&h2, &mut erl);
            compute_erl_sse2(&h2, &mut erl_sse2);

            for j in 0..erl.len() {
                assert_float_eq(erl[j], erl_sse2[j]);
            }
        }
    }

    // Verifies that the optimized method for echo return loss computation is
    // bitexact to the reference counterpart.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn update_erl_avx2_optimization() {
        if detect_avx2() {
            let h2 = h2_for_optimization_tests();
            let mut erl = [0.0f32; FFT_LENGTH_BY_2_PLUS_1];
            let mut erl_avx2 = [0.0f32; FFT_LENGTH_BY_2_PLUS_1];

            erl_computer(&h2, &mut erl);
            compute_erl_avx2(&h2, &mut erl_avx2);

            for j in 0..erl.len() {
                assert_float_eq(erl[j], erl_avx2[j]);
            }
        }
    }
}
