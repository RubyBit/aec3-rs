//! Three-band analysis/synthesis filter bank, as in the reference
//! (`modules/audio_processing/three_band_filter_bank.cc`).
//!
//! Splits a 480-sample, 48 kHz frame into three 160-sample bands at 16 kHz
//! (0–8, 8–16 and 16–24 kHz) and merges them back. The low-pass prototype is
//! split into `NUM_BANDS * SPARSITY` polyphase filters that are cosine
//! modulated to the band centres; the two whose modulation is identically zero
//! are skipped.

/// Number of bands.
pub const NUM_BANDS: usize = 3;
/// Samples in one full-band frame.
pub const FULL_BAND_SIZE: usize = 480;
/// Samples in one band of a frame.
pub const SPLIT_BAND_SIZE: usize = FULL_BAND_SIZE / NUM_BANDS;

const SPARSITY: usize = 4;
const STRIDE: usize = 4;
const FILTER_SIZE: usize = 4;
const MEMORY_SIZE: usize = FILTER_SIZE * STRIDE - 1;
const NUM_ZERO_FILTERS: usize = 2;
const NUM_NON_ZERO_FILTERS: usize = SPARSITY * NUM_BANDS - NUM_ZERO_FILTERS;
const SUB_SAMPLING: usize = NUM_BANDS;
const DCT_SIZE: usize = NUM_BANDS;

const _: () = assert!(MEMORY_SIZE == 15);
const _: () = assert!(NUM_BANDS * SPLIT_BAND_SIZE == FULL_BAND_SIZE);

// The Matlab code to generate these coefficients is:
//
// N = NUM_BANDS * SPARSITY * FILTER_SIZE - 1;
// h = fir1(N, 1 / (2 * NUM_BANDS), kaiser(N + 1, 3.5));
// reshape(h, NUM_BANDS * SPARSITY, FILTER_SIZE);
//
// Rows 3 and 9 of the full prototype are omitted: their DCT modulation is zero.
const FILTER_COEFFS: [[f32; FILTER_SIZE]; NUM_NON_ZERO_FILTERS] = [
    [-0.00047749, -0.00496888, 0.16547118, 0.00425496],
    [-0.00173287, -0.01585778, 0.14989004, 0.00994113],
    [-0.00304815, -0.02536082, 0.12154542, 0.01157993],
    [-0.00346946, -0.02587886, 0.04760441, 0.00607594],
    [-0.00154717, -0.01136076, 0.01387458, 0.00186353],
    [0.00186353, 0.01387458, -0.01136076, -0.00154717],
    [0.00607594, 0.04760441, -0.02587886, -0.00346946],
    [0.00983212, 0.08543175, -0.02982767, -0.00383509],
    [0.00994113, 0.14989004, -0.01585778, -0.00173287],
    [0.00425496, 0.16547118, -0.00496888, -0.00047749],
];

const ZERO_FILTER_INDEX_1: usize = 3;
const ZERO_FILTER_INDEX_2: usize = 9;

const SQRT3: f32 = 1.732_050_8;

const DCT_MODULATION: [[f32; DCT_SIZE]; NUM_NON_ZERO_FILTERS] = [
    [2.0, 2.0, 2.0],
    [SQRT3, 0.0, -SQRT3],
    [1.0, -2.0, 1.0],
    [-1.0, 2.0, -1.0],
    [-SQRT3, 0.0, SQRT3],
    [-2.0, -2.0, -2.0],
    [-SQRT3, 0.0, SQRT3],
    [-1.0, 2.0, -1.0],
    [1.0, -2.0, 1.0],
    [SQRT3, 0.0, -SQRT3],
];

/// Maps a polyphase index to its row in `FILTER_COEFFS`/`DCT_MODULATION`, or
/// `None` for the two filters whose modulation is zero.
fn non_zero_filter_index(index: usize) -> Option<usize> {
    match index {
        ZERO_FILTER_INDEX_1 | ZERO_FILTER_INDEX_2 => None,
        i if i < ZERO_FILTER_INDEX_1 => Some(i),
        i if i < ZERO_FILTER_INDEX_2 => Some(i - 1),
        i => Some(i - 2),
    }
}

/// Filters `input` with `filter` using a shift of `in_shift`, taking the
/// previous `state` into account.
///
/// Output sample `k` is the sum over `i` of
/// `filter[i] * x[k - in_shift - i * STRIDE]`, where `x` is `input` preceded by
/// the `MEMORY_SIZE` samples held in `state`. Keeping `x` in one buffer lets
/// every index be bounded by constants (reference revision `c57e89c`).
fn filter_core(
    filter: &[f32; FILTER_SIZE],
    input: &[f32; SPLIT_BAND_SIZE],
    in_shift: usize,
    out: &mut [f32; SPLIT_BAND_SIZE],
    state: &mut [f32; MEMORY_SIZE],
) {
    const MAX_IN_SHIFT: usize = STRIDE - 1;
    debug_assert!(in_shift <= MAX_IN_SHIFT);

    let mut extended_in = [0.0f32; MEMORY_SIZE + SPLIT_BAND_SIZE];
    extended_in[..MEMORY_SIZE].copy_from_slice(state);
    extended_in[MEMORY_SIZE..].copy_from_slice(input);
    const SHIFTED_IN_SIZE: usize = MEMORY_SIZE + SPLIT_BAND_SIZE - MAX_IN_SHIFT;
    let start = MAX_IN_SHIFT - in_shift;
    let shifted_in: &[f32; SHIFTED_IN_SIZE] = extended_in[start..start + SHIFTED_IN_SIZE]
        .try_into()
        .unwrap();

    for (k, o) in out.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for (i, &f) in filter.iter().enumerate() {
            sum += shifted_in[k + MEMORY_SIZE - MAX_IN_SHIFT - i * STRIDE] * f;
        }
        *o = sum;
    }

    state.copy_from_slice(&input[SPLIT_BAND_SIZE - MEMORY_SIZE..]);
}

/// Splits 48 kHz frames into three bands and merges them back.
pub struct ThreeBandFilterBank {
    state_analysis: [[f32; MEMORY_SIZE]; NUM_NON_ZERO_FILTERS],
    state_synthesis: [[f32; MEMORY_SIZE]; NUM_NON_ZERO_FILTERS],
}

impl Default for ThreeBandFilterBank {
    fn default() -> Self {
        Self::new()
    }
}

impl ThreeBandFilterBank {
    pub fn new() -> Self {
        Self {
            state_analysis: [[0.0; MEMORY_SIZE]; NUM_NON_ZERO_FILTERS],
            state_synthesis: [[0.0; MEMORY_SIZE]; NUM_NON_ZERO_FILTERS],
        }
    }

    /// Splits `input` (`FULL_BAND_SIZE` samples) into `NUM_BANDS` bands of
    /// `SPLIT_BAND_SIZE` samples:
    ///   1. Serial to parallel downsampling by a factor of `NUM_BANDS`.
    ///   2. Filtering of `SPARSITY` differently delayed signals with the
    ///      polyphase decomposition of the low-pass prototype.
    ///   3. Modulating with cosines and accumulating into each band.
    pub fn analysis(&mut self, input: &[f32], out: &mut [&mut [f32]; NUM_BANDS]) {
        let input: &[f32; FULL_BAND_SIZE] = input
            .try_into()
            .expect("three-band analysis needs a 480-sample frame");
        for band in out.iter_mut() {
            assert_eq!(band.len(), SPLIT_BAND_SIZE);
            band.fill(0.0);
        }

        for downsampling_index in 0..SUB_SAMPLING {
            let mut in_subsampled = [0.0f32; SPLIT_BAND_SIZE];
            for (k, v) in in_subsampled.iter_mut().enumerate() {
                *v = input[(SUB_SAMPLING - 1) - downsampling_index + SUB_SAMPLING * k];
            }

            for in_shift in 0..STRIDE {
                let Some(filter_index) =
                    non_zero_filter_index(downsampling_index + in_shift * SUB_SAMPLING)
                else {
                    continue;
                };

                let mut out_subsampled = [0.0f32; SPLIT_BAND_SIZE];
                filter_core(
                    &FILTER_COEFFS[filter_index],
                    &in_subsampled,
                    in_shift,
                    &mut out_subsampled,
                    &mut self.state_analysis[filter_index],
                );

                let dct_modulation = &DCT_MODULATION[filter_index];
                for (band, out_band) in out.iter_mut().enumerate() {
                    let m = dct_modulation[band];
                    for (o, &s) in out_band.iter_mut().zip(out_subsampled.iter()) {
                        *o += m * s;
                    }
                }
            }
        }
    }

    /// Merges `NUM_BANDS` bands of `SPLIT_BAND_SIZE` samples into `out`
    /// (`FULL_BAND_SIZE` samples):
    ///   1. Modulating with cosines.
    ///   2. Filtering each with the polyphase decomposition of the low-pass
    ///      prototype and accumulating `SPARSITY` differently delayed signals.
    ///   3. Parallel to serial upsampling by a factor of `NUM_BANDS`.
    pub fn synthesis(&mut self, input: &[&[f32]; NUM_BANDS], out: &mut [f32]) {
        let out: &mut [f32; FULL_BAND_SIZE] = out
            .try_into()
            .expect("three-band synthesis needs a 480-sample frame");
        for band in input {
            assert_eq!(band.len(), SPLIT_BAND_SIZE);
        }
        out.fill(0.0);

        for upsampling_index in 0..SUB_SAMPLING {
            for in_shift in 0..STRIDE {
                let Some(filter_index) =
                    non_zero_filter_index(upsampling_index + in_shift * SUB_SAMPLING)
                else {
                    continue;
                };

                let dct_modulation = &DCT_MODULATION[filter_index];
                let mut in_subsampled = [0.0f32; SPLIT_BAND_SIZE];
                for (band, in_band) in input.iter().enumerate() {
                    let m = dct_modulation[band];
                    for (v, &s) in in_subsampled.iter_mut().zip(in_band.iter()) {
                        *v += m * s;
                    }
                }

                let mut out_subsampled = [0.0f32; SPLIT_BAND_SIZE];
                filter_core(
                    &FILTER_COEFFS[filter_index],
                    &in_subsampled,
                    in_shift,
                    &mut out_subsampled,
                    &mut self.state_synthesis[filter_index],
                );

                const UPSAMPLING_SCALING: f32 = SUB_SAMPLING as f32;
                for (k, &s) in out_subsampled.iter().enumerate() {
                    out[upsampling_index + SUB_SAMPLING * k] += UPSAMPLING_SCALING * s;
                }
            }
        }
    }
}
