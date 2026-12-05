//! Rust implementation of WebRTC AGC2 RNN-VAD components.

pub mod auto_correlation;
pub mod common;
pub mod features_extraction;
pub mod lp_residual;
pub mod pitch_search;
pub mod pitch_search_internal;
pub mod ring_buffer;
pub mod rnn;
pub mod rnn_fc;
pub mod rnn_gru;
pub mod sequence_buffer;
pub mod spectral_features;
pub mod spectral_features_internal;
pub mod symmetric_matrix_buffer;
pub mod vector_math;
pub mod weights;

#[cfg(test)]
pub mod test_data;

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::common::{FEATURE_VECTOR_SIZE, FRAME_SIZE_10_MS_24_KHZ, SAMPLE_RATE_24_KHZ};
    use super::features_extraction::FeaturesExtractor;
    use super::rnn::RnnVad;
    use super::test_data::{FloatChunkReader, create_pcm_samples_reader, create_vad_probs_reader};
    use crate::audio_processing::agc2::cpu_features::{
        AvailableCpuFeatures, get_available_cpu_features, no_available_cpu_features,
    };
    use crate::audio_processing::resampler::push_sinc_resampler::PushSincResampler;

    const FRAME_SIZE_10_MS_48_KHZ: usize = 480;

    // When the RNN VAD model is updated and the expected output changes, set
    // the constant below to true in order to write new expected output binary
    // files.
    const WRITE_COMPUTED_OUTPUT_TO_FILE: bool = false;

    fn dump_perf_stats(
        num_samples: usize,
        sample_rate: usize,
        average_us: f64,
        standard_deviation: f64,
    ) {
        let audio_track_length_ms = 1e3f32 * num_samples as f32 / sample_rate as f32;
        let average_ms = average_us as f32 / 1e3f32;
        let speed = audio_track_length_ms / average_ms;
        println!("track duration (ms): {audio_track_length_ms}");
        println!(
            "average processing time (ms): {average_ms} +/- {}",
            standard_deviation / 1e3
        );
        println!("speed: {speed}x");
    }

    /// Mean and standard deviation (in microseconds) of the given durations,
    /// as computed by WebRTC's `test::PerformanceTimer`.
    fn duration_stats_us(durations_us: &[f64]) -> (f64, f64) {
        let n = durations_us.len() as f64;
        let average = durations_us.iter().sum::<f64>() / n;
        let variance = durations_us
            .iter()
            .map(|d| (d - average) * (d - average))
            .sum::<f64>();
        (average, (variance / n).sqrt())
    }

    fn read_chunk(reader: &mut FloatChunkReader, dst: &mut [f32]) -> bool {
        for v in dst.iter_mut() {
            match reader.read_value() {
                Some(x) => *v = x,
                None => return false,
            }
        }
        true
    }

    // Finds the relevant CPU features combinations to test.
    fn get_cpu_features_to_test() -> Vec<AvailableCpuFeatures> {
        let mut v = vec![no_available_cpu_features()];
        let available = get_available_cpu_features();
        if available.avx2 && available.sse2 {
            v.push(AvailableCpuFeatures::new(true, true, false));
        }
        if available.sse2 {
            v.push(AvailableCpuFeatures::new(true, false, false));
        }
        if available.neon {
            v.push(AvailableCpuFeatures::new(false, false, true));
        }
        v
    }

    // Avoids that one forgets to set `WRITE_COMPUTED_OUTPUT_TO_FILE` back to
    // false when the expected output files are re-exported.
    #[test]
    fn check_write_computed_output_is_false() {
        const { assert!(!WRITE_COMPUTED_OUTPUT_TO_FILE) };
    }

    // Checks that the computed VAD probability for a test input sequence
    // sampled at 48 kHz is within tolerance.
    #[test]
    fn rnn_vad_probability_within_tolerance() {
        for cpu_features in get_cpu_features_to_test() {
            // Init resampler, feature extractor and RNN.
            let mut decimator =
                PushSincResampler::new(FRAME_SIZE_10_MS_48_KHZ, FRAME_SIZE_10_MS_24_KHZ);
            let mut features_extractor = FeaturesExtractor::new(cpu_features);
            let mut rnn_vad = RnnVad::new(cpu_features);

            // Init input samples and expected output readers.
            let mut samples_reader = create_pcm_samples_reader();
            let mut expected_vad_prob_reader = create_vad_probs_reader();

            // Input length. The last incomplete frame is ignored.
            let num_frames = samples_reader.size() / FRAME_SIZE_10_MS_48_KHZ;

            // Init buffers.
            let mut samples_48k = [0.0f32; FRAME_SIZE_10_MS_48_KHZ];
            let mut samples_24k = [0.0f32; FRAME_SIZE_10_MS_24_KHZ];
            let mut feature_vector = [0.0f32; FEATURE_VECTOR_SIZE];
            let mut computed_vad_prob = vec![0.0f32; num_frames];
            let mut expected_vad_prob = vec![0.0f32; num_frames];

            // Read expected output.
            assert!(read_chunk(&mut expected_vad_prob_reader, &mut expected_vad_prob));

            // Compute VAD probabilities on the downsampled input.
            let mut cumulative_error = 0.0f32;
            for i in 0..num_frames {
                assert!(read_chunk(&mut samples_reader, &mut samples_48k));
                decimator.resample_f32(&samples_48k, &mut samples_24k);
                let is_silence = features_extractor
                    .check_silence_compute_features(&samples_24k, &mut feature_vector);
                computed_vad_prob[i] =
                    rnn_vad.compute_vad_probability(&feature_vector, is_silence);
                assert!(
                    (computed_vad_prob[i] - expected_vad_prob[i]).abs() <= 1e-3,
                    "cpu_features={cpu_features}, frame={i}, computed={}, expected={}",
                    computed_vad_prob[i],
                    expected_vad_prob[i]
                );
                cumulative_error += (computed_vad_prob[i] - expected_vad_prob[i]).abs();
            }
            // Check average error.
            assert!(
                cumulative_error / (num_frames as f32) < 1e-4,
                "cpu_features={cpu_features}, average error={}",
                cumulative_error / num_frames as f32
            );

            if WRITE_COMPUTED_OUTPUT_TO_FILE {
                let bytes: Vec<u8> = computed_vad_prob
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                std::fs::write("new_vad_prob.dat", bytes).unwrap();
            }
        }
    }

    // Performance test for the RNN VAD (pre-fetching and downsampling are
    // excluded). Run with `--ignored --nocapture` to measure performance.
    #[test]
    #[ignore = "benchmark"]
    fn rnn_vad_performance() {
        for cpu_features in get_cpu_features_to_test() {
            // PCM samples reader and buffers.
            let mut samples_reader = create_pcm_samples_reader();
            // The last incomplete frame is ignored.
            let num_frames = samples_reader.size() / FRAME_SIZE_10_MS_48_KHZ;
            let mut samples = [0.0f32; FRAME_SIZE_10_MS_48_KHZ];
            // Pre-fetch and decimate samples.
            let mut decimator =
                PushSincResampler::new(FRAME_SIZE_10_MS_48_KHZ, FRAME_SIZE_10_MS_24_KHZ);
            let mut prefetched_decimated_samples =
                vec![[0.0f32; FRAME_SIZE_10_MS_24_KHZ]; num_frames];
            for frame in prefetched_decimated_samples.iter_mut() {
                assert!(read_chunk(&mut samples_reader, &mut samples));
                decimator.resample_f32(&samples, frame);
            }
            // Initialize.
            let mut features_extractor = FeaturesExtractor::new(cpu_features);
            let mut feature_vector = [0.0f32; FEATURE_VECTOR_SIZE];
            let mut rnn_vad = RnnVad::new(cpu_features);
            const NUMBER_OF_TESTS: usize = 100;
            let mut durations_us = Vec::with_capacity(NUMBER_OF_TESTS);
            for _ in 0..NUMBER_OF_TESTS {
                features_extractor.reset();
                rnn_vad.reset();
                // Process frames.
                let start = Instant::now();
                for frame in &prefetched_decimated_samples {
                    let is_silence = features_extractor
                        .check_silence_compute_features(frame, &mut feature_vector);
                    rnn_vad.compute_vad_probability(&feature_vector, is_silence);
                }
                durations_us.push(start.elapsed().as_secs_f64() * 1e6);
            }
            let (average_us, standard_deviation_us) = duration_stats_us(&durations_us);
            println!("CPU features: {cpu_features}");
            dump_perf_stats(
                num_frames * FRAME_SIZE_10_MS_24_KHZ,
                SAMPLE_RATE_24_KHZ,
                average_us,
                standard_deviation_us,
            );
        }
    }
}
