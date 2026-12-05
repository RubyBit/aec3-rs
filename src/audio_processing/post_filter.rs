//! Post-processing filter for the fullband capture signal, compensating for
//! artefacts introduced by prior processing.
//!
//! Ported from `reference_aec_cpp/modules/audio_processing/post_filter.{h,cc}`.

use crate::audio_processing::utility::cascaded_biquad_filter::{
    BiQuadCoefficients, CascadedBiQuadFilter,
};

/// Removes frequencies above 19.5 kHz. Designed with:
///
/// ```text
/// sos = signal.iirdesign(
///     19200 * 2 / 48000, 19500 * 2 / 48000,
///     3, 20, ftype='cheby2', output="sos")
/// ```
const POST_FILTER_COEFFICIENTS_48K: [BiQuadCoefficients; 4] = [
    BiQuadCoefficients {
        b: [0.561_421_56, 1.114_999_31, 0.561_421_56],
        a: [1.579_142_49, 0.633_794_96],
    },
    BiQuadCoefficients {
        b: [1.0, 1.889_441_7, 1.0],
        a: [1.551_300_66, 0.687_087_19],
    },
    BiQuadCoefficients {
        b: [1.0, 1.760_573_1, 1.0],
        a: [1.530_013_28, 0.785_912_24],
    },
    BiQuadCoefficients {
        b: [1.0, 1.674_485_35, 1.0],
        a: [1.565_066_7, 0.920_965_76],
    },
];

/// Fullband post-processing filter.
pub struct PostFilter {
    filters: Vec<CascadedBiQuadFilter>,
}

impl PostFilter {
    /// Returns `None` below 48 kHz, where the filter passband already extends
    /// past Nyquist.
    pub fn create_if_needed(sample_rate_hz: i32, num_channels: usize) -> Option<Self> {
        if sample_rate_hz != 48_000 {
            return None;
        }

        Some(Self::new(&POST_FILTER_COEFFICIENTS_48K, num_channels))
    }

    fn new(coefficients: &[BiQuadCoefficients], num_channels: usize) -> Self {
        debug_assert!(!coefficients.is_empty());
        Self {
            filters: (0..num_channels)
                .map(|_| CascadedBiQuadFilter::from_coefficients(coefficients))
                .collect(),
        }
    }

    pub fn num_channels(&self) -> usize {
        self.filters.len()
    }

    /// Filters in place; each element of `audio` is one channel of fullband
    /// samples.
    pub fn process(&mut self, audio: &mut [Vec<f32>]) {
        assert_eq!(self.filters.len(), audio.len());
        for (filter, channel) in self.filters.iter_mut().zip(audio.iter_mut()) {
            filter.process_in_place(channel);
        }
    }

    pub fn reset(&mut self) {
        for filter in &mut self.filters {
            filter.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_processing::audio_buffer::AudioBuffer;
    use crate::audio_processing::stream_config::StreamConfig;

    const SAMPLE_RATE_HZ: f32 = 48_000.0;

    /// Output amplitude of a sine at `frequency_hz`, measured past the
    /// transient.
    fn steady_state_amplitude(frequency_hz: f32) -> f32 {
        let mut filter = PostFilter::create_if_needed(48_000, 1).expect("filter at 48 kHz");
        let num_samples = 4800;
        let mut audio = vec![
            (0..num_samples)
                .map(|n| {
                    (2.0 * std::f32::consts::PI * frequency_hz * n as f32 / SAMPLE_RATE_HZ).sin()
                })
                .collect::<Vec<f32>>(),
        ];

        filter.process(&mut audio);

        audio[0][num_samples / 2..]
            .iter()
            .fold(0.0f32, |peak, sample| peak.max(sample.abs()))
    }

    #[test]
    fn not_created_below_48k() {
        assert!(PostFilter::create_if_needed(16_000, 1).is_none());
        assert!(PostFilter::create_if_needed(32_000, 1).is_none());
        assert!(PostFilter::create_if_needed(44_100, 1).is_none());
        assert!(PostFilter::create_if_needed(48_000, 2).is_some());
    }

    #[test]
    fn passband_is_preserved() {
        // Unity gain to within the 3 dB design ripple.
        for frequency_hz in [100.0, 1_000.0, 8_000.0, 16_000.0] {
            let amplitude = steady_state_amplitude(frequency_hz);
            assert!(
                (0.708..=1.05).contains(&amplitude),
                "{frequency_hz} Hz attenuated to {amplitude}"
            );
        }
    }

    #[test]
    fn stopband_is_attenuated() {
        // The design asks for 20 dB of stopband attenuation above 19.5 kHz.
        for frequency_hz in [19_500.0, 20_500.0, 22_000.0] {
            let amplitude = steady_state_amplitude(frequency_hz);
            assert!(
                amplitude < 0.1,
                "{frequency_hz} Hz only attenuated to {amplitude}"
            );
        }
    }

    #[test]
    fn channels_are_filtered_independently() {
        let mut filter = PostFilter::create_if_needed(48_000, 2).expect("filter at 48 kHz");
        assert_eq!(2, filter.num_channels());

        let mut audio = vec![vec![1.0f32; 480], vec![0.0f32; 480]];
        filter.process(&mut audio);

        assert!(audio[0].iter().any(|sample| *sample != 0.0));
        assert!(audio[1].iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn reset_clears_filter_state() {
        let mut filter = PostFilter::create_if_needed(48_000, 1).expect("filter at 48 kHz");

        // Short blocks, so the impulse response is still ringing in the next one.
        let mut impulse = vec![vec![0.0f32; 8]];
        impulse[0][0] = 1.0;
        filter.process(&mut impulse);

        let mut silence = vec![vec![0.0f32; 8]];
        filter.process(&mut silence);
        assert!(silence[0].iter().any(|sample| sample.abs() > 1e-6));

        filter.reset();
        let mut after_reset = vec![vec![0.0f32; 8]];
        filter.process(&mut after_reset);
        assert!(after_reset[0].iter().all(|sample| *sample == 0.0));
    }

    // Process one frame of data via the AudioBuffer interface and produce the
    // output. The crate's `PostFilter` has no `process(&mut AudioBuffer)`
    // overload, so this applies the filter to the buffer's channel data the
    // same way upstream's `PostFilter::Process(AudioBuffer&)` does.
    fn process_one_frame_as_audio_buffer(
        frame_input: &[f32],
        stream_config: &StreamConfig,
        filter: &mut PostFilter,
    ) -> Vec<f32> {
        let mut audio_buffer = AudioBuffer::from_sample_rates(
            stream_config.sample_rate_hz(),
            stream_config.num_channels(),
            stream_config.sample_rate_hz(),
            stream_config.num_channels(),
            stream_config.sample_rate_hz(),
        );

        // Equivalent of `test::CopyVectorToAudioBuffer()`: `frame_input` is
        // read as consecutive channel blocks.
        let num_frames = stream_config.num_frames();
        let input: Vec<&[f32]> = frame_input.chunks(num_frames).collect();
        audio_buffer.copy_from(&input, stream_config);

        let mut channels: Vec<Vec<f32>> = (0..audio_buffer.num_channels())
            .map(|ch| audio_buffer.channel(ch).to_vec())
            .collect();
        filter.process(&mut channels);
        for (ch, channel) in channels.iter().enumerate() {
            audio_buffer.channel_mut(ch).copy_from_slice(channel);
        }

        // Equivalent of `test::ExtractVectorFromAudioBuffer()`.
        let mut frame_output = vec![0.0f32; stream_config.num_channels() * num_frames];
        let mut output: Vec<&mut [f32]> = frame_output.chunks_mut(num_frames).collect();
        audio_buffer.copy_to_stream(stream_config, &mut output);
        frame_output
    }

    fn compute_power(audio: &[f32]) -> f32 {
        let mut energy = 0.0f64;
        for &x in audio {
            energy += (x * x) as f64;
        }
        (energy / audio.len() as f64) as f32
    }

    fn power_decibel_to_linear(db: f32) -> f32 {
        10.0f32.powf(db / 10.0)
    }

    /// Fills `audio` with a unit sine, advancing `phase` like upstream's
    /// `std::generate` lambda (double phase, float `sinf`).
    fn generate_tone(audio: &mut [f32], phase: &mut f64, phase_increment: f64) {
        for x in audio.iter_mut() {
            *phase += phase_increment;
            *x = (*phase as f32).sin();
        }
    }

    #[test]
    fn create_only_for_48k() {
        for sample_rate_hz in [8000, 16000, 24000, 32000, 44100, 48000] {
            let filter = PostFilter::create_if_needed(sample_rate_hz, 2);
            if sample_rate_hz == 48000 {
                assert!(filter.is_some(), "sample_rate_hz={sample_rate_hz}");
            } else {
                assert!(filter.is_none(), "sample_rate_hz={sample_rate_hz}");
            }
        }
    }

    #[test]
    fn tone_19p8khz_signal_attenuation_48k() {
        const SAMPLE_RATE_HZ: i32 = 48000;

        let mut filter = PostFilter::create_if_needed(SAMPLE_RATE_HZ, 1).expect("filter at 48 kHz");

        let stream_config = StreamConfig::new(SAMPLE_RATE_HZ as usize, 1, false);

        const NUM_FRAMES: usize = SAMPLE_RATE_HZ as usize * 10 / 1000; // 10ms;
        const TONE_FREQUENCY: f64 = 19800.0; // Hz

        let phase_increment = TONE_FREQUENCY * 2.0 * std::f64::consts::PI / SAMPLE_RATE_HZ as f64;
        let mut phase = 0.0f64;

        let mut audio_input = vec![0.0f32; NUM_FRAMES];

        // Prime the filter to avoid initial state effect.
        generate_tone(&mut audio_input, &mut phase, phase_increment);
        process_one_frame_as_audio_buffer(&audio_input, &stream_config, &mut filter);

        for n in 0..20 {
            generate_tone(&mut audio_input, &mut phase, phase_increment);
            let input_power = compute_power(&audio_input);

            let audio_output =
                process_one_frame_as_audio_buffer(&audio_input, &stream_config, &mut filter);

            let output_power = compute_power(&audio_output);
            assert!(
                output_power / input_power <= power_decibel_to_linear(-20.0),
                "n={n}, ratio={}",
                output_power / input_power
            );
        }
    }

    #[test]
    fn tone_17khz_signal_no_attenuation_48k() {
        const SAMPLE_RATE_HZ: i32 = 48000;

        let mut filter = PostFilter::create_if_needed(SAMPLE_RATE_HZ, 1).expect("filter at 48 kHz");

        let stream_config = StreamConfig::new(SAMPLE_RATE_HZ as usize, 1, false);

        const NUM_FRAMES: usize = SAMPLE_RATE_HZ as usize * 10 / 1000; // 10ms;
        const TONE_FREQUENCY: f64 = 16800.0; // Hz

        let phase_increment = TONE_FREQUENCY * 2.0 * std::f64::consts::PI / SAMPLE_RATE_HZ as f64;
        let mut phase = 0.0f64;

        let mut audio_input = vec![0.0f32; NUM_FRAMES];

        // Prime the filter to avoid initial state effect.
        generate_tone(&mut audio_input, &mut phase, phase_increment);
        process_one_frame_as_audio_buffer(&audio_input, &stream_config, &mut filter);

        for n in 0..20 {
            generate_tone(&mut audio_input, &mut phase, phase_increment);
            let input_power = compute_power(&audio_input);

            let audio_output =
                process_one_frame_as_audio_buffer(&audio_input, &stream_config, &mut filter);

            let output_power = compute_power(&audio_output);
            let gain_db = 10.0 * (output_power / input_power).log10();
            assert!((gain_db - 0.0).abs() <= 0.5, "n={n}, gain_db={gain_db}");
        }
    }
}
