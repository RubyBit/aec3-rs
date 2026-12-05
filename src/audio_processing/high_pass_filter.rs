use crate::audio_processing::utility::cascaded_biquad_filter::{
    BiQuadCoefficients, CascadedBiQuadFilter,
};

/// High-pass filter for the supported full-band and split-band rates: a
/// three-stage cascade per rate, a high-pass section followed by two notch-like
/// sections near DC, as in the reference implementation
/// (`modules/audio_processing/high_pass_filter.cc`).
pub struct HighPassFilter {
    sample_rate_hz: i32,
    filters: Vec<CascadedBiQuadFilter>,
}

// Coefficients copied verbatim from the reference, hence the precision.
#[allow(clippy::excessive_precision)]
const K_HIGH_PASS_16K: [BiQuadCoefficients; 3] = [
    BiQuadCoefficients {
        b: [
            0.8773539420715290582,
            -1.754683920749088077,
            0.8773539420715289472,
        ],
        a: [-1.881687317862849707, 0.8880584644559580410],
    },
    BiQuadCoefficients {
        b: [1.0, -1.999810143464515022, 1.0],
        a: [-1.976035417167170793, 0.9779708644868606582],
    },
    BiQuadCoefficients {
        b: [1.0, -1.999669231394235469, 1.0],
        a: [-1.994265767864654482, 0.9954861594635392441],
    },
];

#[allow(clippy::excessive_precision)]
const K_HIGH_PASS_32K: [BiQuadCoefficients; 3] = [
    BiQuadCoefficients {
        b: [
            0.9102055685511306615,
            -1.820404922871161624,
            0.9102055685511306615,
        ],
        a: [-1.940710875829138482, 0.9423512845457852061],
    },
    BiQuadCoefficients {
        b: [1.0, -1.999952541587768806, 1.0],
        a: [-1.988434609801665420, 0.9889212529819323416],
    },
    BiQuadCoefficients {
        b: [1.0, -1.999917315632020021, 1.0],
        a: [-1.997434723613889629, 0.9977401885079651978],
    },
];

#[allow(clippy::excessive_precision)]
const K_HIGH_PASS_48K: [BiQuadCoefficients; 3] = [
    BiQuadCoefficients {
        b: [0.9213790163564168, -1.8427552370064049, 0.9213790163564168],
        a: [-1.9604500061078971, 0.9611862979079667],
    },
    BiQuadCoefficients {
        b: [1.0, -1.9999789078432082, 1.0],
        a: [-1.9923834169149972, 0.9926001112941157],
    },
    BiQuadCoefficients {
        b: [1.0, -1.9999632520325810, 1.0],
        a: [-1.9983570340145236, 0.9984928491805198],
    },
];

fn choose_coefficients(sample_rate_hz: i32) -> &'static [BiQuadCoefficients] {
    match sample_rate_hz {
        16_000 => &K_HIGH_PASS_16K,
        32_000 => &K_HIGH_PASS_32K,
        48_000 => &K_HIGH_PASS_48K,
        _ => panic!("Unsupported sample rate {}", sample_rate_hz),
    }
}

impl HighPassFilter {
    pub fn new(sample_rate_hz: i32, num_channels: usize) -> Self {
        let coeffs = choose_coefficients(sample_rate_hz);
        let mut filters = Vec::with_capacity(num_channels);
        for _ in 0..num_channels {
            filters.push(CascadedBiQuadFilter::from_coefficients(coeffs));
        }
        Self {
            sample_rate_hz,
            filters,
        }
    }

    /// Process multi-channel audio in-place. Each element of `audio` is a
    /// channel buffer (frame samples).
    pub fn process(&mut self, audio: &mut [Vec<f32>]) {
        assert_eq!(self.filters.len(), audio.len());
        for (ch, filter) in self.filters.iter_mut().enumerate() {
            filter.process_in_place(&mut audio[ch]);
        }
    }

    pub fn reset(&mut self) {
        for f in &mut self.filters {
            f.reset();
        }
    }

    pub fn reset_channels(&mut self, num_channels: usize) {
        let old = self.filters.len();
        if num_channels < old {
            self.filters.truncate(num_channels);
        } else if num_channels > old {
            let coeffs = choose_coefficients(self.sample_rate_hz);
            for _ in old..num_channels {
                self.filters
                    .push(CascadedBiQuadFilter::from_coefficients(coeffs));
            }
        }
        // Reset existing filters
        for f in &mut self.filters {
            f.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_processing::audio_buffer::AudioBuffer;
    use crate::audio_processing::stream_config::StreamConfig;

    #[test]
    fn process_does_not_panic_and_preserves_length() {
        let mut filter = HighPassFilter::new(16_000, 2);
        let mut audio = vec![vec![0.0f32; 160], vec![1.0f32; 160]];
        filter.process(&mut audio);
        assert_eq!(audio[0].len(), 160);
        assert_eq!(audio[1].len(), 160);
    }

    #[test]
    fn reset_channels_increases_and_decreases() {
        let mut filter = HighPassFilter::new(16_000, 1);
        filter.reset_channels(3);
        assert_eq!(filter.filters.len(), 3);
        filter.reset_channels(1);
        assert_eq!(filter.filters.len(), 1);
    }

    // Process one frame of data via the AudioBuffer interface and produce the
    // output. The crate's `HighPassFilter` has no `process(&mut AudioBuffer,
    // use_split_band_data)` overload, so this applies the filter to the full
    // band channel data the same way upstream's `use_split_band_data=false`
    // path does.
    fn process_one_frame_as_audio_buffer(
        frame_input: &[f32],
        stream_config: &StreamConfig,
        high_pass_filter: &mut HighPassFilter,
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
        high_pass_filter.process(&mut channels);
        for (ch, channel) in channels.iter().enumerate() {
            audio_buffer.channel_mut(ch).copy_from_slice(channel);
        }

        // Equivalent of `test::ExtractVectorFromAudioBuffer()`.
        let mut frame_output = vec![0.0f32; stream_config.num_channels() * num_frames];
        let mut output: Vec<&mut [f32]> = frame_output.chunks_mut(num_frames).collect();
        audio_buffer.copy_to_stream(stream_config, &mut output);
        frame_output
    }

    // Process one frame of data via the vector interface and produce the
    // output.
    fn process_one_frame_as_vector(
        frame_input: &[f32],
        stream_config: &StreamConfig,
        high_pass_filter: &mut HighPassFilter,
    ) -> Vec<f32> {
        let num_channels = stream_config.num_channels();
        let mut process_vector = vec![vec![0.0f32; stream_config.num_frames()]; num_channels];

        for k in 0..stream_config.num_frames() {
            for (channel, channel_data) in process_vector.iter_mut().enumerate() {
                channel_data[k] = frame_input[k * num_channels + channel];
            }
        }

        high_pass_filter.process(&mut process_vector);

        process_vector.swap_remove(0)
    }

    // Processes a specified amount of frames, verifies the results and reports
    // any errors.
    fn run_bitexactness_test(
        num_channels: usize,
        use_audio_buffer_interface: bool,
        input: &[f32],
        reference: &[f32],
    ) {
        let stream_config = StreamConfig::new(16000, num_channels, false);
        let mut high_pass_filter = HighPassFilter::new(16000, num_channels);

        let mut output = Vec::new();
        let frame_length = stream_config.num_frames() * stream_config.num_channels();
        let num_frames_to_process = input.len() / frame_length;
        for frame_no in 0..num_frames_to_process {
            let frame_input = &input[frame_length * frame_no..frame_length * (frame_no + 1)];
            output = if use_audio_buffer_interface {
                process_one_frame_as_audio_buffer(
                    frame_input,
                    &stream_config,
                    &mut high_pass_filter,
                )
            } else {
                process_one_frame_as_vector(frame_input, &stream_config, &mut high_pass_filter)
            };
        }

        // Form vector to compare the reference to. Only the last frame
        // processed is compared in order not having to specify all preceeding
        // frames as inputs. As the algorithm being tested has a memory, testing
        // only the last frame implicitly also tests the preceeding frames.
        let reference_frame_length = reference.len() / stream_config.num_channels();
        let mut output_to_verify = Vec::new();
        for channel_no in 0..stream_config.num_channels() {
            let start = channel_no * stream_config.num_frames();
            output_to_verify.extend_from_slice(&output[start..start + reference_frame_length]);
        }

        // Equivalent of `test::VerifyDeinterleavedArray()`.
        const ELEMENT_ERROR_BOUND: f32 = 1.0 / 32768.0;
        assert_eq!(reference.len(), output_to_verify.len());
        for (k, (r, o)) in reference.iter().zip(&output_to_verify).enumerate() {
            assert!(
                (r - o).abs() <= ELEMENT_ERROR_BOUND,
                "use_audio_buffer_interface={use_audio_buffer_interface}, \
                 index={k}, reference={r}, output={o}"
            );
        }
    }

    fn dc_signal_atenuation(sample_rate: i32) -> f32 {
        const NUM_CHANNELS: usize = 1;
        let mut high_pass_filter = HighPassFilter::new(sample_rate, NUM_CHANNELS);
        // Use a sufficient long test sequence to reduce the impact of initial
        // transients/ringing of the HPF filter on the measurements.
        let mut audio_data = vec![vec![0.0f32; (sample_rate / 10) as usize]; 1];

        const MAX_DC_LEVEL: f32 = 32767.0;
        let mut energy_before_filtering = 0.0f32;
        let mut energy_after_filtering = 0.0f32;
        for _run in 0..2 {
            // Set input.
            energy_before_filtering = 0.0;
            for sample in audio_data[0].iter_mut() {
                *sample = MAX_DC_LEVEL;
                energy_before_filtering += *sample * *sample;
            }

            high_pass_filter.process(&mut audio_data);
            energy_after_filtering = 0.0;
            for &sample in &audio_data[0] {
                energy_after_filtering += sample * sample;
            }
        }
        10.0 * (energy_before_filtering / energy_after_filtering).log10()
    }

    #[test]
    fn reset_with_audio_buffer_interface() {
        let stream_config_stereo = StreamConfig::new(16000, 2, false);
        let stream_config_mono = StreamConfig::new(16000, 1, false);
        let x_mono = vec![1.0f32; 160];
        let x_stereo = vec![1.0f32; 320];
        let mut hpf = HighPassFilter::new(16000, 1);
        process_one_frame_as_audio_buffer(&x_mono, &stream_config_mono, &mut hpf);
        hpf.reset_channels(2);
        process_one_frame_as_audio_buffer(&x_stereo, &stream_config_stereo, &mut hpf);
        hpf.reset_channels(1);
        process_one_frame_as_audio_buffer(&x_mono, &stream_config_mono, &mut hpf);
        hpf.reset();
        process_one_frame_as_audio_buffer(&x_mono, &stream_config_mono, &mut hpf);
    }

    #[test]
    fn reset_with_vector_interface() {
        let stream_config_stereo = StreamConfig::new(16000, 2, false);
        let stream_config_mono = StreamConfig::new(16000, 1, false);
        let x_mono = vec![1.0f32; 160];
        let x_stereo = vec![1.0f32; 320];
        let mut hpf = HighPassFilter::new(16000, 1);
        process_one_frame_as_vector(&x_mono, &stream_config_mono, &mut hpf);
        hpf.reset_channels(2);
        process_one_frame_as_vector(&x_stereo, &stream_config_stereo, &mut hpf);
        hpf.reset_channels(1);
        process_one_frame_as_vector(&x_mono, &stream_config_mono, &mut hpf);
        hpf.reset();
        process_one_frame_as_vector(&x_mono, &stream_config_mono, &mut hpf);
    }

    #[test]
    fn mono_initial() {
        const REFERENCE_INPUT: [f32; 160] = [
            0.150254, 0.512488, -0.631245, 0.240938, 0.089080, -0.365440, -0.121169, 0.095748,
            1.000000, 0.773932, -0.377232, 0.848124, 0.202718, -0.017621, 0.199738, -0.057279,
            -0.034693, 0.416303, 0.393761, 0.396041, 0.187653, -0.337438, 0.200436, 0.455577,
            0.136624, 0.289150, 0.203131, -0.084798, 0.082124, -0.220010, 0.248266, -0.320554,
            -0.298701, -0.226218, -0.822794, 0.401962, 0.090876, -0.210968, 0.382936, -0.478291,
            -0.028572, -0.067474, 0.089204, 0.087430, -0.241695, -0.008398, -0.046076, 0.175416,
            0.305518, 0.309992, -0.241352, 0.021618, -0.339291, -0.311173, -0.001914, 0.428301,
            -0.215087, 0.103784, -0.063041, 0.312250, -0.304344, 0.009098, 0.154406, 0.307571,
            0.431537, 0.024014, -0.416832, -0.207440, -0.296664, 0.656846, -0.172033, 0.209054,
            -0.053772, 0.248326, -0.213741, -0.391871, -0.397490, 0.136428, -0.049568, -0.054788,
            0.396633, 0.081485, 0.055279, 0.443690, -0.224812, 0.194675, 0.233369, -0.068107,
            0.060270, -0.325801, -0.320801, 0.029308, 0.201837, 0.722528, -0.186366, 0.052351,
            -0.023053, -0.540192, -0.122671, -0.501532, 0.234847, -0.248165, 0.027971, -0.152171,
            0.084820, -0.167764, 0.136923, 0.206619, 0.478395, -0.054249, -0.597574, -0.234627,
            0.378548, -0.299619, 0.268543, 0.034666, 0.401492, -0.547983, -0.055248, -0.337538,
            0.812657, 0.230611, 0.385360, -0.295713, -0.130957, -0.076143, 0.306960, -0.077653,
            0.196049, -0.573390, -0.098885, -0.230155, -0.440716, 0.141956, 0.078802, 0.009356,
            -0.372703, 0.315083, 0.097859, -0.083575, 0.006397, -0.073216, -0.489105, -0.079827,
            -0.232329, -0.273644, -0.323162, -0.149105, -0.559646, 0.269458, 0.145333, -0.005597,
            -0.009717, -0.223051, 0.284676, -0.037228, -0.199679, 0.377651, -0.062813, -0.164607,
        ];
        const REFERENCE: [f32; 12] = [
            0.131826, 0.430194, -0.638357, 0.213868, 0.049683, -0.358489, -0.094094, 0.111697,
            0.891429, 0.563210, -0.539361, 0.598238,
        ];

        for use_audio_buffer_interface in [true, false] {
            run_bitexactness_test(1, use_audio_buffer_interface, &REFERENCE_INPUT, &REFERENCE);
        }
    }

    #[test]
    fn mono_converged() {
        const REFERENCE_INPUT: [f32; 480] = [
            0.150254, 0.512488, -0.631245, 0.240938, 0.089080, -0.365440, -0.121169, 0.095748,
            1.000000, 0.773932, -0.377232, 0.848124, 0.202718, -0.017621, 0.199738, -0.057279,
            -0.034693, 0.416303, 0.393761, 0.396041, 0.187653, -0.337438, 0.200436, 0.455577,
            0.136624, 0.289150, 0.203131, -0.084798, 0.082124, -0.220010, 0.248266, -0.320554,
            -0.298701, -0.226218, -0.822794, 0.401962, 0.090876, -0.210968, 0.382936, -0.478291,
            -0.028572, -0.067474, 0.089204, 0.087430, -0.241695, -0.008398, -0.046076, 0.175416,
            0.305518, 0.309992, -0.241352, 0.021618, -0.339291, -0.311173, -0.001914, 0.428301,
            -0.215087, 0.103784, -0.063041, 0.312250, -0.304344, 0.009098, 0.154406, 0.307571,
            0.431537, 0.024014, -0.416832, -0.207440, -0.296664, 0.656846, -0.172033, 0.209054,
            -0.053772, 0.248326, -0.213741, -0.391871, -0.397490, 0.136428, -0.049568, -0.054788,
            0.396633, 0.081485, 0.055279, 0.443690, -0.224812, 0.194675, 0.233369, -0.068107,
            0.060270, -0.325801, -0.320801, 0.029308, 0.201837, 0.722528, -0.186366, 0.052351,
            -0.023053, -0.540192, -0.122671, -0.501532, 0.234847, -0.248165, 0.027971, -0.152171,
            0.084820, -0.167764, 0.136923, 0.206619, 0.478395, -0.054249, -0.597574, -0.234627,
            0.378548, -0.299619, 0.268543, 0.034666, 0.401492, -0.547983, -0.055248, -0.337538,
            0.812657, 0.230611, 0.385360, -0.295713, -0.130957, -0.076143, 0.306960, -0.077653,
            0.196049, -0.573390, -0.098885, -0.230155, -0.440716, 0.141956, 0.078802, 0.009356,
            -0.372703, 0.315083, 0.097859, -0.083575, 0.006397, -0.073216, -0.489105, -0.079827,
            -0.232329, -0.273644, -0.323162, -0.149105, -0.559646, 0.269458, 0.145333, -0.005597,
            -0.009717, -0.223051, 0.284676, -0.037228, -0.199679, 0.377651, -0.062813, -0.164607,
            -0.082091, -0.236957, -0.313025, 0.705903, 0.462637, 0.085942, -0.351308, -0.241859,
            -0.049333, 0.221165, -0.372235, -0.651092, -0.404957, 0.093201, 0.109366, 0.126224,
            -0.036409, 0.051333, -0.133063, 0.240896, -0.380532, 0.127160, -0.237176, -0.093586,
            0.154478, 0.290379, -0.312329, 0.352297, 0.184480, -0.018965, -0.054555, -0.060811,
            -0.084705, 0.006440, 0.014333, 0.230847, 0.426721, 0.130481, -0.058605, 0.174712,
            0.051204, -0.287773, 0.265265, 0.085810, 0.037775, 0.143988, 0.073051, -0.263103,
            -0.045366, -0.040816, -0.148673, 0.470072, -0.244727, -0.135204, -0.198973, -0.328139,
            -0.053722, -0.076590, 0.427586, -0.069591, -0.297399, 0.448094, 0.345037, -0.064170,
            -0.420903, -0.124253, -0.043578, 0.077149, -0.072983, 0.123916, 0.109517, -0.349508,
            -0.264912, -0.207106, -0.141912, -0.089586, 0.003485, -0.846518, -0.127715, 0.347208,
            -0.298095, 0.260935, 0.097899, -0.008106, 0.050987, -0.437362, -0.023625, 0.448230,
            0.027484, 0.011562, -0.205167, -0.008611, 0.064930, 0.119156, -0.104183, -0.066078,
            0.565530, -0.631108, 0.623029, 0.094334, 0.279472, -0.465059, -0.164888, -0.077706,
            0.118130, -0.466746, 0.131800, -0.338936, 0.018497, 0.182304, 0.091398, 0.302547,
            0.281153, -0.181899, 0.071836, -0.263911, -0.369380, 0.258447, 0.000014, -0.015347,
            0.254619, 0.166159, 0.097865, 0.349389, 0.259834, 0.067003, -0.192925, -0.182080,
            0.333139, -0.450434, -0.006836, -0.544615, 0.285183, 0.240811, 0.000325, -0.019796,
            -0.694804, 0.162411, -0.612686, -0.648134, 0.022338, -0.265058, 0.114993, 0.189185,
            0.239697, -0.193148, 0.125581, 0.028122, 0.230849, 0.149832, 0.250919, -0.036871,
            -0.041136, 0.281627, -0.593466, -0.141009, -0.355074, -0.106915, 0.181276, 0.230753,
            -0.283631, -0.131643, 0.038292, -0.081563, 0.084345, 0.111763, -0.259882, -0.049416,
            -0.595824, 0.320077, -0.175802, -0.336422, -0.070966, -0.399242, -0.005829, -0.156680,
            0.608591, 0.318150, -0.697767, 0.123331, -0.390716, -0.071276, 0.045943, 0.208958,
            -0.076304, 0.440505, -0.134400, 0.091525, 0.185763, 0.023806, 0.246186, 0.090323,
            -0.219133, -0.504520, 0.519393, -0.168939, 0.028884, 0.157380, 0.031745, -0.252830,
            -0.130705, -0.034901, 0.413302, -0.240559, 0.219279, 0.086246, -0.065353, -0.295376,
            -0.079405, -0.024226, -0.410629, 0.053706, -0.229794, -0.026336, 0.093956, -0.252810,
            -0.080555, 0.097827, -0.513040, 0.289508, 0.677527, 0.268109, -0.088244, 0.119781,
            -0.289511, 0.524778, 0.262884, 0.220028, -0.244767, 0.089411, -0.156018, -0.087030,
            -0.159292, -0.286646, -0.253953, -0.058657, -0.474756, 0.169797, -0.032919, 0.195384,
            0.075355, 0.138131, -0.414465, -0.285118, -0.124915, 0.030645, 0.315431, -0.081032,
            0.352546, 0.132860, 0.328112, 0.035476, -0.183550, -0.413984, 0.043452, 0.228748,
            -0.081765, -0.151125, -0.086251, -0.306448, -0.137774, -0.050508, 0.012811, -0.017824,
            0.170841, 0.030549, 0.506935, 0.087197, 0.504274, -0.202080, 0.147146, -0.072728,
            0.167713, 0.165977, -0.610894, -0.370849, -0.402698, 0.112297, 0.410855, -0.091330,
            0.227008, 0.152454, -0.293884, 0.111074, -0.210121, 0.423728, -0.009101, 0.457188,
            -0.118785, 0.164720, -0.017547, -0.565046, -0.274461, 0.171169, -0.015338, -0.312635,
            -0.175044, 0.069729, -0.277504, 0.272454, -0.179049, 0.505495, -0.301774, 0.055664,
            -0.425058, -0.202222, -0.165787, 0.112155, 0.263284, 0.083972, -0.104256, 0.227892,
            0.223253, 0.033592, 0.159638, 0.115358, -0.275811, 0.212265, -0.183658, -0.168768,
        ];
        const REFERENCE: [f32; 12] = [
            -0.232532, -0.066054, 0.094511, -0.021924, 0.128477, 0.135562, -0.210019, 0.004422,
            -0.474193, 0.400765, -0.085890, -0.211323,
        ];

        for use_audio_buffer_interface in [true, false] {
            run_bitexactness_test(1, use_audio_buffer_interface, &REFERENCE_INPUT, &REFERENCE);
        }
    }

    #[test]
    fn dc_signal_atenuation_16() {
        let attenuation_db = dc_signal_atenuation(16000);
        assert!(attenuation_db >= 47.3, "attenuation_db={attenuation_db}");
    }

    #[test]
    fn dc_signal_atenuation_32() {
        let attenuation_db = dc_signal_atenuation(32000);
        assert!(attenuation_db >= 47.3, "attenuation_db={attenuation_db}");
    }

    #[test]
    fn dc_signal_atenuation_48() {
        let attenuation_db = dc_signal_atenuation(48000);
        assert!(attenuation_db >= 47.3, "attenuation_db={attenuation_db}");
    }
}
