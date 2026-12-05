use std::collections::VecDeque;

use crate::audio_processing::audio_buffer::AudioBuffer;

/// Applies a fixed sample delay to every channel and band of an AudioBuffer
/// partitioned into frequency bands (split-band representation).
pub struct BlockDelayBuffer {
    frame_length: usize,
    delay: usize,
    /// One FIFO per channel and band, indexed `[channel][band]`.
    bufs: Vec<Vec<VecDeque<f32>>>,
}

impl BlockDelayBuffer {
    pub fn new(
        num_channels: usize,
        num_bands: usize,
        frame_length: usize,
        delay_samples: usize,
    ) -> Self {
        let bufs = (0..num_channels)
            .map(|_| {
                (0..num_bands)
                    .map(|_| {
                        let mut dq = VecDeque::with_capacity(delay_samples + frame_length);
                        dq.extend(std::iter::repeat_n(0.0, delay_samples));
                        dq
                    })
                    .collect()
            })
            .collect();
        Self {
            frame_length,
            delay: delay_samples,
            bufs,
        }
    }

    pub fn delay_signal(&mut self, frame: &mut AudioBuffer) {
        assert_eq!(frame.num_channels(), self.bufs.len());
        if self.delay == 0 {
            return;
        }

        assert_eq!(frame.num_frames_per_band(), self.frame_length);

        let num_bands = frame.num_bands();
        for (ch, channel_bufs) in self.bufs.iter_mut().enumerate() {
            assert_eq!(num_bands, channel_bufs.len());
            for (band, buf) in channel_bufs.iter_mut().enumerate() {
                let data = frame.split_band_mut(ch, band);
                for sample in data.iter_mut().take(self.frame_length) {
                    let out = buf.pop_front().unwrap_or(0.0);
                    buf.push_back(*sample);
                    *sample = out;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_processing::aec3::aec3_common::num_bands_for_rate;
    use crate::audio_processing::audio_buffer::AudioBuffer;

    fn sample_value(sample_index: usize) -> f32 {
        (sample_index % 32768) as f32
    }

    #[test]
    fn correct_delay_applied() {
        for &delay in &[0usize, 1, 27, 160, 4321, 7021] {
            for &rate in &[16_000usize, 32_000, 48_000] {
                let mut audio_buffer = AudioBuffer::from_sample_rates(rate, 1, rate, 1, rate);
                if rate > 16_000 {
                    audio_buffer.split_into_frequency_bands();
                }

                let num_bands = audio_buffer.num_bands();
                let subband_frame_length = audio_buffer.num_frames_per_band();

                let mut delay_buffer =
                    BlockDelayBuffer::new(1, num_bands, subband_frame_length, delay);

                const NUM_FRAMES_TO_PROCESS: usize = 20;
                for frame_index in 0..NUM_FRAMES_TO_PROCESS {
                    let first_sample_index = frame_index * subband_frame_length;
                    // Populate input frame per-band for channel 0
                    for band in 0..num_bands {
                        let dest = audio_buffer.split_band_mut(0, band);
                        for i in 0..subband_frame_length {
                            dest[i] = sample_value(first_sample_index + i);
                        }
                    }

                    delay_buffer.delay_signal(&mut audio_buffer);

                    for k in 0..num_bands {
                        let dest = audio_buffer.split_band(0, k);
                        let mut sample_index = first_sample_index;
                        for i in 0..subband_frame_length {
                            if sample_index < delay {
                                assert_eq!(0.0f32, dest[i]);
                            } else {
                                assert_eq!(sample_value(sample_index - delay), dest[i]);
                            }
                            sample_index += 1;
                        }
                    }
                }
            }
        }
    }

    // Faithful port of upstream's `BlockDelayBufferTest.CorrectDelayApplied`,
    // including its `num_channels` parameter (1, 2, 4), which
    // `correct_delay_applied` above drops.
    #[test]
    fn correct_delay_applied_all_channels() {
        for delay in [0usize, 1, 27, 160, 4321, 7021] {
            for rate in [16_000usize, 32_000, 48_000] {
                for num_channels in [1usize, 2, 4] {
                    let trace =
                        format!("Sample rate: {rate}, Delay: {delay}, Channels: {num_channels}");
                    let num_bands = num_bands_for_rate(rate as i32);
                    let subband_frame_length = 160;

                    let mut delay_buffer =
                        BlockDelayBuffer::new(num_channels, num_bands, subband_frame_length, delay);

                    const NUM_FRAMES_TO_PROCESS: usize = 20;
                    for frame_index in 0..NUM_FRAMES_TO_PROCESS {
                        let mut audio_buffer = AudioBuffer::from_sample_rates(
                            rate,
                            num_channels,
                            rate,
                            num_channels,
                            rate,
                        );
                        if rate > 16_000 {
                            audio_buffer.split_into_frequency_bands();
                        }
                        let first_sample_index = frame_index * subband_frame_length;
                        for ch in 0..num_channels {
                            for band in 0..num_bands {
                                let dest = audio_buffer.split_band_mut(ch, band);
                                for (i, sample) in
                                    dest.iter_mut().take(subband_frame_length).enumerate()
                                {
                                    *sample = sample_value(first_sample_index + i);
                                }
                            }
                        }
                        delay_buffer.delay_signal(&mut audio_buffer);

                        for ch in 0..num_channels {
                            for band in 0..num_bands {
                                let dest = audio_buffer.split_band(ch, band);
                                for (i, &actual) in
                                    dest.iter().take(subband_frame_length).enumerate()
                                {
                                    let sample_index = first_sample_index + i;
                                    let expected = if sample_index < delay {
                                        0.0
                                    } else {
                                        sample_value(sample_index - delay)
                                    };
                                    assert_eq!(
                                        expected, actual,
                                        "{trace}, frame {frame_index}, ch {ch}, band {band}, i {i}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
