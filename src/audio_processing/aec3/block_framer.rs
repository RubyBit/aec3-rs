use crate::audio_processing::aec3::aec3_common::{BLOCK_SIZE, SUB_FRAME_LENGTH};
use crate::audio_processing::aec3::block::Block;

/// Reconstructs 80-sample subframes from 64-sample multiband blocks.
pub struct BlockFramer {
    num_bands: usize,
    num_channels: usize,
    buffer: Vec<Vec<Vec<f32>>>,
}

impl BlockFramer {
    pub fn new(num_bands: usize, num_channels: usize) -> Self {
        assert!(num_bands > 0, "number of bands must be positive");
        assert!(num_channels > 0, "number of channels must be positive");

        let buffer = (0..num_bands)
            .map(|_| {
                (0..num_channels)
                    .map(|_| vec![0.0f32; BLOCK_SIZE])
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();

        Self {
            num_bands,
            num_channels,
            buffer,
        }
    }

    pub fn insert_block(&mut self, block: &Block) {
        assert_eq!(self.num_bands, block.num_bands());
        assert_eq!(self.num_channels, block.num_channels());
        for band in 0..self.num_bands {
            for channel in 0..self.num_channels {
                let buffered = &mut self.buffer[band][channel];
                assert!(buffered.is_empty());
                buffered.extend_from_slice(block.view(band, channel));
            }
        }
    }

    pub fn insert_block_and_extract_sub_frame(
        &mut self,
        block: &Block,
        sub_frame: &mut [Vec<Vec<f32>>],
    ) {
        assert_eq!(self.num_bands, block.num_bands());
        assert_eq!(self.num_channels, block.num_channels());
        assert_eq!(self.num_bands, sub_frame.len());
        for band in 0..self.num_bands {
            assert_eq!(self.num_channels, sub_frame[band].len());
            for channel in 0..self.num_channels {
                let buffered = &mut self.buffer[band][channel];
                assert!(buffered.len() + BLOCK_SIZE >= SUB_FRAME_LENGTH);
                assert!(buffered.len() <= BLOCK_SIZE);
                assert_eq!(SUB_FRAME_LENGTH, sub_frame[band][channel].len());

                let samples_to_frame = SUB_FRAME_LENGTH - buffered.len();
                assert!(samples_to_frame <= BLOCK_SIZE);

                let source = block.view(band, channel);
                sub_frame[band][channel][..buffered.len()].copy_from_slice(buffered);
                sub_frame[band][channel][buffered.len()..SUB_FRAME_LENGTH]
                    .copy_from_slice(&source[..samples_to_frame]);

                buffered.clear();
                buffered.extend_from_slice(&source[samples_to_frame..]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_processing::aec3::aec3_common::{
        BLOCK_SIZE, SUB_FRAME_LENGTH, num_bands_for_rate,
    };

    const SAMPLE_RATES: [i32; 3] = [16_000, 32_000, 48_000];

    fn compute_sample_value(
        chunk_counter: usize,
        chunk_size: usize,
        band: usize,
        channel: usize,
        sample_index: usize,
        offset: i32,
    ) -> f32 {
        let value = chunk_counter * chunk_size + sample_index + channel;
        (100 + value as i32 + offset) as f32 + 5000.0 * band as f32
    }

    fn make_tensor(num_bands: usize, num_channels: usize, length: usize) -> Vec<Vec<Vec<f32>>> {
        (0..num_bands)
            .map(|_| {
                (0..num_channels)
                    .map(|_| vec![0.0f32; length])
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    }

    fn fill_block(block_counter: usize, block: &mut Block) {
        for band_idx in 0..block.num_bands() {
            for channel_idx in 0..block.num_channels() {
                for (sample_idx, sample) in
                    block.view_mut(band_idx, channel_idx).iter_mut().enumerate()
                {
                    *sample = compute_sample_value(
                        block_counter,
                        BLOCK_SIZE,
                        band_idx,
                        channel_idx,
                        sample_idx,
                        0,
                    );
                }
            }
        }
    }

    fn verify_sub_frame(sub_frame_counter: usize, offset: i32, sub_frame: &[Vec<Vec<f32>>]) {
        for (band_idx, band) in sub_frame.iter().enumerate() {
            for (channel_idx, channel) in band.iter().enumerate() {
                for (sample_idx, &sample) in channel.iter().enumerate() {
                    let reference = compute_sample_value(
                        sub_frame_counter,
                        SUB_FRAME_LENGTH,
                        band_idx,
                        channel_idx,
                        sample_idx,
                        offset,
                    );
                    assert!(
                        (reference - sample).abs() < f32::EPSILON,
                        "Mismatch at band {band_idx}, channel {channel_idx}, sample {sample_idx}: expected {reference}, got {sample}"
                    );
                }
            }
        }
    }

    fn run_framer_test(sample_rate_hz: i32, num_channels: usize) {
        const NUM_SUB_FRAMES: usize = 10;
        let num_bands = num_bands_for_rate(sample_rate_hz);
        let mut block = Block::new(num_bands, num_channels);
        let mut sub_frame = make_tensor(num_bands, num_channels, SUB_FRAME_LENGTH);
        let mut framer = BlockFramer::new(num_bands, num_channels);

        let mut block_counter = 0usize;
        for sub_frame_idx in 0..NUM_SUB_FRAMES {
            fill_block(block_counter, &mut block);
            block_counter += 1;
            framer.insert_block_and_extract_sub_frame(&block, &mut sub_frame);
            if sub_frame_idx > 1 {
                verify_sub_frame(sub_frame_idx, -64, &sub_frame);
            }

            if (sub_frame_idx + 1) % 4 == 0 {
                fill_block(block_counter, &mut block);
                block_counter += 1;
                framer.insert_block(&block);
            }
        }
    }

    #[test]
    fn block_framer_produces_expected_frames() {
        for &rate in &SAMPLE_RATES {
            for &channels in &[1usize, 2, 4, 8] {
                run_framer_test(rate, channels);
            }
        }
    }

    #[test]
    #[should_panic]
    fn insert_block_and_extract_panics_on_wrong_sub_frame_length() {
        let mut framer = BlockFramer::new(1, 1);
        let block = Block::new(1, 1);
        let mut sub_frame = make_tensor(1, 1, SUB_FRAME_LENGTH - 1);
        framer.insert_block_and_extract_sub_frame(&block, &mut sub_frame);
    }

    #[test]
    #[should_panic]
    fn insert_block_panics_when_buffer_not_empty() {
        let mut framer = BlockFramer::new(1, 1);
        let block = Block::new(1, 1);
        let mut sub_frame = make_tensor(1, 1, SUB_FRAME_LENGTH);
        // Need four extract calls to drain the initial buffer.
        for _ in 0..4 {
            framer.insert_block_and_extract_sub_frame(&block, &mut sub_frame);
        }
        // At this point the buffer is empty and InsertBlock is allowed once.
        framer.insert_block(&block);
        // Calling insert_block again without another four extracts should panic.
        framer.insert_block(&block);
    }

    #[test]
    #[should_panic]
    fn zero_bands_not_allowed() {
        BlockFramer::new(0, 1);
    }

    #[test]
    #[should_panic]
    fn zero_channels_not_allowed() {
        BlockFramer::new(1, 0);
    }

    fn panics(f: impl FnOnce()) -> bool {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err()
    }

    // Verifies that the BlockFramer panics if the InsertBlockAndExtractSubFrame
    // method is called for inputs with the wrong number of bands or band lengths.
    fn wrongly_sized_insert_and_extract_parameters_panics(
        sample_rate_hz: i32,
        correct_num_channels: usize,
        num_block_bands: usize,
        num_block_channels: usize,
        num_sub_frame_bands: usize,
        num_sub_frame_channels: usize,
        sub_frame_length: usize,
    ) -> bool {
        let correct_num_bands = num_bands_for_rate(sample_rate_hz);

        let block = Block::new(num_block_bands, num_block_channels);
        let mut sub_frame = make_tensor(
            num_sub_frame_bands,
            num_sub_frame_channels,
            sub_frame_length,
        );
        let mut framer = BlockFramer::new(correct_num_bands, correct_num_channels);
        panics(|| framer.insert_block_and_extract_sub_frame(&block, &mut sub_frame))
    }

    // Verifies that the BlockFramer panics if the InsertBlock method is called for
    // inputs with the wrong number of bands or band lengths.
    fn wrongly_sized_insert_parameter_panics(
        sample_rate_hz: i32,
        correct_num_channels: usize,
        num_block_bands: usize,
        num_block_channels: usize,
    ) -> bool {
        let correct_num_bands = num_bands_for_rate(sample_rate_hz);

        let correct_block = Block::new(correct_num_bands, correct_num_channels);
        let wrong_block = Block::new(num_block_bands, num_block_channels);
        let mut sub_frame = make_tensor(correct_num_bands, correct_num_channels, SUB_FRAME_LENGTH);
        let mut framer = BlockFramer::new(correct_num_bands, correct_num_channels);
        for _ in 0..4 {
            framer.insert_block_and_extract_sub_frame(&correct_block, &mut sub_frame);
        }

        panics(|| framer.insert_block(&wrong_block))
    }

    // Verifies that the BlockFramer panics if the InsertBlock method is called
    // after a wrong number of previous InsertBlockAndExtractSubFrame method calls
    // have been made.
    fn wrongly_insert_order_panics(
        sample_rate_hz: i32,
        num_channels: usize,
        num_preceeding_api_calls: usize,
    ) -> bool {
        let correct_num_bands = num_bands_for_rate(sample_rate_hz);

        let block = Block::new(correct_num_bands, num_channels);
        let mut sub_frame = make_tensor(correct_num_bands, num_channels, SUB_FRAME_LENGTH);
        let mut framer = BlockFramer::new(correct_num_bands, num_channels);
        for _ in 0..num_preceeding_api_calls {
            framer.insert_block_and_extract_sub_frame(&block, &mut sub_frame);
        }

        panics(|| framer.insert_block(&block))
    }

    #[test]
    fn wrong_number_of_bands_in_block_for_insert_block_and_extract_sub_frame() {
        for rate in SAMPLE_RATES {
            for correct_num_channels in [1, 2, 8] {
                let correct_num_bands = num_bands_for_rate(rate);
                let wrong_num_bands = (correct_num_bands % 3) + 1;
                assert!(
                    wrongly_sized_insert_and_extract_parameters_panics(
                        rate,
                        correct_num_channels,
                        wrong_num_bands,
                        correct_num_channels,
                        correct_num_bands,
                        correct_num_channels,
                        SUB_FRAME_LENGTH,
                    ),
                    "Sample rate: {rate}, number of channels: {correct_num_channels}"
                );
            }
        }
    }

    #[test]
    fn wrong_number_of_channels_in_block_for_insert_block_and_extract_sub_frame() {
        for rate in SAMPLE_RATES {
            for correct_num_channels in [1, 2, 8] {
                let correct_num_bands = num_bands_for_rate(rate);
                let wrong_num_channels = correct_num_channels + 1;
                assert!(
                    wrongly_sized_insert_and_extract_parameters_panics(
                        rate,
                        correct_num_channels,
                        correct_num_bands,
                        wrong_num_channels,
                        correct_num_bands,
                        correct_num_channels,
                        SUB_FRAME_LENGTH,
                    ),
                    "Sample rate: {rate}, number of channels: {correct_num_channels}"
                );
            }
        }
    }

    #[test]
    fn wrong_number_of_bands_in_sub_frame_for_insert_block_and_extract_sub_frame() {
        for rate in SAMPLE_RATES {
            for correct_num_channels in [1, 2, 8] {
                let correct_num_bands = num_bands_for_rate(rate);
                let wrong_num_bands = (correct_num_bands % 3) + 1;
                assert!(
                    wrongly_sized_insert_and_extract_parameters_panics(
                        rate,
                        correct_num_channels,
                        correct_num_bands,
                        correct_num_channels,
                        wrong_num_bands,
                        correct_num_channels,
                        SUB_FRAME_LENGTH,
                    ),
                    "Sample rate: {rate}, number of channels: {correct_num_channels}"
                );
            }
        }
    }

    #[test]
    fn wrong_number_of_channels_in_sub_frame_for_insert_block_and_extract_sub_frame() {
        for rate in SAMPLE_RATES {
            for correct_num_channels in [1, 2, 8] {
                let correct_num_bands = num_bands_for_rate(rate);
                let wrong_num_channels = correct_num_channels + 1;
                assert!(
                    wrongly_sized_insert_and_extract_parameters_panics(
                        rate,
                        correct_num_channels,
                        correct_num_bands,
                        correct_num_channels,
                        correct_num_bands,
                        wrong_num_channels,
                        SUB_FRAME_LENGTH,
                    ),
                    "Sample rate: {rate}, number of channels: {correct_num_channels}"
                );
            }
        }
    }

    #[test]
    fn wrong_number_of_samples_in_sub_frame_for_insert_block_and_extract_sub_frame() {
        let correct_num_channels = 1;
        for rate in SAMPLE_RATES {
            let correct_num_bands = num_bands_for_rate(rate);
            assert!(
                wrongly_sized_insert_and_extract_parameters_panics(
                    rate,
                    correct_num_channels,
                    correct_num_bands,
                    correct_num_channels,
                    correct_num_bands,
                    correct_num_channels,
                    SUB_FRAME_LENGTH - 1,
                ),
                "Sample rate: {rate}, number of channels: {correct_num_channels}"
            );
        }
    }

    #[test]
    fn wrong_number_of_bands_in_block_for_insert_block() {
        for rate in SAMPLE_RATES {
            for correct_num_channels in [1, 2, 8] {
                let correct_num_bands = num_bands_for_rate(rate);
                let wrong_num_bands = (correct_num_bands % 3) + 1;
                assert!(
                    wrongly_sized_insert_parameter_panics(
                        rate,
                        correct_num_channels,
                        wrong_num_bands,
                        correct_num_channels,
                    ),
                    "Sample rate: {rate}, number of channels: {correct_num_channels}"
                );
            }
        }
    }

    #[test]
    fn wrong_number_of_channels_in_block_for_insert_block() {
        for rate in SAMPLE_RATES {
            for correct_num_channels in [1, 2, 8] {
                let correct_num_bands = num_bands_for_rate(rate);
                let wrong_num_channels = correct_num_channels + 1;
                assert!(
                    wrongly_sized_insert_parameter_panics(
                        rate,
                        correct_num_channels,
                        correct_num_bands,
                        wrong_num_channels,
                    ),
                    "Sample rate: {rate}, number of channels: {correct_num_channels}"
                );
            }
        }
    }

    #[test]
    fn wrong_number_of_preceeding_api_calls_for_insert_block() {
        for num_channels in [1, 2, 8] {
            for rate in SAMPLE_RATES {
                for num_calls in 0..4 {
                    assert!(
                        wrongly_insert_order_panics(rate, num_channels, num_calls),
                        "Sample rate: {rate}, Num channels: {num_channels}, \
                         Num preceeding InsertBlockAndExtractSubFrame calls: {num_calls}"
                    );
                }
            }
        }
    }
}
