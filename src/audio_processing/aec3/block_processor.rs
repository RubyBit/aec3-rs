use crate::api::config::EchoCanceller3Config;
use crate::api::control::Metrics;
use crate::audio_processing::aec3::aec3_common::{num_bands_for_rate, valid_full_band_rate};
use crate::audio_processing::aec3::block::Block;
use crate::audio_processing::aec3::block_processor_metrics::BlockProcessorMetrics;
use crate::audio_processing::aec3::delay_estimate::DelayEstimate;
use crate::audio_processing::aec3::echo_path_variability::{DelayAdjustment, EchoPathVariability};
use crate::audio_processing::aec3::echo_remover::EchoRemover;
use crate::audio_processing::aec3::render_delay_buffer::{BufferingEvent, RenderDelayBuffer};
use crate::audio_processing::aec3::render_delay_controller::RenderDelayController;
use crate::audio_processing::logging::apm_data_dumper::ApmDataDumper;

/// High-level coordinator for the AEC3 pipeline that processes blocks of capture/render audio.
pub struct BlockProcessor {
    #[allow(dead_code)]
    data_dumper: ApmDataDumper,
    config: EchoCanceller3Config,
    capture_properly_started: bool,
    render_properly_started: bool,
    sample_rate_hz: i32,
    render_buffer: RenderDelayBuffer,
    delay_controller: Option<RenderDelayController>,
    echo_remover: EchoRemover,
    metrics: BlockProcessorMetrics,
    render_event: BufferingEvent,
    capture_call_counter: usize,
    estimated_delay: Option<DelayEstimate>,
}

impl BlockProcessor {
    /// Creates a block processor with internally constructed submodules.
    pub fn new(
        config: EchoCanceller3Config,
        sample_rate_hz: i32,
        num_render_channels: usize,
        num_capture_channels: usize,
    ) -> Self {
        let render_buffer =
            RenderDelayBuffer::new(config.clone(), sample_rate_hz, num_render_channels);
        let delay_controller = (!config.delay.use_external_delay_estimator)
            .then(|| RenderDelayController::new(&config, sample_rate_hz, num_capture_channels));
        let echo_remover = EchoRemover::new(
            config.clone(),
            sample_rate_hz,
            num_render_channels,
            num_capture_channels,
        );
        Self::with_components(
            config,
            sample_rate_hz,
            render_buffer,
            delay_controller,
            echo_remover,
        )
    }

    /// Creates a block processor with injected submodules (primarily for testing).
    pub fn with_components(
        config: EchoCanceller3Config,
        sample_rate_hz: i32,
        render_buffer: RenderDelayBuffer,
        delay_controller: Option<RenderDelayController>,
        echo_remover: EchoRemover,
    ) -> Self {
        assert!(valid_full_band_rate(sample_rate_hz));
        Self {
            data_dumper: ApmDataDumper::new_unique(),
            config,
            capture_properly_started: false,
            render_properly_started: false,
            sample_rate_hz,
            render_buffer,
            delay_controller,
            echo_remover,
            metrics: BlockProcessorMetrics::new(),
            render_event: BufferingEvent::None,
            capture_call_counter: 0,
            estimated_delay: None,
        }
    }

    /// Processes a capture block and, if available, produces the linear echo estimate.
    pub fn process_capture(
        &mut self,
        echo_path_gain_change: bool,
        capture_signal_saturation: bool,
        linear_output: Option<&mut Block>,
        capture_block: &mut Block,
    ) {
        let expected_bands = num_bands_for_rate(self.sample_rate_hz);
        assert_eq!(expected_bands, capture_block.num_bands());
        assert!(expected_bands > 0);
        assert!(capture_block.num_channels() > 0);

        self.capture_call_counter += 1;

        if !self.render_properly_started {
            self.render_buffer.handle_skipped_capture_processing();
            return;
        }
        if !self.capture_properly_started {
            self.capture_properly_started = true;
            self.render_buffer.reset();
            if let Some(controller) = &mut self.delay_controller {
                controller.reset(true);
            }
        }

        let mut echo_path_variability =
            EchoPathVariability::new(echo_path_gain_change, DelayAdjustment::None, false);

        if matches!(self.render_event, BufferingEvent::RenderOverrun) {
            echo_path_variability.delay_change = DelayAdjustment::BufferFlush;
            if let Some(controller) = &mut self.delay_controller {
                controller.reset(true);
            }
        }
        self.render_event = BufferingEvent::None;

        let buffer_event = self.render_buffer.prepare_capture_processing();
        if matches!(buffer_event, BufferingEvent::RenderUnderrun) {
            if let Some(controller) = &mut self.delay_controller {
                controller.reset(false);
            }
        }

        let has_delay_estimator = !self.config.delay.use_external_delay_estimator;
        if has_delay_estimator {
            if let Some(controller) = &mut self.delay_controller {
                self.estimated_delay = controller.get_delay(
                    self.render_buffer.downsampled_render_buffer(),
                    self.render_buffer.delay(),
                    capture_block,
                );
                if let Some(delay) = self.estimated_delay {
                    let delay_changed = self.render_buffer.align_from_delay(delay.delay);
                    if delay_changed {
                        echo_path_variability.delay_change = DelayAdjustment::NewDetectedDelay;
                    }
                }
                echo_path_variability.clock_drift = controller.has_clockdrift();
            }
        } else {
            self.render_buffer.align_from_external_delay();
            self.estimated_delay = None;
        }

        if has_delay_estimator || self.render_buffer.has_received_buffer_delay() {
            let render_view = self.render_buffer.render_buffer();
            let mut linear_output = linear_output;
            let linear_view = linear_output.as_mut().map(|output| &mut **output);
            self.echo_remover.process_capture(
                echo_path_variability,
                capture_signal_saturation,
                self.estimated_delay,
                &render_view,
                linear_view,
                capture_block,
            );
        }

        self.metrics.update_capture(false);
    }

    /// Buffers a render block ahead of capture processing.
    pub fn buffer_render(&mut self, render_block: &Block) {
        let expected_bands = num_bands_for_rate(self.sample_rate_hz);
        assert_eq!(expected_bands, render_block.num_bands());
        assert!(expected_bands > 0);
        assert!(render_block.num_channels() > 0);

        self.render_event = self.render_buffer.insert(render_block);
        self.metrics
            .update_render(!matches!(self.render_event, BufferingEvent::None));
        self.render_properly_started = true;
        if let Some(controller) = &mut self.delay_controller {
            controller.log_render_call();
        }
    }

    /// Propagates leakage detection to the echo remover.
    pub fn update_echo_leakage_status(&mut self, leakage_detected: bool) {
        self.echo_remover
            .update_echo_leakage_status(leakage_detected);
    }

    /// Propagates capture output usage to the echo remover.
    pub fn set_capture_output_usage(&mut self, capture_output_used: bool) {
        self.echo_remover
            .set_capture_output_usage(capture_output_used);
    }

    /// Applies an externally supplied buffer delay hint (in milliseconds).
    pub fn set_audio_buffer_delay(&mut self, delay_ms: i32) {
        self.render_buffer.set_audio_buffer_delay(delay_ms);
    }

    #[cfg(test)]
    pub(crate) fn echo_remover(&self) -> &EchoRemover {
        &self.echo_remover
    }

    /// Returns the current echo control metrics, including delay information.
    pub fn get_metrics(&self) -> Metrics {
        let mut metrics = self.echo_remover.metrics();
        const BLOCK_SIZE_MS: i32 = 4;
        if self.capture_properly_started {
            let delay_blocks = self.render_buffer.delay() as i32;
            metrics.delay_ms = delay_blocks * BLOCK_SIZE_MS;
            metrics.delay_estimated = self.estimated_delay.is_some();
        } else {
            metrics.delay_ms = 0;
            metrics.delay_estimated = false;
        }
        metrics
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_processing::aec3::aec3_common::{
        BLOCK_SIZE, NUM_BLOCKS_PER_SECOND, num_bands_for_rate,
    };

    fn make_block(num_bands: usize, num_channels: usize, value: f32) -> Block {
        Block::with_value(num_bands, num_channels, value)
    }

    fn run_basic_setup_and_api_call_test(sample_rate_hz: i32, num_iterations: usize) {
        let config = EchoCanceller3Config::default();
        let num_bands = num_bands_for_rate(sample_rate_hz);
        let render_channels = 1usize;
        let capture_channels = 1usize;
        let mut processor =
            BlockProcessor::new(config, sample_rate_hz, render_channels, capture_channels);
        let render_block = make_block(num_bands, render_channels, 1_000.0);
        let mut capture_block = make_block(num_bands, capture_channels, 1_000.0);
        for _ in 0..num_iterations {
            processor.buffer_render(&render_block);
            processor.process_capture(false, false, None, &mut capture_block);
            processor.update_echo_leakage_status(false);
        }
    }

    #[test]
    fn basic_setup_and_api_calls() {
        for rate in [16_000, 32_000, 48_000] {
            run_basic_setup_and_api_call_test(rate, 1);
        }
    }

    #[test]
    fn delay_not_estimated_before_any_audio() {
        let processor = BlockProcessor::new(EchoCanceller3Config::default(), 16_000, 1, 1);
        assert!(!processor.get_metrics().delay_estimated);
    }

    #[test]
    fn test_longer_call() {
        run_basic_setup_and_api_call_test(16_000, 20 * NUM_BLOCKS_PER_SECOND);
    }

    /// Drives the full block pipeline, delay estimation included, with white
    /// noise through a fixed echo path, and checks that the linear filter
    /// converges and its output is what the echo remover goes on to use.
    ///
    /// Not an upstream test. Upstream verifies convergence on `Subtractor`
    /// alone (`subtractor_unittest.cc`, ported in `subtractor.rs`), and its
    /// `EchoRemover` and `BlockProcessor` tests never reach the linear path:
    /// `BasicEchoRemoval` plays render for 10 blocks in 100 and passes no
    /// delay estimate, and the `BlockProcessor` integration tests are mocks
    /// and disabled. This covers the wiring between them, which is where the
    /// `UsableLinearEstimate()` branch of `EchoRemover` lives.
    fn run_linear_filter_convergence_test(
        sample_rate_hz: i32,
        num_channels: usize,
        delay_samples: usize,
    ) {
        use crate::test_support::echo_canceller_test_tools::{
            DelayBuffer, randomize_sample_vector,
        };
        use crate::test_support::random::Random;

        const NUM_BLOCKS: usize = 4 * NUM_BLOCKS_PER_SECOND;
        const MEASURE_FROM_BLOCK: usize = 3 * NUM_BLOCKS_PER_SECOND;
        const ECHO_PATH_GAIN: f32 = 0.5;

        let context =
            format!("rate {sample_rate_hz}, channels {num_channels}, delay {delay_samples}");
        let num_bands = num_bands_for_rate(sample_rate_hz);
        let mut processor = BlockProcessor::new(
            EchoCanceller3Config::default(),
            sample_rate_hz,
            num_channels,
            num_channels,
        );
        let mut rng = Random::new(42);
        let mut echo_paths: Vec<Vec<DelayBuffer<f32>>> = (0..num_bands)
            .map(|_| {
                (0..num_channels)
                    .map(|_| DelayBuffer::new(delay_samples))
                    .collect()
            })
            .collect();

        let mut render = Block::new(num_bands, num_channels);
        let mut capture = Block::new(num_bands, num_channels);
        let mut linear_output = Block::new(1, num_channels);
        let mut capture_energy = 0.0f64;
        let mut linear_energy = 0.0f64;

        for k in 0..NUM_BLOCKS {
            for (band, band_paths) in echo_paths.iter_mut().enumerate() {
                for (ch, echo_path) in band_paths.iter_mut().enumerate() {
                    randomize_sample_vector(&mut rng, render.view_mut(band, ch));
                    let y = capture.view_mut(band, ch);
                    echo_path.delay(render.view(band, ch), y);
                    y.iter_mut().for_each(|v| *v *= ECHO_PATH_GAIN);
                }
            }

            if k >= MEASURE_FROM_BLOCK {
                capture_energy += capture
                    .view(0, 0)
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>();
            }

            processor.buffer_render(&render);
            processor.process_capture(false, false, Some(&mut linear_output), &mut capture);

            if k >= MEASURE_FROM_BLOCK {
                linear_energy += linear_output
                    .view(0, 0)
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>();
            }
        }

        assert!(processor.get_metrics().delay_estimated, "{context}");
        let aec_state = processor.echo_remover().aec_state();
        assert!(aec_state.usable_linear_estimate(), "{context}");
        // Same bound as upstream's `Subtractor.Convergence`.
        let ratio = linear_energy / capture_energy;
        assert!(ratio < 0.1, "{context}: linear output / capture = {ratio}");
    }

    #[test]
    fn linear_filter_converges_end_to_end() {
        // No delays below 64: the lag aggregator subtracts
        // `delay.delay_headroom_samples` (32) and floors at zero, as upstream
        // does, so echo arriving within ~40 samples of the render signal is
        // never aligned and the filter does not converge. Real audio paths
        // always add more delay than that.
        for rate in [16_000, 32_000, 48_000] {
            for delay_samples in [64, 150, 301, 1_000, 2_000] {
                run_linear_filter_convergence_test(rate, 1, delay_samples);
            }
        }
    }

    #[test]
    fn linear_filter_converges_end_to_end_stereo() {
        run_linear_filter_convergence_test(16_000, 2, 150);
    }

    #[test]
    #[should_panic]
    fn verify_render_num_bands_check() {
        let config = EchoCanceller3Config::default();
        let mut processor = BlockProcessor::new(config, 16_000, 1, 1);
        let block = make_block(2, 1, 0.0);
        processor.buffer_render(&block);
    }

    #[test]
    #[should_panic]
    fn verify_capture_num_bands_check() {
        let config = EchoCanceller3Config::default();
        let mut processor = BlockProcessor::new(config, 16_000, 1, 1);
        let render_block = make_block(1, 1, 0.0);
        let mut capture_block = make_block(2, 1, 0.0);
        processor.buffer_render(&render_block);
        processor.process_capture(false, false, None, &mut capture_block);
    }

    fn panics(f: impl FnOnce()) -> bool {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err()
    }

    fn wrong_num_bands_for_rate(sample_rate_hz: i32) -> usize {
        let num_bands = num_bands_for_rate(sample_rate_hz);
        if num_bands < 3 { num_bands + 1 } else { 1 }
    }

    // Upstream's `BlockProcessorDeathTest.VerifyRenderNumBandsCheck`, over all
    // three rates (`verify_render_num_bands_check` above covers 16 kHz only).
    #[test]
    fn verify_render_num_bands_check_all_rates() {
        for rate in [16_000, 32_000, 48_000] {
            let mut processor = BlockProcessor::new(EchoCanceller3Config::default(), rate, 1, 1);
            let block = Block::new(wrong_num_bands_for_rate(rate), 1);
            assert!(
                panics(|| processor.buffer_render(&block)),
                "Sample rate: {rate}"
            );
        }
    }

    // Upstream's `BlockProcessorDeathTest.VerifyCaptureNumBandsCheck`, over all
    // three rates and without a preceding render call.
    #[test]
    fn verify_capture_num_bands_check_all_rates() {
        for rate in [16_000, 32_000, 48_000] {
            let mut processor = BlockProcessor::new(EchoCanceller3Config::default(), rate, 1, 1);
            let mut block = Block::new(wrong_num_bands_for_rate(rate), 1);
            assert!(
                panics(|| processor.process_capture(false, false, None, &mut block)),
                "Sample rate: {rate}"
            );
        }
    }

    // Verifies the check for correct sample rate.
    #[test]
    #[ignore = "Disabled in the reference implementation"]
    #[should_panic]
    fn wrong_sample_rate() {
        let _ = BlockProcessor::new(EchoCanceller3Config::default(), 8001, 1, 1);
    }

    fn fill_sample_vector(call_counter: i32, delay: i32, samples: &mut [f32]) {
        for (i, sample) in samples.iter_mut().enumerate() {
            *sample = (call_counter - delay) as f32 * 10000.0 + i as f32;
        }
    }

    /// Mirrors gtest's `EXPECT_FLOAT_EQ`: equal to within 4 ULPs.
    fn assert_float_eq(expected: f32, actual: f32) {
        fn biased(x: f32) -> u32 {
            let bits = x.to_bits();
            if bits & 0x8000_0000 != 0 {
                (!bits).wrapping_add(1)
            } else {
                bits | 0x8000_0000
            }
        }
        let ulps = biased(expected).abs_diff(biased(actual));
        assert!(
            !expected.is_nan() && !actual.is_nan() && ulps <= 4,
            "expected {expected}, got {actual}"
        );
    }

    // Verifies that external delay estimator delays are applied correctly when a
    // call begins with a sequence of capture blocks.
    //
    // Upstream injects a mock `EchoRemover` and compares, inside its
    // `ProcessCapture`, block 0 of the render buffer it is handed against the
    // capture block. Without mocks, this reads the same render buffer from the
    // processor after the call and compares it against a copy of the capture
    // block taken before the (real) echo remover modifies it.
    #[test]
    fn external_delay_applied_correctly_with_initial_capture_calls() {
        const NUM_RENDER_CHANNELS: usize = 1;
        const NUM_CAPTURE_CHANNELS: usize = 1;
        const SAMPLE_RATE_HZ: i32 = 16_000;

        let mut config = EchoCanceller3Config::default();
        config.delay.use_external_delay_estimator = true;

        let mut block_processor = BlockProcessor::new(
            config,
            SAMPLE_RATE_HZ,
            NUM_RENDER_CHANNELS,
            NUM_CAPTURE_CHANNELS,
        );
        assert!(block_processor.delay_controller.is_none());

        let mut render_block = Block::new(num_bands_for_rate(SAMPLE_RATE_HZ), NUM_RENDER_CHANNELS);
        let mut capture_block =
            Block::new(num_bands_for_rate(SAMPLE_RATE_HZ), NUM_CAPTURE_CHANNELS);

        // Process...
        // - 10 capture calls, where no render data is available,
        // - 10 render calls, populating the buffer,
        // - 2 capture calls, verifying that the delay was applied correctly.
        const DELAY_IN_BLOCKS: i32 = 5;
        const DELAY_IN_MS: i32 = 20;
        block_processor.set_audio_buffer_delay(DELAY_IN_MS);

        let mut capture_call_counter = 0;
        let mut render_call_counter = 0;
        for _ in 0..10 {
            capture_call_counter += 1;
            fill_sample_vector(
                capture_call_counter,
                DELAY_IN_BLOCKS,
                capture_block.view_mut(0, 0),
            );
            block_processor.process_capture(false, false, None, &mut capture_block);
        }
        for _ in 0..10 {
            render_call_counter += 1;
            fill_sample_vector(render_call_counter, 0, render_block.view_mut(0, 0));
            block_processor.buffer_render(&render_block);
        }

        for _ in 0..2 {
            capture_call_counter += 1;
            fill_sample_vector(
                capture_call_counter,
                DELAY_IN_BLOCKS,
                capture_block.view_mut(0, 0),
            );
            let capture_in = *capture_block.view(0, 0);
            block_processor.process_capture(false, false, None, &mut capture_block);

            let render_buffer = block_processor.render_buffer.render_buffer();
            let render_view = render_buffer.block(0).view(0, 0);
            for i in 0..BLOCK_SIZE {
                assert_float_eq(render_view[i], capture_in[i]);
            }
        }
    }
}
