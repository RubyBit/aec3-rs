//! Echo control API definitions ported from `api/echo_control.h`.

/// Metrics exposed by an echo controller.
///
/// More fields may be added later. To build one outside this crate, start from
/// `Metrics::default()` and set the fields you need.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Metrics {
    pub echo_return_loss: f64,
    pub echo_return_loss_enhancement: f64,
    pub delay_ms: i32,
    /// True while the internal delay estimator has a current echo path delay
    /// estimate. While false, `delay_ms` may be the render buffer's default
    /// position, come from the caller's delay hint, or be left over from an
    /// earlier estimate.
    ///
    /// Can return to false after a render buffer reset or underrun. Always
    /// false when `delay.use_external_delay_estimator` is set.
    pub delay_estimated: bool,
    /// Minimum number of consecutive render calls between capture calls.
    pub render_jitter_min: i32,
    /// Maximum number of consecutive render calls between capture calls.
    pub render_jitter_max: i32,
    /// Minimum number of consecutive capture calls between render calls.
    pub capture_jitter_min: i32,
    /// Maximum number of consecutive capture calls between render calls.
    pub capture_jitter_max: i32,
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            echo_return_loss: 0.0,
            echo_return_loss_enhancement: 0.0,
            delay_ms: 0,
            delay_estimated: false,
            render_jitter_min: 0,
            render_jitter_max: 0,
            capture_jitter_min: 0,
            capture_jitter_max: 0,
        }
    }
}

/// Trait representing an acoustic echo cancellation submodule.
pub trait EchoControl {
    /// Buffer type used for render/capture processing.
    type Buffer;

    /// Analysis (without modification) of the render signal.
    fn analyze_render(&mut self, render: &mut Self::Buffer);

    /// Analysis (without modification) of the capture signal.
    fn analyze_capture(&mut self, capture: &mut Self::Buffer);

    /// Processes the capture signal in order to remove the echo.
    fn process_capture(&mut self, capture: &mut Self::Buffer, level_change: bool);

    /// Processes the capture signal and provides the linear filter output.
    fn process_capture_with_linear_output(
        &mut self,
        capture: &mut Self::Buffer,
        linear_output: &mut Self::Buffer,
        level_change: bool,
    );

    /// Collects current performance metrics.
    fn metrics(&self) -> Metrics;

    /// Provides an optional external estimate of the audio buffer delay.
    fn set_audio_buffer_delay(&mut self, delay_ms: i32);

    /// Specifies whether the capture output will be used, allowing the echo
    /// controller to skip processing whose result would be discarded, for
    /// instance when the endpoint is muted.
    fn set_capture_output_usage(&mut self, _capture_output_used: bool) {}

    /// Whether the signal is altered.
    fn active_processing(&self) -> bool;
}

/// Trait for factories that create echo controllers.
pub trait EchoControlFactory {
    type Controller: EchoControl;

    fn create(
        &self,
        sample_rate_hz: i32,
        num_render_channels: usize,
        num_capture_channels: usize,
    ) -> Self::Controller;
}

#[cfg(test)]
mod tests {
    use super::Metrics;

    #[test]
    fn default_metrics_have_no_delay_estimate() {
        assert!(!Metrics::default().delay_estimated);
    }
}
