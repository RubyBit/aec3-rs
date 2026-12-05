use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use crate::audio_processing::audio_buffer::AudioBuffer;
use crate::audio_processing::channel_buffer::ChannelBuffer;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AudioFormat {
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub frames_per_channel: u16,
}

impl AudioFormat {
    pub const fn new(sample_rate_hz: u32, channels: u16, frames_per_channel: u16) -> Self {
        Self {
            sample_rate_hz,
            channels,
            frames_per_channel,
        }
    }

    pub const fn ten_ms(sample_rate_hz: u32, channels: u16) -> Self {
        Self {
            sample_rate_hz,
            channels,
            frames_per_channel: (sample_rate_hz / 100) as u16,
        }
    }

    pub fn sample_count(self) -> usize {
        self.frames_per_channel as usize * self.channels as usize
    }

    pub fn schema_key(self) -> String {
        format!(
            "audio:{}:{}:{}",
            self.sample_rate_hz, self.channels, self.frames_per_channel
        )
    }
}

type PoolMap = HashMap<AudioFormat, Vec<Vec<f32>>>;

thread_local! {
    static AUDIO_POOL: RefCell<PoolMap> = RefCell::new(HashMap::new());
}

fn take_buffer(format: AudioFormat) -> Vec<f32> {
    AUDIO_POOL.with(|pool| {
        let mut pool = pool.borrow_mut();
        pool.entry(format)
            .or_default()
            .pop()
            .unwrap_or_else(|| vec![0.0; format.sample_count()])
    })
}

fn recycle_buffer(format: AudioFormat, mut data: Vec<f32>) {
    data.clear();
    data.resize(format.sample_count(), 0.0);
    AUDIO_POOL.with(|pool| {
        pool.borrow_mut().entry(format).or_default().push(data);
    });
}

#[derive(Debug)]
struct PooledBuffer {
    format: AudioFormat,
    data: Vec<f32>,
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        recycle_buffer(self.format, std::mem::take(&mut self.data));
    }
}

#[derive(Debug, Clone)]
pub struct AudioBufferLease {
    format: AudioFormat,
    inner: Arc<PooledBuffer>,
}

impl AudioBufferLease {
    pub fn silence(format: AudioFormat) -> Self {
        let mut data = take_buffer(format);
        data.fill(0.0);
        Self {
            format,
            inner: Arc::new(PooledBuffer { format, data }),
        }
    }

    pub fn from_interleaved(format: AudioFormat, interleaved: &[f32]) -> Self {
        let mut lease = Self::silence(format);
        lease.make_mut().copy_from_slice(interleaved);
        lease
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.inner.data
    }

    pub fn make_mut(&mut self) -> &mut [f32] {
        if Arc::get_mut(&mut self.inner).is_none() {
            let mut data = take_buffer(self.format);
            data.copy_from_slice(&self.inner.data);
            self.inner = Arc::new(PooledBuffer {
                format: self.format,
                data,
            });
        }

        Arc::get_mut(&mut self.inner)
            .expect("buffer must be unique after copy-on-write")
            .data
            .as_mut_slice()
    }

    pub fn format(&self) -> AudioFormat {
        self.format
    }
}

#[derive(Debug, Clone)]
pub struct AudioChunk {
    pub format: AudioFormat,
    pub data: AudioBufferLease,
}

impl AudioChunk {
    pub fn silence(format: AudioFormat) -> Self {
        Self {
            format,
            data: AudioBufferLease::silence(format),
        }
    }

    pub fn from_interleaved(format: AudioFormat, interleaved: &[f32]) -> Self {
        Self {
            format,
            data: AudioBufferLease::from_interleaved(format, interleaved),
        }
    }

    pub fn samples(&self) -> &[f32] {
        self.data.as_slice()
    }

    pub fn samples_mut(&mut self) -> &mut [f32] {
        self.data.make_mut()
    }
}

/// Format of [`SplitAudio`]: 10 ms of audio at a processing rate of 16, 32 or
/// 48 kHz, split into 1, 2 or 3 bands of 160 samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SplitFormat {
    pub sample_rate_hz: u32,
    pub channels: u16,
}

impl SplitFormat {
    /// Samples per band in every [`SplitFormat`].
    pub const FRAMES_PER_BAND: usize = 160;

    pub const fn new(sample_rate_hz: u32, channels: u16) -> Self {
        Self {
            sample_rate_hz,
            channels,
        }
    }

    /// The processing format for a capture stream, optionally paired with a
    /// render stream: the lower of the two rates rounded up to 16, 32 or
    /// 48 kHz (44.1 kHz on either side processes at 48 kHz), with the capture
    /// channel count. This is the format the reference's `AudioProcessing`
    /// splits capture audio into.
    pub fn for_streams(capture: AudioFormat, render: Option<AudioFormat>) -> Self {
        Self::new(
            super::util::internal_sample_rate(capture, render) as u32,
            capture.channels,
        )
    }

    pub const fn num_bands(self) -> usize {
        self.sample_rate_hz as usize / 16_000
    }

    pub const fn frames_per_channel(self) -> usize {
        self.sample_rate_hz as usize / 100
    }

    pub fn schema_key(self) -> String {
        format!("split:{}:{}", self.sample_rate_hz, self.channels)
    }
}

/// One 10 ms frame split into frequency bands, as the band-domain nodes
/// (AEC3 capture, noise suppression) exchange it.
///
/// Produced by [`crate::nodes::split`] and turned back into an [`AudioChunk`]
/// by [`crate::nodes::merge`], so a chain of band-domain nodes splits and
/// merges each frame once. Besides the bands it keeps the full-band signal the
/// bands were split from, which AEC3 inspects before processing; nodes change
/// only the bands.
///
/// At 16 kHz there is a single band and it is the full-band signal.
#[derive(Debug, Clone)]
pub struct SplitAudio {
    format: SplitFormat,
    full_band: ChannelBuffer<f32>,
    bands: Option<ChannelBuffer<f32>>,
}

impl SplitAudio {
    pub fn silence(format: SplitFormat) -> Self {
        let frames = format.frames_per_channel();
        let channels = usize::from(format.channels);
        let num_bands = format.num_bands();
        Self {
            format,
            full_band: ChannelBuffer::new(frames, channels, 1),
            bands: (num_bands > 1).then(|| ChannelBuffer::new(frames, channels, num_bands)),
        }
    }

    pub fn format(&self) -> SplitFormat {
        self.format
    }

    pub fn num_bands(&self) -> usize {
        self.format.num_bands()
    }

    /// The full-band signal of `channel` the bands were split from.
    pub fn channel(&self, channel: usize) -> &[f32] {
        self.full_band.channel(channel)
    }

    pub fn band(&self, channel: usize, band: usize) -> &[f32] {
        match &self.bands {
            Some(bands) => bands.band(channel, band),
            None => self.full_band.band(channel, band),
        }
    }

    pub fn band_mut(&mut self, channel: usize, band: usize) -> &mut [f32] {
        match &mut self.bands {
            Some(bands) => bands.band_mut(channel, band),
            None => self.full_band.band_mut(channel, band),
        }
    }

    /// Copies the full band and the bands into `buffer`, which must be a
    /// buffer at this frame's rate and channel count.
    pub(crate) fn load_into(&self, buffer: &mut AudioBuffer) {
        self.check_buffer(buffer);
        for channel in 0..usize::from(self.format.channels) {
            buffer
                .channel_mut(channel)
                .copy_from_slice(self.full_band.channel(channel));
        }
        self.load_bands_into(buffer);
    }

    /// Copies only the bands into `buffer`.
    pub(crate) fn load_bands_into(&self, buffer: &mut AudioBuffer) {
        self.check_buffer(buffer);
        if self.bands.is_none() {
            // One band: the band is the full band, held in `buffer`'s channels.
            for channel in 0..usize::from(self.format.channels) {
                buffer
                    .channel_mut(channel)
                    .copy_from_slice(self.full_band.channel(channel));
            }
            return;
        }
        for channel in 0..usize::from(self.format.channels) {
            for band in 0..self.num_bands() {
                buffer
                    .split_band_mut(channel, band)
                    .copy_from_slice(self.band(channel, band));
            }
        }
    }

    /// Copies the full band and the bands out of `buffer`.
    pub(crate) fn store_from(&mut self, buffer: &AudioBuffer) {
        self.check_buffer(buffer);
        for channel in 0..usize::from(self.format.channels) {
            self.full_band
                .channel_mut(channel)
                .copy_from_slice(buffer.channel(channel));
        }
        if self.bands.is_some() {
            self.store_bands_from(buffer);
        }
    }

    /// Copies only the bands out of `buffer`.
    pub(crate) fn store_bands_from(&mut self, buffer: &AudioBuffer) {
        self.check_buffer(buffer);
        for channel in 0..usize::from(self.format.channels) {
            for band in 0..self.num_bands() {
                self.band_mut(channel, band)
                    .copy_from_slice(buffer.split_band(channel, band));
            }
        }
    }

    fn check_buffer(&self, buffer: &AudioBuffer) {
        assert_eq!(buffer.num_channels(), usize::from(self.format.channels));
        assert_eq!(buffer.num_frames(), self.format.frames_per_channel());
        assert_eq!(buffer.num_bands(), self.format.num_bands());
    }
}
