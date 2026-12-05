#[cfg(target_arch = "aarch64")]
use crate::audio_processing::aec3::aec3_common::detect_neon;
use crate::audio_processing::aec3::aec3_common::{
    Aec3Optimization, FFT_LENGTH, FFT_LENGTH_BY_2, FFT_LENGTH_BY_2_PLUS_1, get_time_domain_length,
};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::audio_processing::aec3::aec3_common::{detect_avx2, detect_sse2};
use crate::audio_processing::aec3::aec3_fft::Aec3Fft;
use crate::audio_processing::aec3::fft_data::FftData;
use crate::audio_processing::aec3::render_buffer::RenderBuffer;
use crate::audio_processing::logging::apm_data_dumper::ApmDataDumper;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{
    vaddq_f32, vld1q_f32, vmaxq_f32, vmlaq_f32, vmlsq_f32, vmulq_f32, vst1q_f32,
};
#[cfg(target_arch = "x86")]
use std::arch::x86::{
    _mm_add_ps, _mm_loadu_ps, _mm_max_ps, _mm_mul_ps, _mm_storeu_ps, _mm_sub_ps, _mm256_add_ps,
    _mm256_loadu_ps, _mm256_max_ps, _mm256_mul_ps, _mm256_storeu_ps, _mm256_sub_ps,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _mm_add_ps, _mm_loadu_ps, _mm_max_ps, _mm_mul_ps, _mm_storeu_ps, _mm_sub_ps, _mm256_add_ps,
    _mm256_loadu_ps, _mm256_max_ps, _mm256_mul_ps, _mm256_storeu_ps, _mm256_sub_ps,
};

/// Computes and stores the frequency response of the filter.
pub fn compute_frequency_response(
    num_partitions: usize,
    h: &[Vec<FftData>],
    h2: &mut Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>,
) {
    assert!(num_partitions <= h.len());
    if h2.len() < num_partitions {
        h2.resize(num_partitions, [0.0; FFT_LENGTH_BY_2_PLUS_1]);
    }
    for response in h2.iter_mut().take(num_partitions) {
        response.fill(0.0);
    }

    if num_partitions == 0 {
        return;
    }

    let num_render_channels = h[0].len();
    for p in 0..num_partitions {
        for ch in 0..num_render_channels {
            for k in 0..FFT_LENGTH_BY_2_PLUS_1 {
                let re = h[p][ch].re[k];
                let im = h[p][ch].im[k];
                let magnitude = re * re + im * im;
                h2[p][k] = h2[p][k].max(magnitude);
            }
        }
    }
}

fn compute_frequency_response_avx2(
    num_partitions: usize,
    h: &[Vec<FftData>],
    h2: &mut Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if detect_avx2() {
        unsafe {
            compute_frequency_response_avx2_impl(num_partitions, h, h2);
        }
        return;
    }
    compute_frequency_response(num_partitions, h, h2);
}

fn compute_frequency_response_sse2(
    num_partitions: usize,
    h: &[Vec<FftData>],
    h2: &mut Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if detect_sse2() {
        unsafe {
            compute_frequency_response_sse2_impl(num_partitions, h, h2);
        }
        return;
    }
    compute_frequency_response(num_partitions, h, h2);
}

fn compute_frequency_response_neon(
    num_partitions: usize,
    h: &[Vec<FftData>],
    h2: &mut Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>,
) {
    #[cfg(target_arch = "aarch64")]
    if detect_neon() {
        unsafe {
            compute_frequency_response_neon_impl(num_partitions, h, h2);
        }
        return;
    }
    compute_frequency_response(num_partitions, h, h2);
}

/// Adapts the filter partitions as H(t+1)=H(t)+G(t)*conj(X(t)).
pub fn adapt_partitions(
    render_buffer: &RenderBuffer,
    g: &FftData,
    num_partitions: usize,
    h: &mut [Vec<FftData>],
) {
    assert!(num_partitions <= h.len());
    if num_partitions == 0 {
        return;
    }

    let render_fft = render_buffer.fft_buffer();
    let mut index = render_buffer.position();
    let len = render_fft.len();
    let num_render_channels = render_fft[index].len();

    for p in 0..num_partitions {
        for ch in 0..num_render_channels {
            let x = &render_fft[index][ch];
            let h_entry = &mut h[p][ch];
            for k in 0..FFT_LENGTH_BY_2_PLUS_1 {
                h_entry.re[k] += x.re[k] * g.re[k] + x.im[k] * g.im[k];
                h_entry.im[k] += x.re[k] * g.im[k] - x.im[k] * g.re[k];
            }
        }
        index = if index + 1 < len { index + 1 } else { 0 };
    }
}

fn adapt_partitions_avx2(
    render_buffer: &RenderBuffer,
    g: &FftData,
    num_partitions: usize,
    h: &mut [Vec<FftData>],
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if detect_avx2() {
        unsafe {
            adapt_partitions_avx2_impl(render_buffer, g, num_partitions, h);
        }
        return;
    }
    adapt_partitions(render_buffer, g, num_partitions, h);
}

fn adapt_partitions_sse2(
    render_buffer: &RenderBuffer,
    g: &FftData,
    num_partitions: usize,
    h: &mut [Vec<FftData>],
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if detect_sse2() {
        unsafe {
            adapt_partitions_sse2_impl(render_buffer, g, num_partitions, h);
        }
        return;
    }
    adapt_partitions(render_buffer, g, num_partitions, h);
}

fn adapt_partitions_neon(
    render_buffer: &RenderBuffer,
    g: &FftData,
    num_partitions: usize,
    h: &mut [Vec<FftData>],
) {
    #[cfg(target_arch = "aarch64")]
    if detect_neon() {
        unsafe {
            adapt_partitions_neon_impl(render_buffer, g, num_partitions, h);
        }
        return;
    }
    adapt_partitions(render_buffer, g, num_partitions, h);
}

/// Produces the filter output from the current partitions.
pub fn apply_filter(
    render_buffer: &RenderBuffer,
    num_partitions: usize,
    h: &[Vec<FftData>],
    s: &mut FftData,
) {
    assert!(num_partitions <= h.len());
    s.re.fill(0.0);
    s.im.fill(0.0);

    if num_partitions == 0 {
        return;
    }

    let render_fft = render_buffer.fft_buffer();
    let mut index = render_buffer.position();
    let len = render_fft.len();
    let num_render_channels = render_fft[index].len();

    for p in 0..num_partitions {
        for ch in 0..num_render_channels {
            let x = &render_fft[index][ch];
            let h_entry = &h[p][ch];
            for k in 0..FFT_LENGTH_BY_2_PLUS_1 {
                s.re[k] += x.re[k] * h_entry.re[k] - x.im[k] * h_entry.im[k];
                s.im[k] += x.re[k] * h_entry.im[k] + x.im[k] * h_entry.re[k];
            }
        }
        index = if index + 1 < len { index + 1 } else { 0 };
    }
}

fn apply_filter_avx2(
    render_buffer: &RenderBuffer,
    num_partitions: usize,
    h: &[Vec<FftData>],
    s: &mut FftData,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if detect_avx2() {
        unsafe {
            apply_filter_avx2_impl(render_buffer, num_partitions, h, s);
        }
        return;
    }
    apply_filter(render_buffer, num_partitions, h, s);
}

fn apply_filter_sse2(
    render_buffer: &RenderBuffer,
    num_partitions: usize,
    h: &[Vec<FftData>],
    s: &mut FftData,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if detect_sse2() {
        unsafe {
            apply_filter_sse2_impl(render_buffer, num_partitions, h, s);
        }
        return;
    }
    apply_filter(render_buffer, num_partitions, h, s);
}

fn apply_filter_neon(
    render_buffer: &RenderBuffer,
    num_partitions: usize,
    h: &[Vec<FftData>],
    s: &mut FftData,
) {
    #[cfg(target_arch = "aarch64")]
    if detect_neon() {
        unsafe {
            apply_filter_neon_impl(render_buffer, num_partitions, h, s);
        }
        return;
    }
    apply_filter(render_buffer, num_partitions, h, s);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
unsafe fn compute_frequency_response_avx2_impl(
    num_partitions: usize,
    h: &[Vec<FftData>],
    h2: &mut Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>,
) {
    assert!(num_partitions <= h.len());
    if h2.len() < num_partitions {
        h2.resize(num_partitions, [0.0; FFT_LENGTH_BY_2_PLUS_1]);
    }
    for response in h2.iter_mut().take(num_partitions) {
        response.fill(0.0);
    }
    if num_partitions == 0 {
        return;
    }
    let num_render_channels = h[0].len();
    for p in 0..num_partitions {
        for ch in 0..num_render_channels {
            let h_p_ch = &h[p][ch];
            let h2_p = &mut h2[p];
            let mut j = 0usize;
            while j < FFT_LENGTH_BY_2 {
                let re = _mm256_loadu_ps(h_p_ch.re.as_ptr().add(j));
                let im = _mm256_loadu_ps(h_p_ch.im.as_ptr().add(j));
                let magnitude = _mm256_add_ps(_mm256_mul_ps(re, re), _mm256_mul_ps(im, im));
                let current = _mm256_loadu_ps(h2_p.as_ptr().add(j));
                _mm256_storeu_ps(h2_p.as_mut_ptr().add(j), _mm256_max_ps(current, magnitude));
                j += 8;
            }
            let nyquist = h_p_ch.re[FFT_LENGTH_BY_2] * h_p_ch.re[FFT_LENGTH_BY_2]
                + h_p_ch.im[FFT_LENGTH_BY_2] * h_p_ch.im[FFT_LENGTH_BY_2];
            h2_p[FFT_LENGTH_BY_2] = h2_p[FFT_LENGTH_BY_2].max(nyquist);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "sse2")]
unsafe fn compute_frequency_response_sse2_impl(
    num_partitions: usize,
    h: &[Vec<FftData>],
    h2: &mut Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>,
) {
    assert!(num_partitions <= h.len());
    if h2.len() < num_partitions {
        h2.resize(num_partitions, [0.0; FFT_LENGTH_BY_2_PLUS_1]);
    }
    for response in h2.iter_mut().take(num_partitions) {
        response.fill(0.0);
    }
    if num_partitions == 0 {
        return;
    }
    let num_render_channels = h[0].len();
    for p in 0..num_partitions {
        for ch in 0..num_render_channels {
            let h_p_ch = &h[p][ch];
            let h2_p = &mut h2[p];
            let mut j = 0usize;
            while j < FFT_LENGTH_BY_2 {
                let re = _mm_loadu_ps(h_p_ch.re.as_ptr().add(j));
                let im = _mm_loadu_ps(h_p_ch.im.as_ptr().add(j));
                let magnitude = _mm_add_ps(_mm_mul_ps(re, re), _mm_mul_ps(im, im));
                let current = _mm_loadu_ps(h2_p.as_ptr().add(j));
                _mm_storeu_ps(h2_p.as_mut_ptr().add(j), _mm_max_ps(current, magnitude));
                j += 4;
            }
            let nyquist = h_p_ch.re[FFT_LENGTH_BY_2] * h_p_ch.re[FFT_LENGTH_BY_2]
                + h_p_ch.im[FFT_LENGTH_BY_2] * h_p_ch.im[FFT_LENGTH_BY_2];
            h2_p[FFT_LENGTH_BY_2] = h2_p[FFT_LENGTH_BY_2].max(nyquist);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "neon")]
unsafe fn compute_frequency_response_neon_impl(
    num_partitions: usize,
    h: &[Vec<FftData>],
    h2: &mut Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>,
) {
    assert!(num_partitions <= h.len());
    if h2.len() < num_partitions {
        h2.resize(num_partitions, [0.0; FFT_LENGTH_BY_2_PLUS_1]);
    }
    for response in h2.iter_mut().take(num_partitions) {
        response.fill(0.0);
    }
    if num_partitions == 0 {
        return;
    }
    let num_render_channels = h[0].len();
    for p in 0..num_partitions {
        for ch in 0..num_render_channels {
            let h_p_ch = &h[p][ch];
            let h2_p = &mut h2[p];
            let mut j = 0usize;
            while j < FFT_LENGTH_BY_2 {
                let re = vld1q_f32(h_p_ch.re.as_ptr().add(j));
                let im = vld1q_f32(h_p_ch.im.as_ptr().add(j));
                let magnitude = vmlaq_f32(vmulq_f32(re, re), im, im);
                let current = vld1q_f32(h2_p.as_ptr().add(j));
                vst1q_f32(h2_p.as_mut_ptr().add(j), vmaxq_f32(current, magnitude));
                j += 4;
            }
            let nyquist = h_p_ch.re[FFT_LENGTH_BY_2] * h_p_ch.re[FFT_LENGTH_BY_2]
                + h_p_ch.im[FFT_LENGTH_BY_2] * h_p_ch.im[FFT_LENGTH_BY_2];
            h2_p[FFT_LENGTH_BY_2] = h2_p[FFT_LENGTH_BY_2].max(nyquist);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
unsafe fn adapt_partitions_avx2_impl(
    render_buffer: &RenderBuffer,
    g: &FftData,
    num_partitions: usize,
    h: &mut [Vec<FftData>],
) {
    let render_fft = render_buffer.fft_buffer();
    let num_render_channels = render_fft[0].len();
    let limit_1 = (render_fft.len() - render_buffer.position()).min(num_partitions);
    let limit_2 = num_partitions;
    let mut x_partition = render_buffer.position();
    let mut limit = limit_1;
    let mut p = 0usize;
    loop {
        while p < limit {
            for ch in 0..num_render_channels {
                let x = &render_fft[x_partition][ch];
                let h_entry = &mut h[p][ch];
                let mut k = 0usize;
                while k < FFT_LENGTH_BY_2 {
                    let g_re = _mm256_loadu_ps(g.re.as_ptr().add(k));
                    let g_im = _mm256_loadu_ps(g.im.as_ptr().add(k));
                    let x_re = _mm256_loadu_ps(x.re.as_ptr().add(k));
                    let x_im = _mm256_loadu_ps(x.im.as_ptr().add(k));
                    let h_re = _mm256_loadu_ps(h_entry.re.as_ptr().add(k));
                    let h_im = _mm256_loadu_ps(h_entry.im.as_ptr().add(k));
                    let new_re = _mm256_add_ps(
                        h_re,
                        _mm256_add_ps(_mm256_mul_ps(x_re, g_re), _mm256_mul_ps(x_im, g_im)),
                    );
                    let new_im = _mm256_add_ps(
                        h_im,
                        _mm256_sub_ps(_mm256_mul_ps(x_re, g_im), _mm256_mul_ps(x_im, g_re)),
                    );
                    _mm256_storeu_ps(h_entry.re.as_mut_ptr().add(k), new_re);
                    _mm256_storeu_ps(h_entry.im.as_mut_ptr().add(k), new_im);
                    k += 8;
                }
                h_entry.re[FFT_LENGTH_BY_2] += x.re[FFT_LENGTH_BY_2] * g.re[FFT_LENGTH_BY_2]
                    + x.im[FFT_LENGTH_BY_2] * g.im[FFT_LENGTH_BY_2];
                h_entry.im[FFT_LENGTH_BY_2] += x.re[FFT_LENGTH_BY_2] * g.im[FFT_LENGTH_BY_2]
                    - x.im[FFT_LENGTH_BY_2] * g.re[FFT_LENGTH_BY_2];
            }
            p += 1;
            x_partition += 1;
        }
        if p >= limit_2 {
            break;
        }
        x_partition = 0;
        limit = limit_2;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "sse2")]
unsafe fn adapt_partitions_sse2_impl(
    render_buffer: &RenderBuffer,
    g: &FftData,
    num_partitions: usize,
    h: &mut [Vec<FftData>],
) {
    let render_fft = render_buffer.fft_buffer();
    let num_render_channels = render_fft[0].len();
    let limit_1 = (render_fft.len() - render_buffer.position()).min(num_partitions);
    let limit_2 = num_partitions;
    let mut x_partition = render_buffer.position();
    let mut limit = limit_1;
    let mut p = 0usize;
    loop {
        while p < limit {
            for ch in 0..num_render_channels {
                let x = &render_fft[x_partition][ch];
                let h_entry = &mut h[p][ch];
                let mut k = 0usize;
                while k < FFT_LENGTH_BY_2 {
                    let g_re = _mm_loadu_ps(g.re.as_ptr().add(k));
                    let g_im = _mm_loadu_ps(g.im.as_ptr().add(k));
                    let x_re = _mm_loadu_ps(x.re.as_ptr().add(k));
                    let x_im = _mm_loadu_ps(x.im.as_ptr().add(k));
                    let h_re = _mm_loadu_ps(h_entry.re.as_ptr().add(k));
                    let h_im = _mm_loadu_ps(h_entry.im.as_ptr().add(k));
                    let new_re = _mm_add_ps(
                        h_re,
                        _mm_add_ps(_mm_mul_ps(x_re, g_re), _mm_mul_ps(x_im, g_im)),
                    );
                    let new_im = _mm_add_ps(
                        h_im,
                        _mm_sub_ps(_mm_mul_ps(x_re, g_im), _mm_mul_ps(x_im, g_re)),
                    );
                    _mm_storeu_ps(h_entry.re.as_mut_ptr().add(k), new_re);
                    _mm_storeu_ps(h_entry.im.as_mut_ptr().add(k), new_im);
                    k += 4;
                }
                h_entry.re[FFT_LENGTH_BY_2] += x.re[FFT_LENGTH_BY_2] * g.re[FFT_LENGTH_BY_2]
                    + x.im[FFT_LENGTH_BY_2] * g.im[FFT_LENGTH_BY_2];
                h_entry.im[FFT_LENGTH_BY_2] += x.re[FFT_LENGTH_BY_2] * g.im[FFT_LENGTH_BY_2]
                    - x.im[FFT_LENGTH_BY_2] * g.re[FFT_LENGTH_BY_2];
            }
            p += 1;
            x_partition += 1;
        }
        if p >= limit_2 {
            break;
        }
        x_partition = 0;
        limit = limit_2;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "neon")]
unsafe fn adapt_partitions_neon_impl(
    render_buffer: &RenderBuffer,
    g: &FftData,
    num_partitions: usize,
    h: &mut [Vec<FftData>],
) {
    let render_fft = render_buffer.fft_buffer();
    let num_render_channels = render_fft[0].len();
    let limit_1 = (render_fft.len() - render_buffer.position()).min(num_partitions);
    let limit_2 = num_partitions;
    let mut x_partition = render_buffer.position();
    let mut limit = limit_1;
    let mut p = 0usize;
    loop {
        while p < limit {
            for ch in 0..num_render_channels {
                let x = &render_fft[x_partition][ch];
                let h_entry = &mut h[p][ch];
                let mut k = 0usize;
                while k < FFT_LENGTH_BY_2 {
                    let g_re = vld1q_f32(g.re.as_ptr().add(k));
                    let g_im = vld1q_f32(g.im.as_ptr().add(k));
                    let x_re = vld1q_f32(x.re.as_ptr().add(k));
                    let x_im = vld1q_f32(x.im.as_ptr().add(k));
                    let h_re = vld1q_f32(h_entry.re.as_ptr().add(k));
                    let h_im = vld1q_f32(h_entry.im.as_ptr().add(k));
                    let new_re = vaddq_f32(h_re, vmlaq_f32(vmulq_f32(x_re, g_re), x_im, g_im));
                    let new_im = vaddq_f32(h_im, vmlsq_f32(vmulq_f32(x_re, g_im), x_im, g_re));
                    vst1q_f32(h_entry.re.as_mut_ptr().add(k), new_re);
                    vst1q_f32(h_entry.im.as_mut_ptr().add(k), new_im);
                    k += 4;
                }
                h_entry.re[FFT_LENGTH_BY_2] += x.re[FFT_LENGTH_BY_2] * g.re[FFT_LENGTH_BY_2]
                    + x.im[FFT_LENGTH_BY_2] * g.im[FFT_LENGTH_BY_2];
                h_entry.im[FFT_LENGTH_BY_2] += x.re[FFT_LENGTH_BY_2] * g.im[FFT_LENGTH_BY_2]
                    - x.im[FFT_LENGTH_BY_2] * g.re[FFT_LENGTH_BY_2];
            }
            p += 1;
            x_partition += 1;
        }
        if p >= limit_2 {
            break;
        }
        x_partition = 0;
        limit = limit_2;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
unsafe fn apply_filter_avx2_impl(
    render_buffer: &RenderBuffer,
    num_partitions: usize,
    h: &[Vec<FftData>],
    s: &mut FftData,
) {
    s.re.fill(0.0);
    s.im.fill(0.0);
    if num_partitions == 0 {
        return;
    }
    let render_fft = render_buffer.fft_buffer();
    let num_render_channels = render_fft[0].len();
    let limit_1 = (render_fft.len() - render_buffer.position()).min(num_partitions);
    let limit_2 = num_partitions;
    let mut x_partition = render_buffer.position();
    let mut limit = limit_1;
    let mut p = 0usize;
    loop {
        while p < limit {
            for ch in 0..num_render_channels {
                let x = &render_fft[x_partition][ch];
                let h_entry = &h[p][ch];
                let mut k = 0usize;
                while k < FFT_LENGTH_BY_2 {
                    let x_re = _mm256_loadu_ps(x.re.as_ptr().add(k));
                    let x_im = _mm256_loadu_ps(x.im.as_ptr().add(k));
                    let h_re = _mm256_loadu_ps(h_entry.re.as_ptr().add(k));
                    let h_im = _mm256_loadu_ps(h_entry.im.as_ptr().add(k));
                    let s_re = _mm256_loadu_ps(s.re.as_ptr().add(k));
                    let s_im = _mm256_loadu_ps(s.im.as_ptr().add(k));
                    let new_re = _mm256_add_ps(
                        s_re,
                        _mm256_sub_ps(_mm256_mul_ps(x_re, h_re), _mm256_mul_ps(x_im, h_im)),
                    );
                    let new_im = _mm256_add_ps(
                        s_im,
                        _mm256_add_ps(_mm256_mul_ps(x_re, h_im), _mm256_mul_ps(x_im, h_re)),
                    );
                    _mm256_storeu_ps(s.re.as_mut_ptr().add(k), new_re);
                    _mm256_storeu_ps(s.im.as_mut_ptr().add(k), new_im);
                    k += 8;
                }
                s.re[FFT_LENGTH_BY_2] += x.re[FFT_LENGTH_BY_2] * h_entry.re[FFT_LENGTH_BY_2]
                    - x.im[FFT_LENGTH_BY_2] * h_entry.im[FFT_LENGTH_BY_2];
                s.im[FFT_LENGTH_BY_2] += x.re[FFT_LENGTH_BY_2] * h_entry.im[FFT_LENGTH_BY_2]
                    + x.im[FFT_LENGTH_BY_2] * h_entry.re[FFT_LENGTH_BY_2];
            }
            p += 1;
            x_partition += 1;
        }
        if p >= limit_2 {
            break;
        }
        x_partition = 0;
        limit = limit_2;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "sse2")]
unsafe fn apply_filter_sse2_impl(
    render_buffer: &RenderBuffer,
    num_partitions: usize,
    h: &[Vec<FftData>],
    s: &mut FftData,
) {
    s.re.fill(0.0);
    s.im.fill(0.0);
    if num_partitions == 0 {
        return;
    }
    let render_fft = render_buffer.fft_buffer();
    let num_render_channels = render_fft[0].len();
    let limit_1 = (render_fft.len() - render_buffer.position()).min(num_partitions);
    let limit_2 = num_partitions;
    let mut x_partition = render_buffer.position();
    let mut limit = limit_1;
    let mut p = 0usize;
    loop {
        while p < limit {
            for ch in 0..num_render_channels {
                let x = &render_fft[x_partition][ch];
                let h_entry = &h[p][ch];
                let mut k = 0usize;
                while k < FFT_LENGTH_BY_2 {
                    let x_re = _mm_loadu_ps(x.re.as_ptr().add(k));
                    let x_im = _mm_loadu_ps(x.im.as_ptr().add(k));
                    let h_re = _mm_loadu_ps(h_entry.re.as_ptr().add(k));
                    let h_im = _mm_loadu_ps(h_entry.im.as_ptr().add(k));
                    let s_re = _mm_loadu_ps(s.re.as_ptr().add(k));
                    let s_im = _mm_loadu_ps(s.im.as_ptr().add(k));
                    let new_re = _mm_add_ps(
                        s_re,
                        _mm_sub_ps(_mm_mul_ps(x_re, h_re), _mm_mul_ps(x_im, h_im)),
                    );
                    let new_im = _mm_add_ps(
                        s_im,
                        _mm_add_ps(_mm_mul_ps(x_re, h_im), _mm_mul_ps(x_im, h_re)),
                    );
                    _mm_storeu_ps(s.re.as_mut_ptr().add(k), new_re);
                    _mm_storeu_ps(s.im.as_mut_ptr().add(k), new_im);
                    k += 4;
                }
                s.re[FFT_LENGTH_BY_2] += x.re[FFT_LENGTH_BY_2] * h_entry.re[FFT_LENGTH_BY_2]
                    - x.im[FFT_LENGTH_BY_2] * h_entry.im[FFT_LENGTH_BY_2];
                s.im[FFT_LENGTH_BY_2] += x.re[FFT_LENGTH_BY_2] * h_entry.im[FFT_LENGTH_BY_2]
                    + x.im[FFT_LENGTH_BY_2] * h_entry.re[FFT_LENGTH_BY_2];
            }
            p += 1;
            x_partition += 1;
        }
        if p >= limit_2 {
            break;
        }
        x_partition = 0;
        limit = limit_2;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "neon")]
unsafe fn apply_filter_neon_impl(
    render_buffer: &RenderBuffer,
    num_partitions: usize,
    h: &[Vec<FftData>],
    s: &mut FftData,
) {
    s.re.fill(0.0);
    s.im.fill(0.0);
    if num_partitions == 0 {
        return;
    }
    let render_fft = render_buffer.fft_buffer();
    let num_render_channels = render_fft[0].len();
    let limit_1 = (render_fft.len() - render_buffer.position()).min(num_partitions);
    let limit_2 = num_partitions;
    let mut x_partition = render_buffer.position();
    let mut limit = limit_1;
    let mut p = 0usize;
    loop {
        while p < limit {
            for ch in 0..num_render_channels {
                let x = &render_fft[x_partition][ch];
                let h_entry = &h[p][ch];
                let mut k = 0usize;
                while k < FFT_LENGTH_BY_2 {
                    let x_re = vld1q_f32(x.re.as_ptr().add(k));
                    let x_im = vld1q_f32(x.im.as_ptr().add(k));
                    let h_re = vld1q_f32(h_entry.re.as_ptr().add(k));
                    let h_im = vld1q_f32(h_entry.im.as_ptr().add(k));
                    let s_re = vld1q_f32(s.re.as_ptr().add(k));
                    let s_im = vld1q_f32(s.im.as_ptr().add(k));
                    let new_re = vaddq_f32(s_re, vmlsq_f32(vmulq_f32(x_re, h_re), x_im, h_im));
                    let new_im = vaddq_f32(s_im, vmlaq_f32(vmulq_f32(x_re, h_im), x_im, h_re));
                    vst1q_f32(s.re.as_mut_ptr().add(k), new_re);
                    vst1q_f32(s.im.as_mut_ptr().add(k), new_im);
                    k += 4;
                }
                s.re[FFT_LENGTH_BY_2] += x.re[FFT_LENGTH_BY_2] * h_entry.re[FFT_LENGTH_BY_2]
                    - x.im[FFT_LENGTH_BY_2] * h_entry.im[FFT_LENGTH_BY_2];
                s.im[FFT_LENGTH_BY_2] += x.re[FFT_LENGTH_BY_2] * h_entry.im[FFT_LENGTH_BY_2]
                    + x.im[FFT_LENGTH_BY_2] * h_entry.re[FFT_LENGTH_BY_2];
            }
            p += 1;
            x_partition += 1;
        }
        if p >= limit_2 {
            break;
        }
        x_partition = 0;
        limit = limit_2;
    }
}

/// Frequency-domain adaptive FIR filter mirroring the WebRTC reference implementation.
pub struct AdaptiveFirFilter {
    _data_dumper: ApmDataDumper,
    fft: Aec3Fft,
    optimization: Aec3Optimization,
    num_render_channels: usize,
    max_size_partitions: usize,
    size_change_duration_blocks: i32,
    one_by_size_change_duration_blocks: f32,
    current_size_partitions: usize,
    target_size_partitions: usize,
    old_target_size_partitions: usize,
    size_change_counter: i32,
    h: Vec<Vec<FftData>>,
    partition_to_constrain: usize,
}

impl AdaptiveFirFilter {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        max_size_partitions: usize,
        initial_size_partitions: usize,
        size_change_duration_blocks: usize,
        num_render_channels: usize,
        optimization: Aec3Optimization,
        data_dumper: ApmDataDumper,
    ) -> Self {
        assert!(max_size_partitions >= initial_size_partitions);
        assert!(size_change_duration_blocks > 0);
        assert!(num_render_channels > 0);

        let mut h = Vec::with_capacity(max_size_partitions);
        for _ in 0..max_size_partitions {
            h.push(vec![FftData::default(); num_render_channels]);
        }

        let size_change_duration_blocks = size_change_duration_blocks as i32;
        let mut filter = Self {
            _data_dumper: data_dumper,
            fft: Aec3Fft::new(),
            optimization,
            num_render_channels,
            max_size_partitions,
            size_change_duration_blocks,
            one_by_size_change_duration_blocks: 1.0 / size_change_duration_blocks as f32,
            current_size_partitions: initial_size_partitions,
            target_size_partitions: initial_size_partitions,
            old_target_size_partitions: initial_size_partitions,
            size_change_counter: 0,
            h,
            partition_to_constrain: 0,
        };
        zero_filter(0, filter.max_size_partitions, &mut filter.h);
        filter.set_size_partitions(initial_size_partitions, true);
        filter
    }

    pub fn handle_echo_path_change(&mut self) {
        zero_filter(
            self.current_size_partitions,
            self.max_size_partitions,
            &mut self.h,
        );
    }

    pub fn size_partitions(&self) -> usize {
        self.current_size_partitions
    }

    pub fn max_filter_size_partitions(&self) -> usize {
        self.max_size_partitions
    }

    pub fn set_size_partitions(&mut self, size: usize, immediate_effect: bool) {
        let size = size.min(self.max_size_partitions);
        self.target_size_partitions = size;
        if immediate_effect {
            let old_size = self.current_size_partitions;
            self.current_size_partitions = size;
            self.old_target_size_partitions = size;
            zero_filter(old_size, self.current_size_partitions, &mut self.h);
            if self.current_size_partitions > 0 {
                self.partition_to_constrain = self
                    .partition_to_constrain
                    .min(self.current_size_partitions - 1);
            } else {
                self.partition_to_constrain = 0;
            }
            self.size_change_counter = 0;
        } else {
            self.size_change_counter = self.size_change_duration_blocks;
        }
    }

    pub fn filter(&self, render_buffer: &RenderBuffer, s: &mut FftData) {
        match self.optimization {
            Aec3Optimization::Avx2 => {
                apply_filter_avx2(render_buffer, self.current_size_partitions, &self.h, s)
            }
            Aec3Optimization::Sse2 => {
                apply_filter_sse2(render_buffer, self.current_size_partitions, &self.h, s)
            }
            Aec3Optimization::Neon => {
                apply_filter_neon(render_buffer, self.current_size_partitions, &self.h, s)
            }
            Aec3Optimization::None => {
                apply_filter(render_buffer, self.current_size_partitions, &self.h, s)
            }
        }
    }

    pub fn adapt(&mut self, render_buffer: &RenderBuffer, g: &FftData) {
        self.adapt_and_update_size(render_buffer, g);
        self.constrain();
    }

    pub fn adapt_with_impulse_response(
        &mut self,
        render_buffer: &RenderBuffer,
        g: &FftData,
        impulse_response: &mut Vec<f32>,
    ) {
        self.adapt_and_update_size(render_buffer, g);
        self.constrain_and_update_impulse_response(impulse_response);
    }

    pub fn compute_frequency_response(&self, h2: &mut Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>) {
        if h2.len() < self.current_size_partitions {
            h2.resize(self.current_size_partitions, [0.0; FFT_LENGTH_BY_2_PLUS_1]);
        }
        match self.optimization {
            Aec3Optimization::Avx2 => {
                compute_frequency_response_avx2(self.current_size_partitions, &self.h, h2)
            }
            Aec3Optimization::Sse2 => {
                compute_frequency_response_sse2(self.current_size_partitions, &self.h, h2)
            }
            Aec3Optimization::Neon => {
                compute_frequency_response_neon(self.current_size_partitions, &self.h, h2)
            }
            Aec3Optimization::None => {
                compute_frequency_response(self.current_size_partitions, &self.h, h2)
            }
        }
    }

    pub fn scale_filter(&mut self, factor: f32) {
        for partition in &mut self.h {
            for channel in partition {
                for value in channel.re.iter_mut() {
                    *value *= factor;
                }
                for value in channel.im.iter_mut() {
                    *value *= factor;
                }
            }
        }
    }

    pub fn set_filter(&mut self, num_partitions: usize, h: &[Vec<FftData>]) {
        let limit = num_partitions.min(self.current_size_partitions);
        assert!(h.len() >= limit);
        for p in 0..limit {
            assert_eq!(self.h[p].len(), h[p].len());
            for ch in 0..self.num_render_channels {
                self.h[p][ch] = h[p][ch].clone();
            }
        }
    }

    pub fn get_filter(&self) -> &[Vec<FftData>] {
        &self.h
    }

    fn adapt_and_update_size(&mut self, render_buffer: &RenderBuffer, g: &FftData) {
        self.update_size();
        match self.optimization {
            Aec3Optimization::Avx2 => {
                adapt_partitions_avx2(render_buffer, g, self.current_size_partitions, &mut self.h)
            }
            Aec3Optimization::Sse2 => {
                adapt_partitions_sse2(render_buffer, g, self.current_size_partitions, &mut self.h)
            }
            Aec3Optimization::Neon => {
                adapt_partitions_neon(render_buffer, g, self.current_size_partitions, &mut self.h)
            }
            Aec3Optimization::None => {
                adapt_partitions(render_buffer, g, self.current_size_partitions, &mut self.h)
            }
        }
    }

    fn constrain(&mut self) {
        if self.current_size_partitions == 0 {
            return;
        }
        let mut h_time = [0.0f32; FFT_LENGTH];
        let partition = self
            .partition_to_constrain
            .min(self.current_size_partitions - 1);
        for ch in 0..self.num_render_channels {
            self.fft.ifft(&self.h[partition][ch], &mut h_time);
            for sample in &mut h_time[..FFT_LENGTH_BY_2] {
                *sample *= 1.0 / FFT_LENGTH_BY_2 as f32;
            }
            h_time[FFT_LENGTH_BY_2..].fill(0.0);
            self.fft.fft(&mut h_time, &mut self.h[partition][ch]);
        }
        self.partition_to_constrain = if partition + 1 < self.current_size_partitions {
            partition + 1
        } else {
            0
        };
    }

    fn constrain_and_update_impulse_response(&mut self, impulse_response: &mut Vec<f32>) {
        if self.current_size_partitions == 0 {
            impulse_response.clear();
            return;
        }

        let required_capacity = get_time_domain_length(self.max_size_partitions);
        if impulse_response.capacity() < required_capacity {
            impulse_response.reserve(required_capacity - impulse_response.capacity());
        }
        impulse_response.resize(get_time_domain_length(self.current_size_partitions), 0.0);

        let mut h_time = [0.0f32; FFT_LENGTH];
        let partition = self
            .partition_to_constrain
            .min(self.current_size_partitions - 1);
        let base = partition * FFT_LENGTH_BY_2;
        impulse_response[base..base + FFT_LENGTH_BY_2].fill(0.0);

        for ch in 0..self.num_render_channels {
            self.fft.ifft(&self.h[partition][ch], &mut h_time);
            for sample in &mut h_time[..FFT_LENGTH_BY_2] {
                *sample *= 1.0 / FFT_LENGTH_BY_2 as f32;
            }
            h_time[FFT_LENGTH_BY_2..].fill(0.0);

            if ch == 0 {
                impulse_response[base..base + FFT_LENGTH_BY_2]
                    .copy_from_slice(&h_time[..FFT_LENGTH_BY_2]);
            } else {
                for (dst, &src) in impulse_response[base..base + FFT_LENGTH_BY_2]
                    .iter_mut()
                    .zip(&h_time[..FFT_LENGTH_BY_2])
                {
                    if dst.abs() < src.abs() {
                        *dst = src;
                    }
                }
            }

            self.fft.fft(&mut h_time, &mut self.h[partition][ch]);
        }

        self.partition_to_constrain = if partition + 1 < self.current_size_partitions {
            partition + 1
        } else {
            0
        };
    }

    fn update_size(&mut self) {
        let old_size = self.current_size_partitions;
        if self.size_change_counter > 0 {
            self.size_change_counter -= 1;
            let change_factor =
                self.size_change_counter as f32 * self.one_by_size_change_duration_blocks;
            let averaged = self.old_target_size_partitions as f32 * change_factor
                + self.target_size_partitions as f32 * (1.0 - change_factor);
            self.current_size_partitions = averaged.max(1.0) as usize;
            if self.current_size_partitions > 0 {
                self.partition_to_constrain = self
                    .partition_to_constrain
                    .min(self.current_size_partitions - 1);
            } else {
                self.partition_to_constrain = 0;
            }
        } else {
            self.current_size_partitions = self.target_size_partitions;
            self.old_target_size_partitions = self.target_size_partitions;
        }
        zero_filter(old_size, self.current_size_partitions, &mut self.h);
    }
}

fn zero_filter(start: usize, end: usize, h: &mut [Vec<FftData>]) {
    if start >= end {
        return;
    }
    for partition in &mut h[start..end] {
        for channel in partition {
            channel.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::config::EchoCanceller3Config;
    use crate::audio_processing::aec3::adaptive_fir_filter_erl::compute_erl;
    use crate::audio_processing::aec3::aec_state::AecState;
    use crate::audio_processing::aec3::aec3_common::{
        BLOCK_SIZE, FFT_LENGTH, FFT_LENGTH_BY_2, FFT_LENGTH_BY_2_PLUS_1, detect_optimization,
        get_time_domain_length, num_bands_for_rate,
    };
    use crate::audio_processing::aec3::aec3_fft::{Aec3Fft, Window};
    use crate::audio_processing::aec3::block::Block;
    use crate::audio_processing::aec3::block_buffer::BlockBuffer;
    use crate::audio_processing::aec3::delay_estimate::DelayEstimate;
    use crate::audio_processing::aec3::echo_path_variability::{
        DelayAdjustment, EchoPathVariability,
    };
    use crate::audio_processing::aec3::fft_buffer::FftBuffer;
    use crate::audio_processing::aec3::render_delay_buffer::RenderDelayBuffer;
    use crate::audio_processing::aec3::render_signal_analyzer::RenderSignalAnalyzer;
    use crate::audio_processing::aec3::shadow_filter_update_gain::ShadowFilterUpdateGain;
    use crate::audio_processing::aec3::spectrum_buffer::SpectrumBuffer;
    use crate::audio_processing::aec3::subtractor_output::SubtractorOutput;
    use crate::audio_processing::logging::apm_data_dumper::ApmDataDumper;
    use crate::audio_processing::utility::cascaded_biquad_filter::{
        BiQuadCoefficients, CascadedBiQuadFilter,
    };
    use crate::test_support::echo_canceller_test_tools::{DelayBuffer, randomize_sample_vector};
    use crate::test_support::random::Random;

    fn populate_fft_data(data: &mut FftData, seed: f32) {
        for k in 0..FFT_LENGTH_BY_2_PLUS_1 {
            data.re[k] = seed + 0.07 * k as f32;
            data.im[k] = 0.5 * seed - 0.03 * k as f32;
        }
    }

    fn assert_fft_data_close(actual: &FftData, expected: &FftData, tolerance: f32) {
        for k in 0..FFT_LENGTH_BY_2_PLUS_1 {
            assert!(
                (actual.re[k] - expected.re[k]).abs() <= tolerance,
                "real mismatch at bin {k}: got {}, expected {}",
                actual.re[k],
                expected.re[k]
            );
            assert!(
                (actual.im[k] - expected.im[k]).abs() <= tolerance,
                "imag mismatch at bin {k}: got {}, expected {}",
                actual.im[k],
                expected.im[k]
            );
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
        let ulps = biased(expected).abs_diff(biased(actual));
        assert!(
            !expected.is_nan() && !actual.is_nan() && ulps <= 4,
            "expected {expected}, got {actual}"
        );
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    const OPTIMIZATION_TEST_RENDER_CHANNELS: [usize; 4] = [1, 2, 4, 8];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    const OPTIMIZATION_TEST_PARTITIONS: [usize; 5] = [2, 5, 12, 30, 50];

    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    fn randomize_block(random_generator: &mut Random, x: &mut Block) {
        for band in 0..x.num_bands() {
            for ch in 0..x.num_channels() {
                randomize_sample_vector(random_generator, x.view_mut(band, ch));
            }
        }
    }

    // Shared body of upstream's `FilterAdaptationSse2Optimizations` and
    // `FilterAdaptationAvx2Optimizations`.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn verify_filter_adaptation_optimization(
        apply_filter_opt: fn(&RenderBuffer, usize, &[Vec<FftData>], &mut FftData),
        adapt_partitions_opt: fn(&RenderBuffer, &FftData, usize, &mut [Vec<FftData>]),
    ) {
        const SAMPLE_RATE_HZ: i32 = 48_000;
        const NUM_BANDS: usize = num_bands_for_rate(SAMPLE_RATE_HZ);

        for num_render_channels in OPTIMIZATION_TEST_RENDER_CHANNELS {
            for num_partitions in OPTIMIZATION_TEST_PARTITIONS {
                let mut render_delay_buffer = RenderDelayBuffer::new(
                    EchoCanceller3Config::default(),
                    SAMPLE_RATE_HZ,
                    num_render_channels,
                );
                let mut random_generator = Random::new(42);
                let mut x = Block::new(NUM_BANDS, num_render_channels);
                let mut s_c = FftData::default();
                let mut s_opt = FftData::default();
                let mut g = FftData::default();
                let mut h_c = vec![vec![FftData::default(); num_render_channels]; num_partitions];
                let mut h_opt = vec![vec![FftData::default(); num_render_channels]; num_partitions];

                for k in 0..500 {
                    randomize_block(&mut random_generator, &mut x);
                    render_delay_buffer.insert(&x);
                    if k == 0 {
                        render_delay_buffer.reset();
                    }
                    render_delay_buffer.prepare_capture_processing();
                    let render_buffer = render_delay_buffer.render_buffer();

                    apply_filter_opt(&render_buffer, num_partitions, &h_opt, &mut s_opt);
                    apply_filter(&render_buffer, num_partitions, &h_c, &mut s_c);
                    for j in 0..FFT_LENGTH_BY_2_PLUS_1 {
                        assert_float_eq(s_c.re[j], s_opt.re[j]);
                        assert_float_eq(s_c.im[j], s_opt.im[j]);
                    }

                    for a in g.re.iter_mut() {
                        *a = random_generator.rand_float();
                    }
                    for a in g.im.iter_mut() {
                        *a = random_generator.rand_float();
                    }

                    adapt_partitions_opt(&render_buffer, &g, num_partitions, &mut h_opt);
                    adapt_partitions(&render_buffer, &g, num_partitions, &mut h_c);

                    for p in 0..num_partitions {
                        for ch in 0..num_render_channels {
                            for j in 0..FFT_LENGTH_BY_2_PLUS_1 {
                                assert_float_eq(h_c[p][ch].re[j], h_opt[p][ch].re[j]);
                                assert_float_eq(h_c[p][ch].im[j], h_opt[p][ch].im[j]);
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    type ComputeFrequencyResponseFn =
        fn(usize, &[Vec<FftData>], &mut Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>);

    // Shared body of upstream's `ComputeFrequencyResponse{Neon,Sse2,Avx2}Optimization`.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    fn verify_compute_frequency_response_optimization(
        compute_frequency_response_opt: ComputeFrequencyResponseFn,
    ) {
        for num_render_channels in OPTIMIZATION_TEST_RENDER_CHANNELS {
            for num_partitions in OPTIMIZATION_TEST_PARTITIONS {
                let mut h = vec![vec![FftData::default(); num_render_channels]; num_partitions];
                let mut h2 = vec![[0.0f32; FFT_LENGTH_BY_2_PLUS_1]; num_partitions];
                let mut h2_opt = vec![[0.0f32; FFT_LENGTH_BY_2_PLUS_1]; num_partitions];

                for (p, partition) in h.iter_mut().enumerate() {
                    for (ch, entry) in partition.iter_mut().enumerate() {
                        for k in 0..FFT_LENGTH_BY_2_PLUS_1 {
                            entry.re[k] = k as f32 + p as f32 / 3.0 + ch as f32;
                            entry.im[k] = p as f32 + k as f32 / 7.0 - ch as f32;
                        }
                    }
                }

                compute_frequency_response(num_partitions, &h, &mut h2);
                compute_frequency_response_opt(num_partitions, &h, &mut h2_opt);

                for p in 0..num_partitions {
                    for k in 0..FFT_LENGTH_BY_2_PLUS_1 {
                        assert_float_eq(h2[p][k], h2_opt[p][k]);
                    }
                }
            }
        }
    }

    // Verifies that the optimized methods for filter adaptation are similar to
    // their reference counterparts.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn filter_adaptation_neon_optimizations() {
        const SAMPLE_RATE_HZ: i32 = 48_000;
        const NUM_BANDS: usize = num_bands_for_rate(SAMPLE_RATE_HZ);

        for num_render_channels in OPTIMIZATION_TEST_RENDER_CHANNELS {
            for num_partitions in OPTIMIZATION_TEST_PARTITIONS {
                let mut render_delay_buffer = RenderDelayBuffer::new(
                    EchoCanceller3Config::default(),
                    SAMPLE_RATE_HZ,
                    num_render_channels,
                );
                let mut random_generator = Random::new(42);
                let mut x = Block::new(NUM_BANDS, num_render_channels);
                let mut s_c = FftData::default();
                let mut s_neon = FftData::default();
                let mut g = FftData::default();
                let mut h_c = vec![vec![FftData::default(); num_render_channels]; num_partitions];
                let mut h_neon =
                    vec![vec![FftData::default(); num_render_channels]; num_partitions];

                for k in 0..30 {
                    randomize_block(&mut random_generator, &mut x);
                    render_delay_buffer.insert(&x);
                    if k == 0 {
                        render_delay_buffer.reset();
                    }
                    render_delay_buffer.prepare_capture_processing();
                }
                let render_buffer = render_delay_buffer.render_buffer();

                for (j, a) in g.re.iter_mut().enumerate() {
                    *a = j as f32 / 10001.0;
                }
                for j in 1..FFT_LENGTH_BY_2 {
                    g.im[j] = j as f32 / 20001.0;
                }
                g.im[0] = 0.0;
                g.im[FFT_LENGTH_BY_2] = 0.0;

                adapt_partitions_neon(&render_buffer, &g, num_partitions, &mut h_neon);
                adapt_partitions(&render_buffer, &g, num_partitions, &mut h_c);
                adapt_partitions_neon(&render_buffer, &g, num_partitions, &mut h_neon);
                adapt_partitions(&render_buffer, &g, num_partitions, &mut h_c);

                for p in 0..num_partitions {
                    for ch in 0..num_render_channels {
                        for j in 0..FFT_LENGTH_BY_2_PLUS_1 {
                            assert_float_eq(h_c[p][ch].re[j], h_neon[p][ch].re[j]);
                            assert_float_eq(h_c[p][ch].im[j], h_neon[p][ch].im[j]);
                        }
                    }
                }

                apply_filter_neon(&render_buffer, num_partitions, &h_neon, &mut s_neon);
                apply_filter(&render_buffer, num_partitions, &h_c, &mut s_c);
                for j in 0..FFT_LENGTH_BY_2_PLUS_1 {
                    let tolerance = (s_c.re[j] * 0.00001).abs();
                    assert!(
                        (s_c.re[j] - s_neon.re[j]).abs() <= tolerance,
                        "re[{j}]: {} vs {}",
                        s_c.re[j],
                        s_neon.re[j]
                    );
                    assert!(
                        (s_c.im[j] - s_neon.im[j]).abs() <= tolerance,
                        "im[{j}]: {} vs {}",
                        s_c.im[j],
                        s_neon.im[j]
                    );
                }
            }
        }
    }

    // Verifies that the optimized method for frequency response computation is
    // bitexact to the reference counterpart.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn compute_frequency_response_neon_optimization() {
        verify_compute_frequency_response_optimization(compute_frequency_response_neon);
    }

    // Verifies that the optimized methods for filter adaptation are bitexact to
    // their reference counterparts.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn filter_adaptation_sse2_optimizations() {
        if detect_sse2() {
            verify_filter_adaptation_optimization(apply_filter_sse2, adapt_partitions_sse2);
        }
    }

    // Verifies that the optimized methods for filter adaptation are bitexact to
    // their reference counterparts.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn filter_adaptation_avx2_optimizations() {
        if detect_avx2() {
            verify_filter_adaptation_optimization(apply_filter_avx2, adapt_partitions_avx2);
        }
    }

    // Verifies that the optimized method for frequency response computation is
    // bitexact to the reference counterpart.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn compute_frequency_response_sse2_optimization() {
        if detect_sse2() {
            verify_compute_frequency_response_optimization(compute_frequency_response_sse2);
        }
    }

    // Verifies that the optimized method for frequency response computation is
    // bitexact to the reference counterpart.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn compute_frequency_response_avx2_optimization() {
        if detect_avx2() {
            verify_compute_frequency_response_optimization(compute_frequency_response_avx2);
        }
    }

    #[test]
    fn filter_statistics_access() {
        let optimization = detect_optimization();
        let data_dumper = ApmDataDumper::new(42);
        let filter = AdaptiveFirFilter::new(9, 9, 250, 1, optimization, data_dumper);
        let mut h2 = vec![[0.0f32; FFT_LENGTH_BY_2_PLUS_1]; filter.max_filter_size_partitions()];
        filter.compute_frequency_response(&mut h2);
        let mut erl = [0.0f32; FFT_LENGTH_BY_2_PLUS_1];
        compute_erl(optimization, &h2, &mut erl);
        assert!(erl.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn filter_size_matches_configuration() {
        let optimization = detect_optimization();
        for size in 1..5 {
            let data_dumper = ApmDataDumper::new(7);
            let filter = AdaptiveFirFilter::new(size, size, 10, 1, optimization, data_dumper);
            assert_eq!(size, filter.size_partitions());
        }
    }

    #[test]
    fn simd_helpers_match_scalar() {
        const BUFFER_SIZE: usize = 4;
        const NUM_CHANNELS: usize = 2;
        const NUM_PARTITIONS: usize = 3;

        let block_buffer = BlockBuffer::new(BUFFER_SIZE, 1, NUM_CHANNELS);
        let mut spectrum_buffer = SpectrumBuffer::new(BUFFER_SIZE, NUM_CHANNELS);
        let mut fft_buffer = FftBuffer::new(BUFFER_SIZE, NUM_CHANNELS);
        fft_buffer.read = 2;
        spectrum_buffer.read = 2;
        spectrum_buffer.write = fft_buffer.write;

        for slot in 0..BUFFER_SIZE {
            for ch in 0..NUM_CHANNELS {
                populate_fft_data(
                    &mut fft_buffer.buffer[slot][ch],
                    0.5 + slot as f32 * 0.75 + ch as f32 * 0.2,
                );
            }
        }

        let render_buffer = RenderBuffer::new(&block_buffer, &spectrum_buffer, &fft_buffer, true);

        let mut g = FftData::default();
        populate_fft_data(&mut g, 1.25);

        let mut initial_h = vec![vec![FftData::default(); NUM_CHANNELS]; NUM_PARTITIONS];
        for (p, partition) in initial_h.iter_mut().enumerate() {
            for (ch, entry) in partition.iter_mut().enumerate() {
                populate_fft_data(entry, 2.0 + p as f32 * 0.5 + ch as f32 * 0.1);
            }
        }

        let mut expected_h2 = Vec::new();
        compute_frequency_response(NUM_PARTITIONS, &initial_h, &mut expected_h2);
        let mut expected_adapted = initial_h.clone();
        adapt_partitions(&render_buffer, &g, NUM_PARTITIONS, &mut expected_adapted);
        let mut expected_filtered = FftData::default();
        apply_filter(
            &render_buffer,
            NUM_PARTITIONS,
            &initial_h,
            &mut expected_filtered,
        );

        for optimization in [
            Aec3Optimization::Sse2,
            Aec3Optimization::Avx2,
            Aec3Optimization::Neon,
        ] {
            let mut actual_h2 = Vec::new();
            match optimization {
                Aec3Optimization::Sse2 => {
                    compute_frequency_response_sse2(NUM_PARTITIONS, &initial_h, &mut actual_h2)
                }
                Aec3Optimization::Avx2 => {
                    compute_frequency_response_avx2(NUM_PARTITIONS, &initial_h, &mut actual_h2)
                }
                Aec3Optimization::Neon => {
                    compute_frequency_response_neon(NUM_PARTITIONS, &initial_h, &mut actual_h2)
                }
                Aec3Optimization::None => unreachable!(),
            }
            assert_eq!(
                expected_h2, actual_h2,
                "frequency response mismatch for {optimization:?}"
            );

            let mut actual_adapted = initial_h.clone();
            match optimization {
                Aec3Optimization::Sse2 => {
                    adapt_partitions_sse2(&render_buffer, &g, NUM_PARTITIONS, &mut actual_adapted)
                }
                Aec3Optimization::Avx2 => {
                    adapt_partitions_avx2(&render_buffer, &g, NUM_PARTITIONS, &mut actual_adapted)
                }
                Aec3Optimization::Neon => {
                    adapt_partitions_neon(&render_buffer, &g, NUM_PARTITIONS, &mut actual_adapted)
                }
                Aec3Optimization::None => unreachable!(),
            }
            assert_eq!(
                expected_adapted, actual_adapted,
                "adapt mismatch for {optimization:?}"
            );

            let mut actual_filtered = FftData::default();
            match optimization {
                Aec3Optimization::Sse2 => apply_filter_sse2(
                    &render_buffer,
                    NUM_PARTITIONS,
                    &initial_h,
                    &mut actual_filtered,
                ),
                Aec3Optimization::Avx2 => apply_filter_avx2(
                    &render_buffer,
                    NUM_PARTITIONS,
                    &initial_h,
                    &mut actual_filtered,
                ),
                Aec3Optimization::Neon => apply_filter_neon(
                    &render_buffer,
                    NUM_PARTITIONS,
                    &initial_h,
                    &mut actual_filtered,
                ),
                Aec3Optimization::None => unreachable!(),
            }
            assert_fft_data_close(&actual_filtered, &expected_filtered, 1e-5);
        }
    }

    #[test]
    fn filter_and_adapt_converges_on_synthetic_echo_paths() {
        const SAMPLE_RATE_HZ: i32 = 48_000;
        const NUM_BANDS: usize = num_bands_for_rate(SAMPLE_RATE_HZ);
        const NUM_BLOCKS_PER_RENDER_CHANNEL: usize = 1000;
        const HIGHPASS: BiQuadCoefficients = BiQuadCoefficients {
            b: [0.97261, -1.94523, 0.97261],
            a: [-1.94448, 0.94598],
        };
        const DELAYS: [usize; 5] = [0, 64, 150, 200, 301];

        for &num_capture_channels in &[1usize, 2, 4] {
            for &num_render_channels in &[1usize, 2, 3, 6, 8] {
                let optimization = detect_optimization();
                let mut config = EchoCanceller3Config::default();
                config.delay.default_delay = 1;
                let data_dumper = ApmDataDumper::new(1234);
                let mut filter = AdaptiveFirFilter::new(
                    config.filter.main.length_blocks,
                    config.filter.main.length_blocks,
                    config.filter.config_change_duration_blocks,
                    num_render_channels,
                    optimization,
                    data_dumper,
                );
                let mut h2 =
                    vec![
                        vec![[0.0f32; FFT_LENGTH_BY_2_PLUS_1]; filter.max_filter_size_partitions()];
                        num_capture_channels
                    ];
                let mut impulse_responses =
                    vec![
                        vec![0.0f32; get_time_domain_length(filter.max_filter_size_partitions())];
                        num_capture_channels
                    ];
                let fft = Aec3Fft::new();
                let mut render_delay_buffer =
                    RenderDelayBuffer::new(config.clone(), SAMPLE_RATE_HZ, num_render_channels);
                let mut gain = ShadowFilterUpdateGain::new(
                    config.filter.shadow.clone(),
                    config.filter.config_change_duration_blocks,
                );
                let mut random_generator = Random::new(42);
                let mut x = Block::new(NUM_BANDS, num_render_channels);
                let mut n = vec![0.0f32; BLOCK_SIZE];
                let mut y = vec![0.0f32; BLOCK_SIZE];
                let mut aec_state =
                    AecState::new(EchoCanceller3Config::default(), num_capture_channels);
                let mut render_signal_analyzer = RenderSignalAnalyzer::new(&config);
                let delay_estimate: Option<DelayEstimate> = None;
                let mut e = vec![0.0f32; BLOCK_SIZE];
                let mut s_scratch = [0.0f32; FFT_LENGTH];
                let mut output = vec![SubtractorOutput::new(); num_capture_channels];
                for o in &mut output {
                    o.reset();
                }
                let mut s_freq = FftData::default();
                let mut g_freq = FftData::default();
                let mut e_freq = FftData::default();
                let y2 = vec![[0.0f32; FFT_LENGTH_BY_2_PLUS_1]; num_capture_channels];
                let e2_main = vec![[0.0f32; FFT_LENGTH_BY_2_PLUS_1]; num_capture_channels];
                let mut render_power = [0.0f32; FFT_LENGTH_BY_2_PLUS_1];
                const SCALE: f32 = 1.0 / FFT_LENGTH_BY_2 as f32;
                let variability = EchoPathVariability::new(false, DelayAdjustment::None, false);

                for &delay_samples in &DELAYS {
                    let mut delay_buffer =
                        vec![DelayBuffer::<f32>::new(delay_samples); num_render_channels];
                    let mut x_hp_filter: Vec<CascadedBiQuadFilter> = (0..num_render_channels)
                        .map(|_| CascadedBiQuadFilter::with_coefficients(HIGHPASS, 1))
                        .collect();
                    let mut y_hp_filter = CascadedBiQuadFilter::with_coefficients(HIGHPASS, 1);
                    let num_blocks_to_process = NUM_BLOCKS_PER_RENDER_CHANNEL * num_render_channels;
                    let mut delayed_samples = vec![vec![0.0f32; BLOCK_SIZE]; num_render_channels];
                    for j in 0..num_blocks_to_process {
                        y.fill(0.0);
                        for ch in 0..num_render_channels {
                            randomize_sample_vector(&mut random_generator, x.view_mut(0, ch));
                            let delayed = &mut delayed_samples[ch];
                            delay_buffer[ch].delay(x.view(0, ch), delayed);
                            for k in 0..BLOCK_SIZE {
                                y[k] += delayed[k] / num_render_channels as f32;
                            }
                        }

                        randomize_sample_vector(&mut random_generator, &mut n);
                        let noise_scaling = 1.0 / 100.0 / num_render_channels as f32;
                        for k in 0..BLOCK_SIZE {
                            y[k] += n[k] * noise_scaling;
                        }

                        for ch in 0..num_render_channels {
                            x_hp_filter[ch].process_in_place(x.view_mut(0, ch));
                        }
                        y_hp_filter.process_in_place(&mut y);

                        render_delay_buffer.insert(&x);
                        if j == 0 {
                            render_delay_buffer.reset();
                        }
                        render_delay_buffer.prepare_capture_processing();
                        let render_buffer = render_delay_buffer.render_buffer();

                        let min_delay = aec_state.min_direct_path_filter_delay();
                        let delay_partitions = if min_delay >= 0 {
                            Some(min_delay as usize)
                        } else {
                            None
                        };
                        render_signal_analyzer.update(&render_buffer, delay_partitions);

                        filter.filter(&render_buffer, &mut s_freq);
                        fft.ifft(&s_freq, &mut s_scratch);
                        for k in 0..BLOCK_SIZE {
                            let estimate = s_scratch[k + FFT_LENGTH_BY_2] * SCALE;
                            e[k] = (y[k] - estimate).clamp(-32_768.0, 32_767.0);
                        }
                        fft.zero_padded_fft(&e, Window::Rectangular, &mut e_freq);
                        for channel in &mut output {
                            for k in 0..BLOCK_SIZE {
                                channel.s_main[k] = SCALE * s_scratch[k + FFT_LENGTH_BY_2];
                            }
                        }

                        render_buffer.spectral_sum(filter.size_partitions(), &mut render_power);
                        gain.compute(
                            &render_power,
                            &render_signal_analyzer,
                            &e_freq,
                            filter.size_partitions(),
                            false,
                            &mut g_freq,
                        );
                        filter.adapt_with_impulse_response(
                            &render_buffer,
                            &g_freq,
                            &mut impulse_responses[0],
                        );
                        aec_state.handle_echo_path_change(&variability);
                        filter.compute_frequency_response(&mut h2[0]);
                        aec_state.update(
                            delay_estimate.clone(),
                            &h2,
                            &impulse_responses,
                            &render_buffer,
                            &e2_main,
                            &y2,
                            &output,
                        );
                    }

                    let e_energy: f32 = e.iter().map(|v| v * v).sum();
                    let y_energy: f32 = y.iter().map(|v| v * v).sum();
                    assert!(
                        1000.0 * e_energy < y_energy,
                        "filter failed to attenuate echo for channels c={}, r={}, delay={}",
                        num_capture_channels,
                        num_render_channels,
                        delay_samples
                    );
                }
            }
        }
    }
}
