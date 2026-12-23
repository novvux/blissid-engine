// SPDX-License-Identifier: GPL-3.0-or-later
//! Audio decoding and bliss feature extraction (optional `analysis` feature).
//!
//! This is the single implementation shared by the Android JNI bridge
//! (`deps/BlissAnalyzer`) and the Flutter companion (`companion/rust`).
#![allow(unsafe_code)]

use std::borrow::Cow;
use std::fs::File;

use bliss_audio::Song;
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};
use symphonia::core::audio::{AudioBuffer, AudioBufferRef, AudioPlanes, Signal};
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::conv::FromSample;
use symphonia::core::formats::{FormatOptions, SeekMode, SeekTo};
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use symphonia::core::sample::Sample;
use symphonia::core::units::{Time, TimeBase};

use crate::constants::{MAX_SECONDS, MAX_SEQUENTIAL_FALLBACK_MS, MAX_WINDOW_TOTAL_MS, SAMPLE_RATE};
use crate::error::{CoreError, CoreResult};

fn normalize_windows(windows: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = windows
        .iter()
        .copied()
        .filter(|(_, duration)| *duration > 0)
        .collect();
    out.sort_by_key(|(start, _)| *start);
    let mut remaining = MAX_WINDOW_TOTAL_MS;
    out.retain_mut(|(_, duration)| {
        if remaining == 0 {
            return false;
        }
        if *duration > remaining {
            *duration = remaining;
        }
        remaining -= *duration;
        true
    });
    out
}

/// Windows used when the container cannot seek: keep the requested windows
/// only if the whole span fits in the bounded sequential decode; otherwise fall
/// back to the opening moments.
fn sequential_fallback_windows(windows: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let last_end = windows
        .iter()
        .map(|(start, duration)| start.saturating_add(*duration))
        .max()
        .unwrap_or(0);
    if last_end <= MAX_SEQUENTIAL_FALLBACK_MS {
        windows.to_vec()
    } else {
        let total: u64 = windows
            .iter()
            .map(|(_, duration)| *duration)
            .sum::<u64>()
            .min(MAX_WINDOW_TOTAL_MS);
        vec![(0, total)]
    }
}

/// Resamples mono samples to 22050 Hz with the parameters bliss's own
/// Symphonia decoder uses. At the target rate the input is borrowed.
fn resample_to_22050<'a>(samples: &'a [f32], sample_rate: u32) -> CoreResult<Cow<'a, [f32]>> {
    if sample_rate == SAMPLE_RATE {
        return Ok(Cow::Borrowed(samples));
    }
    if samples.is_empty() {
        return Ok(Cow::Owned(Vec::new()));
    }
    let mut resampler = Fft::new(
        sample_rate as usize,
        SAMPLE_RATE as usize,
        1024,
        4,
        1,
        FixedSync::Input,
    )
    .map_err(|error| CoreError::Analysis(error.to_string()))?;
    let output_len = resampler.process_all_needed_output_len(samples.len());
    let mut output = vec![0f32; output_len];
    let input = InterleavedSlice::new(samples, 1, samples.len())
        .map_err(|error| CoreError::Analysis(error.to_string()))?;
    let mut output_adapter = InterleavedSlice::new_mut(&mut output, 1, output_len)
        .map_err(|error| CoreError::Analysis(error.to_string()))?;
    let (_, written) = resampler
        .process_all_into_buffer(&input, &mut output_adapter, samples.len(), None)
        .map_err(|error| CoreError::Analysis(error.to_string()))?;
    output.truncate(written);
    Ok(Cow::Owned(output))
}

/// Computes the bliss feature vector for mono f32 samples. Samples are
/// resampled to 22050 Hz when needed.
pub fn analyze_samples(sample_rate: u32, samples: &[f32]) -> CoreResult<Vec<f32>> {
    if samples.is_empty() {
        return Err(CoreError::Analysis("empty sample array".to_owned()));
    }
    let resampled = resample_to_22050(samples, sample_rate)?;
    let analysis = Song::analyze(resampled.as_ref())
        .map_err(|error| CoreError::Analysis(error.to_string()))?;
    Ok(analysis.as_vec())
}

fn mix_to_mono_generic_range<S>(
    planes: &AudioPlanes<S>,
    start: usize,
    len: usize,
    out: &mut Vec<f32>,
) where
    S: Sample,
    f32: FromSample<S>,
{
    let channels = planes.planes();
    if channels.is_empty() || len == 0 {
        return;
    }
    let dest = out.len();
    out.resize(dest + len, 0.0);
    let inv = 1.0 / channels.len() as f32;
    for i in 0..len {
        let mut acc = 0f32;
        for plane in channels {
            acc += f32::from_sample(plane[start + i]);
        }
        out[dest + i] = acc * inv;
    }
}

fn append_mono_range<S>(
    decoded: &AudioBuffer<S>,
    start: usize,
    len: usize,
    out: &mut Vec<f32>,
) -> CoreResult<()>
where
    S: Sample,
    f32: FromSample<S>,
{
    if start + len > decoded.frames() {
        return Err(CoreError::Analysis("sample range out of bounds".to_owned()));
    }
    let channels = decoded.spec().channels.count();
    if channels == 0 || len == 0 {
        return Ok(());
    }
    mix_to_mono_generic_range(&decoded.planes(), start, len, out);
    Ok(())
}

fn append_from_buffer(
    decoded: &AudioBufferRef<'_>,
    start: usize,
    len: usize,
    out: &mut Vec<f32>,
) -> CoreResult<()> {
    match decoded {
        AudioBufferRef::U8(buf) => append_mono_range(buf, start, len, out),
        AudioBufferRef::U16(buf) => append_mono_range(buf, start, len, out),
        AudioBufferRef::U24(buf) => append_mono_range(buf, start, len, out),
        AudioBufferRef::U32(buf) => append_mono_range(buf, start, len, out),
        AudioBufferRef::S8(buf) => append_mono_range(buf, start, len, out),
        AudioBufferRef::S16(buf) => append_mono_range(buf, start, len, out),
        AudioBufferRef::S24(buf) => append_mono_range(buf, start, len, out),
        AudioBufferRef::S32(buf) => append_mono_range(buf, start, len, out),
        AudioBufferRef::F32(buf) => append_mono_range(buf, start, len, out),
        AudioBufferRef::F64(buf) => append_mono_range(buf, start, len, out),
    }
}

struct SymphoniaStream {
    format: Box<dyn symphonia::core::formats::FormatReader>,
    decoder: Box<dyn symphonia::core::codecs::Decoder>,
    track_id: u32,
    sample_rate: u32,
    time_base: TimeBase,
    start_time_seconds: f64,
}

fn open_symphonia_stream(path: &str) -> CoreResult<SymphoniaStream> {
    let file = File::open(path).map_err(|error| CoreError::Analysis(error.to_string()))?;
    let mss = MediaSourceStream::new(Box::new(file), MediaSourceStreamOptions::default());
    let ext = path.rsplit('.').next().unwrap_or("");
    let mut hint = Hint::new();
    hint.with_extension(ext);
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|error| CoreError::Analysis(error.to_string()))?;
    let format = probed.format;
    let (track_id, codec_params) = {
        let track = format
            .default_track()
            .ok_or_else(|| CoreError::Analysis("no audio track".to_owned()))?;
        (track.id, track.codec_params.clone())
    };
    let sample_rate = codec_params.sample_rate.unwrap_or(44_100);
    let time_base = codec_params
        .time_base
        .unwrap_or(TimeBase::new(1, sample_rate));
    let time_base_seconds = f64::from(time_base.numer) / f64::from(time_base.denom);
    let start_time_seconds = codec_params.start_ts as f64 * time_base_seconds;
    let decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|error| CoreError::Analysis(error.to_string()))?;
    Ok(SymphoniaStream {
        format,
        decoder,
        track_id,
        sample_rate,
        time_base,
        start_time_seconds,
    })
}

fn collect_symphonia_window(
    stream: &mut SymphoniaStream,
    start_ms: u64,
    duration_ms: u64,
    first: bool,
    out: &mut Vec<f32>,
) -> CoreResult<usize> {
    let target_seconds = duration_ms as f64 / 1000.0;
    let skip_seconds = if start_ms > 0 || !first {
        let time = Time::from(stream.start_time_seconds + start_ms as f64 / 1000.0);
        let seeked = stream
            .format
            .seek(
                SeekMode::Coarse,
                SeekTo::Time {
                    time,
                    track_id: Some(stream.track_id),
                },
            )
            .map_err(|error| CoreError::Analysis(format!("symphonia seek failed: {error}")))?;
        stream.decoder.reset();
        let time_base_seconds =
            f64::from(stream.time_base.numer) / f64::from(stream.time_base.denom);
        seeked.required_ts.saturating_sub(seeked.actual_ts) as f64 * time_base_seconds
    } else {
        0.0
    };

    let before = out.len();
    let mut remaining_skip: Option<usize> = None;
    let mut remaining_take: Option<usize> = None;

    while remaining_take.is_none_or(|take| take > 0) {
        let packet = match stream.format.next_packet() {
            Ok(packet) => packet,
            Err(_) => break,
        };
        if packet.track_id() != stream.track_id {
            continue;
        }
        let decoded = match stream.decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(_) => continue,
        };
        let rate = decoded.spec().rate;
        if rate != stream.sample_rate {
            stream.sample_rate = rate;
        }
        let rate_f = f64::from(rate);
        if remaining_take.is_none() {
            remaining_skip = Some((skip_seconds * rate_f).round().max(0.0) as usize);
            remaining_take = Some((target_seconds * rate_f).round().max(1.0) as usize);
        }
        let nframes = decoded.frames();
        let mut start_in_buffer = 0usize;
        if let Some(skip) = remaining_skip.as_mut() {
            if *skip > 0 {
                let skipped = (*skip).min(nframes);
                *skip -= skipped;
                start_in_buffer = skipped;
                if *skip > 0 {
                    continue;
                }
            }
        }
        if start_in_buffer >= nframes {
            continue;
        }
        let take_left = remaining_take.unwrap_or(0);
        let len = (nframes - start_in_buffer).min(take_left);
        if len == 0 {
            break;
        }
        append_from_buffer(&decoded, start_in_buffer, len, out)?;
        remaining_take = Some(take_left - len);
    }

    Ok(out.len() - before)
}

fn decode_symphonia_windows_seek(
    path: &str,
    windows: &[(u64, u64)],
) -> CoreResult<(u32, Vec<f32>)> {
    let mut stream = open_symphonia_stream(path)?;
    let mut samples = Vec::new();
    for (i, &(start_ms, duration_ms)) in windows.iter().enumerate() {
        let collected =
            collect_symphonia_window(&mut stream, start_ms, duration_ms, i == 0, &mut samples)?;
        if collected == 0 {
            return Err(CoreError::Analysis(
                "symphonia window decoded no audio".to_owned(),
            ));
        }
    }
    Ok((stream.sample_rate, samples))
}

fn decode_symphonia_windows_sequential(
    path: &str,
    windows: &[(u64, u64)],
) -> CoreResult<(u32, Vec<f32>)> {
    let mut stream = open_symphonia_stream(path)?;
    let mut samples = Vec::new();
    let mut position_frames: u64 = 0;
    let mut window_index = 0usize;

    while window_index < windows.len() {
        let packet = match stream.format.next_packet() {
            Ok(packet) => packet,
            Err(_) => break,
        };
        if packet.track_id() != stream.track_id {
            continue;
        }
        let decoded = match stream.decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(_) => continue,
        };
        let rate = decoded.spec().rate;
        if rate != stream.sample_rate {
            stream.sample_rate = rate;
        }
        let rate_f = f64::from(rate);
        let nframes = decoded.frames();
        let packet_start = position_frames;
        let packet_end = position_frames + nframes as u64;

        while window_index < windows.len() {
            let (start_ms, duration_ms) = windows[window_index];
            let window_start = (start_ms as f64 * rate_f / 1000.0).round().max(0.0) as u64;
            let window_end = ((start_ms + duration_ms) as f64 * rate_f / 1000.0)
                .round()
                .max(0.0) as u64;
            if packet_end <= window_start {
                break;
            }
            if packet_start >= window_end {
                window_index += 1;
                continue;
            }
            let segment_start = packet_start.max(window_start);
            let segment_end = packet_end.min(window_end);
            if segment_end > segment_start {
                let offset = (segment_start - packet_start) as usize;
                let len = (segment_end - segment_start) as usize;
                append_from_buffer(&decoded, offset, len, &mut samples)?;
            }
            if packet_end >= window_end {
                window_index += 1;
            } else {
                break;
            }
        }
        position_frames = packet_end;
    }

    if samples.is_empty() {
        return Err(CoreError::Analysis("no audio data".to_owned()));
    }
    Ok((stream.sample_rate, samples))
}

/// Decodes any Symphonia-supported file, collecting only the requested
/// `(start_ms, duration_ms)` windows. Falls back to a bounded sequential decode
/// when seeking is unavailable.
pub fn decode_symphonia_windows(path: &str, windows: &[(u64, u64)]) -> CoreResult<(u32, Vec<f32>)> {
    let normalized = normalize_windows(windows);
    if normalized.is_empty() {
        return Err(CoreError::Analysis("no analysis windows".to_owned()));
    }
    match decode_symphonia_windows_seek(path, &normalized) {
        Ok(result) if !result.1.is_empty() => Ok(result),
        _ => decode_symphonia_windows_sequential(path, &sequential_fallback_windows(&normalized)),
    }
}

/// Legacy single-window entry point: decodes up to 30 seconds from the start.
pub fn decode_symphonia(path: &str) -> CoreResult<(u32, Vec<f32>)> {
    decode_symphonia_windows(path, &[(0, MAX_SECONDS * 1000)])
}

/// Vendored libopus linkage (Android only; built per-ABI by `native/*/libopus.a`).
#[cfg(target_os = "android")]
mod opus_ffi {
    use libc::c_int;

    #[repr(C)]
    pub struct OpusDecoder {
        _private: [u8; 0],
    }

    #[link(name = "opus")]
    extern "C" {
        pub fn opus_decoder_create(
            fs: c_int,
            channels: c_int,
            error: *mut c_int,
        ) -> *mut OpusDecoder;
        pub fn opus_decoder_destroy(st: *mut OpusDecoder);
        pub fn opus_decode_float(
            st: *mut OpusDecoder,
            data: *const u8,
            len: c_int,
            pcm: *mut f32,
            frame_size: c_int,
            decode_fec: c_int,
        ) -> c_int;
        pub fn opus_packet_get_nb_samples(packet: *const u8, len: c_int, fs: c_int) -> c_int;
    }
}

#[cfg(target_os = "android")]
struct OpusHeadInfo {
    channels: usize,
    preskip: u64,
    serial: u32,
}

#[cfg(target_os = "android")]
struct OpusStream {
    reader: ogg::reading::PacketReader<std::io::BufReader<File>>,
    info: OpusHeadInfo,
}

#[cfg(target_os = "android")]
struct OpusDecoderGuard {
    ptr: *mut opus_ffi::OpusDecoder,
}

#[cfg(target_os = "android")]
impl Drop for OpusDecoderGuard {
    fn drop(&mut self) {
        unsafe { opus_ffi::opus_decoder_destroy(self.ptr) };
    }
}

#[cfg(target_os = "android")]
struct OpusPage {
    start_gp: u64,
    end_gp: u64,
    packets: Vec<(Vec<u8>, u64, u64)>,
}

#[cfg(target_os = "android")]
fn open_opus_stream(path: &str) -> CoreResult<OpusStream> {
    use ogg::reading::PacketReader;
    use std::io::BufReader;

    let file = File::open(path).map_err(|error| CoreError::Analysis(error.to_string()))?;
    let mut reader = PacketReader::new(BufReader::new(file));
    let head = reader
        .read_packet()
        .map_err(|error| CoreError::Analysis(error.to_string()))?
        .ok_or_else(|| CoreError::Analysis("missing opus header".to_owned()))?;
    if head.data.len() < 19 || &head.data[..8] != b"OpusHead".as_slice() {
        return Err(CoreError::Analysis("invalid opus header".to_owned()));
    }
    let channels = head.data[9] as usize;
    if channels == 0 {
        return Err(CoreError::Analysis("invalid opus channel count".to_owned()));
    }
    // libopus' normal decoder API handles mono and stereo; multistream layouts
    // are rare in music libraries and were never supported by this bridge.
    let channels = if channels == 1 { 1 } else { 2 };
    let preskip = u64::from(u16::from_le_bytes([head.data[10], head.data[11]]));
    let serial = head.stream_serial();
    let _tags = reader
        .read_packet()
        .map_err(|error| CoreError::Analysis(error.to_string()))?;
    Ok(OpusStream {
        reader,
        info: OpusHeadInfo {
            channels,
            preskip,
            serial,
        },
    })
}

#[cfg(target_os = "android")]
fn opus_decoder_new(channels: usize) -> CoreResult<OpusDecoderGuard> {
    let mut err: libc::c_int = 0;
    let ptr = unsafe { opus_ffi::opus_decoder_create(48_000, channels as libc::c_int, &mut err) };
    if ptr.is_null() {
        Err(CoreError::Analysis(format!(
            "opus_decoder_create failed err={err}"
        )))
    } else {
        Ok(OpusDecoderGuard { ptr })
    }
}

#[cfg(target_os = "android")]
fn read_opus_page(stream: &mut OpusStream) -> CoreResult<Option<OpusPage>> {
    let serial = stream.info.serial;
    let mut raw: Vec<Vec<u8>> = Vec::new();
    let mut page_end_gp: Option<u64> = None;
    loop {
        match stream
            .reader
            .read_packet()
            .map_err(|error| CoreError::Analysis(error.to_string()))?
        {
            Some(packet) => {
                if packet.stream_serial() != serial {
                    continue;
                }
                let last_in_page = packet.last_in_page();
                page_end_gp = Some(packet.absgp_page());
                raw.push(packet.data);
                if last_in_page {
                    break;
                }
            }
            None => {
                if raw.is_empty() {
                    return Ok(None);
                }
                break;
            }
        }
    }

    let mut sample_counts = Vec::with_capacity(raw.len());
    let mut page_total: u64 = 0;
    for data in &raw {
        let n = unsafe {
            opus_ffi::opus_packet_get_nb_samples(data.as_ptr(), data.len() as libc::c_int, 48_000)
        };
        let n = if n > 0 { n as u64 } else { 0 };
        sample_counts.push(n);
        page_total = page_total.saturating_add(n);
    }

    let end_gp = page_end_gp.unwrap_or(0);
    let start_gp = end_gp.saturating_sub(page_total);
    let mut cursor = start_gp;
    let mut packets = Vec::with_capacity(raw.len());
    for (data, n) in raw.into_iter().zip(sample_counts) {
        let start = cursor;
        let end = cursor.saturating_add(n);
        cursor = end;
        packets.push((data, start, end));
    }
    Ok(Some(OpusPage {
        start_gp,
        end_gp,
        packets,
    }))
}

#[cfg(target_os = "android")]
fn decode_opus_packet(decoder: &OpusDecoderGuard, data: &[u8], scratch: &mut [f32]) -> usize {
    if data.is_empty() {
        return 0;
    }
    let n = unsafe {
        opus_ffi::opus_decode_float(
            decoder.ptr,
            data.as_ptr(),
            data.len() as libc::c_int,
            scratch.as_mut_ptr(),
            5760,
            0,
        )
    };
    if n < 0 {
        0
    } else {
        n as usize
    }
}

#[cfg(target_os = "android")]
fn append_opus_mono(
    scratch: &[f32],
    channels: usize,
    offset: usize,
    len: usize,
    out: &mut Vec<f32>,
) {
    if channels == 0 || len == 0 {
        return;
    }
    let available_frames = scratch.len() / channels;
    if offset >= available_frames {
        return;
    }
    let len = len.min(available_frames - offset);
    if len == 0 {
        return;
    }
    let start = offset * channels;
    if channels == 1 {
        out.extend_from_slice(&scratch[start..start + len]);
    } else {
        let inv = 1.0 / channels as f32;
        for i in 0..len {
            let base = (offset + i) * channels;
            let mut sum = 0f32;
            for c in 0..channels {
                sum += scratch[base + c];
            }
            out.push(sum * inv);
        }
    }
}

#[cfg(target_os = "android")]
fn opus_window_gp(preskip: u64, start_ms: u64, duration_ms: u64) -> (u64, u64) {
    let start = start_ms.saturating_mul(48).saturating_add(preskip);
    let end = start.saturating_add(duration_ms.saturating_mul(48));
    (start, end)
}

#[cfg(target_os = "android")]
fn collect_opus_window(
    stream: &mut OpusStream,
    start_ms: u64,
    duration_ms: u64,
    first: bool,
    out: &mut Vec<f32>,
    scratch: &mut [f32],
) -> CoreResult<()> {
    let (start_gp, end_gp) = opus_window_gp(stream.info.preskip, start_ms, duration_ms);
    if start_ms > 0 || !first {
        let found = stream
            .reader
            .seek_absgp(Some(stream.info.serial), start_gp)
            .map_err(|error| CoreError::Analysis(error.to_string()))?;
        if !found {
            return Err(CoreError::Analysis("opus seek failed".to_owned()));
        }
    }
    let channels = stream.info.channels;
    let decoder = opus_decoder_new(channels)?;

    loop {
        let page = match read_opus_page(stream)? {
            Some(page) => page,
            None => break,
        };
        if page.end_gp <= start_gp {
            continue;
        }
        if page.start_gp >= end_gp {
            break;
        }
        for (data, packet_start, _) in &page.packets {
            if *packet_start >= end_gp {
                break;
            }
            let n = decode_opus_packet(&decoder, data, scratch);
            if n == 0 {
                continue;
            }
            let actual_end = packet_start.saturating_add(n as u64);
            let segment_start = (*packet_start).max(start_gp);
            let segment_end = actual_end.min(end_gp);
            if segment_end > segment_start {
                let offset = (segment_start - *packet_start) as usize;
                let len = (segment_end - segment_start) as usize;
                append_opus_mono(scratch, channels, offset, len, out);
            }
        }
        if page.end_gp >= end_gp {
            break;
        }
    }
    Ok(())
}

#[cfg(target_os = "android")]
fn decode_opus_windows_seek(path: &str, windows: &[(u64, u64)]) -> CoreResult<(u32, Vec<f32>)> {
    let mut stream = open_opus_stream(path)?;
    let channels = stream.info.channels;
    let mut scratch = vec![0f32; 5760 * channels];
    let mut out = Vec::new();
    for (index, &(start_ms, duration_ms)) in windows.iter().enumerate() {
        collect_opus_window(
            &mut stream,
            start_ms,
            duration_ms,
            index == 0,
            &mut out,
            &mut scratch,
        )?;
    }
    if out.is_empty() {
        return Err(CoreError::Analysis("no audio data".to_owned()));
    }
    Ok((48_000, out))
}

#[cfg(target_os = "android")]
fn decode_opus_windows_sequential(
    path: &str,
    windows: &[(u64, u64)],
) -> CoreResult<(u32, Vec<f32>)> {
    let mut stream = open_opus_stream(path)?;
    let channels = stream.info.channels;
    let decoder = opus_decoder_new(channels)?;
    let mut scratch = vec![0f32; 5760 * channels];
    let mut out = Vec::new();
    let mut window_index = 0usize;

    while window_index < windows.len() {
        let page = match read_opus_page(&mut stream)? {
            Some(page) => page,
            None => break,
        };
        for (data, packet_start, _) in &page.packets {
            while window_index < windows.len() {
                let (_, window_end) = opus_window_gp(
                    stream.info.preskip,
                    windows[window_index].0,
                    windows[window_index].1,
                );
                if window_end <= *packet_start {
                    window_index += 1;
                } else {
                    break;
                }
            }
            if window_index >= windows.len() {
                break;
            }
            let (window_start, window_end) = opus_window_gp(
                stream.info.preskip,
                windows[window_index].0,
                windows[window_index].1,
            );
            if *packet_start >= window_end {
                continue;
            }
            let n = decode_opus_packet(&decoder, data, &mut scratch);
            if n == 0 {
                continue;
            }
            let actual_end = packet_start.saturating_add(n as u64);
            if actual_end <= window_start {
                continue;
            }
            let mut local_index = window_index;
            while local_index < windows.len() {
                let (start_gp, end_gp) = opus_window_gp(
                    stream.info.preskip,
                    windows[local_index].0,
                    windows[local_index].1,
                );
                if start_gp >= actual_end {
                    break;
                }
                let segment_start = (*packet_start).max(start_gp);
                let segment_end = actual_end.min(end_gp);
                if segment_end > segment_start {
                    let offset = (segment_start - *packet_start) as usize;
                    let len = (segment_end - segment_start) as usize;
                    append_opus_mono(&scratch, channels, offset, len, &mut out);
                }
                if actual_end >= end_gp {
                    local_index += 1;
                } else {
                    break;
                }
            }
            if local_index > window_index {
                window_index = local_index;
            }
        }
    }
    if out.is_empty() {
        return Err(CoreError::Analysis("no audio data".to_owned()));
    }
    Ok((48_000, out))
}

/// Decodes Ogg/Opus windows. On non-Android hosts the opus decoder is not
/// built, matching the previous JNI bridge.
pub fn decode_opus_windows(path: &str, windows: &[(u64, u64)]) -> CoreResult<(u32, Vec<f32>)> {
    let normalized = normalize_windows(windows);
    if normalized.is_empty() {
        return Err(CoreError::Analysis("no analysis windows".to_owned()));
    }
    #[cfg(target_os = "android")]
    {
        match decode_opus_windows_seek(path, &normalized) {
            Ok(result) if !result.1.is_empty() => Ok(result),
            _ => decode_opus_windows_sequential(path, &sequential_fallback_windows(&normalized)),
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (path, &normalized);
        Err(CoreError::Analysis(
            "opus decoder not built for host".to_owned(),
        ))
    }
}

/// Legacy single-window Opus entry point.
pub fn decode_opus(path: &str) -> CoreResult<(u32, Vec<f32>)> {
    decode_opus_windows(path, &[(0, MAX_SECONDS * 1000)])
}

/// Decodes a file and returns its bliss feature vector.
pub fn analyze_audio_file(path: &str, is_opus: bool) -> CoreResult<Vec<f32>> {
    analyze_audio_file_windows(path, is_opus, &[(0, MAX_SECONDS * 1000)])
}

/// Decodes only the requested windows and returns the bliss feature vector for
/// the combined sampled audio.
pub fn analyze_audio_file_windows(
    path: &str,
    is_opus: bool,
    windows: &[(u64, u64)],
) -> CoreResult<Vec<f32>> {
    let normalized = normalize_windows(windows);
    if normalized.is_empty() {
        return Err(CoreError::Analysis("no analysis windows".to_owned()));
    }
    let (sample_rate, samples) = if is_opus {
        decode_opus_windows(path, &normalized)?
    } else {
        decode_symphonia_windows(path, &normalized)?
    };
    if samples.is_empty() {
        return Err(CoreError::Analysis("no audio data".to_owned()));
    }
    if sample_rate == SAMPLE_RATE {
        return analyze_samples(sample_rate, &samples);
    }
    let resampled = resample_to_22050(&samples, sample_rate)?.into_owned();
    drop(samples);
    analyze_samples(SAMPLE_RATE, &resampled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn resample_downsamples() {
        let input: Vec<f32> = (0..48_000)
            .map(|i| (i as f32 / 48_000.0 * 440.0).sin())
            .collect();
        let out = resample_to_22050(&input, 48_000).unwrap();
        assert_eq!(out.len(), 22_050);
        assert!(!out.is_empty());
    }

    #[test]
    fn resample_borrows_at_target_rate() {
        let input: Vec<f32> = (0..22_050)
            .map(|i| (i as f32 / 22_050.0 * 440.0).sin())
            .collect();
        let out = resample_to_22050(&input, SAMPLE_RATE).unwrap();
        assert!(matches!(out, Cow::Borrowed(_)));
        assert_eq!(out.as_ref().as_ptr(), input.as_ptr());
    }

    #[test]
    fn analyze_returns_feature_vector() {
        let samples: Vec<f32> = (0..SAMPLE_RATE * 30)
            .map(|i| 0.5 * (i as f32 / SAMPLE_RATE as f32 * 440.0 * std::f32::consts::TAU).sin())
            .collect();
        let features = analyze_samples(SAMPLE_RATE, &samples).unwrap();
        assert_eq!(
            features.len(),
            23,
            "unexpected feature count {}",
            features.len()
        );
        assert!(features.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn analyze_errors_on_empty() {
        assert!(analyze_samples(SAMPLE_RATE, &[]).is_err());
    }

    #[test]
    fn normalize_windows_sorts_and_clamps() {
        let normalized = normalize_windows(&[(5000, 1000), (0, 1000), (5000, 0)]);
        assert_eq!(normalized, vec![(0, 1000), (5000, 1000)]);
        let huge = normalize_windows(&[(0, MAX_WINDOW_TOTAL_MS + 1000)]);
        assert_eq!(huge, vec![(0, MAX_WINDOW_TOTAL_MS)]);
    }

    #[test]
    fn sequential_fallback_keeps_short_spans_and_bounds_long_ones() {
        let windows = [(0, 10_000), (100_000, 10_000)];
        assert_eq!(sequential_fallback_windows(&windows), windows.to_vec());
        let far = [
            (3_600_000, 10_000),
            (7_200_000, 10_000),
            (10_800_000, 10_000),
        ];
        assert_eq!(sequential_fallback_windows(&far), vec![(0, 30_000)]);
    }

    fn write_tone_wav(path: &std::path::Path, duration_seconds: u32) {
        let rate = 22_050u32;
        let frames = rate * duration_seconds;
        let mut data = Vec::with_capacity(frames as usize * 2);
        for i in 0..frames {
            let second = i / rate;
            let amplitude = match second {
                0..=9 => 0.1f32,
                50..=59 => 0.8f32,
                110..=119 => 0.4f32,
                _ => 0.0f32,
            };
            let sample = (i as f32 / rate as f32 * 440.0 * std::f32::consts::TAU).sin()
                * amplitude
                * 32767.0;
            data.extend_from_slice(&(sample as i16).to_le_bytes());
        }
        let mut file = File::create(path).unwrap();
        file.write_all(b"RIFF").unwrap();
        file.write_all(&(36 + data.len() as u32).to_le_bytes())
            .unwrap();
        file.write_all(b"WAVEfmt ").unwrap();
        file.write_all(&16u32.to_le_bytes()).unwrap();
        file.write_all(&1u16.to_le_bytes()).unwrap();
        file.write_all(&1u16.to_le_bytes()).unwrap();
        file.write_all(&rate.to_le_bytes()).unwrap();
        file.write_all(&(rate * 2).to_le_bytes()).unwrap();
        file.write_all(&2u16.to_le_bytes()).unwrap();
        file.write_all(&16u16.to_le_bytes()).unwrap();
        file.write_all(b"data").unwrap();
        file.write_all(&(data.len() as u32).to_le_bytes()).unwrap();
        file.write_all(&data).unwrap();
    }

    #[test]
    fn symphonia_windows_decode_distributed_segments() {
        let path = std::env::temp_dir().join("blissid_core_window_test.wav");
        write_tone_wav(&path, 120);
        let windows = [(0u64, 5_000u64), (50_000, 5_000), (110_000, 5_000)];
        let (rate, samples) = decode_symphonia_windows(path.to_str().unwrap(), &windows).unwrap();
        assert_eq!(rate, 22_050);
        let segment_len = 5 * 22_050usize;
        assert_eq!(samples.len(), segment_len * windows.len());
        let mean_abs = |slice: &[f32]| -> f32 {
            slice.iter().map(|v| v.abs()).sum::<f32>() / slice.len() as f32
        };
        let first = mean_abs(&samples[..segment_len]);
        let second = mean_abs(&samples[segment_len..segment_len * 2]);
        let third = mean_abs(&samples[segment_len * 2..segment_len * 3]);
        assert!(second > third && third > first, "{first} {second} {third}");
        let features = analyze_audio_file_windows(path.to_str().unwrap(), false, &windows).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(features.len(), 23);
        assert!(features.iter().all(|x| x.is_finite()));
    }
}
