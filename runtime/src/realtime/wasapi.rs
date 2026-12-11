//! Event-driven WASAPI shared-mode streams at the shortest period the device offers.
//!
//! cpal opens shared streams at the default 10 ms period and keeps their whole 22 ms buffer
//! full, so the streams are opened here; cpal still lists the devices and their formats.

use std::cell::Cell;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{self, Sender};
use std::thread::{self, JoinHandle};
use std::{ptr, slice};

use anyhow::{Result, anyhow, ensure};
use cpal::traits::DeviceTrait;
use windows::Win32::Foundation::{HANDLE, WAIT_FAILED};
use windows::Win32::Media::Audio::{
    AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY, AUDCLNT_SHAREMODE_SHARED,
    AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
    AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY, AUDCLNT_STREAMOPTIONS_NONE, AUDCLNT_STREAMOPTIONS_RAW,
    AudioCategory_Other, AudioClientProperties, IAudioCaptureClient, IAudioClient, IAudioClient3,
    IAudioClock, IAudioRenderClient, IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator,
    WAVEFORMATEX, WAVEFORMATEXTENSIBLE, WAVEFORMATEXTENSIBLE_0,
};
use windows::Win32::Media::KernelStreaming::WAVE_FORMAT_EXTENSIBLE;
use windows::Win32::Media::Multimedia::KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
use windows::Win32::System::Com::{
    CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
    CoUninitialize,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::HSTRING;

/// Playback kept queued in the device buffer: one period the engine is about to take and one
/// spare, so a refill may come a whole period late.
const PLAYBACK_PERIODS: u32 = 2;
/// Wake-up bound for a device that stops signalling, so that a stop request is still seen.
const IDLE_WAIT_MS: u32 = 100;
const SAMPLE_BYTES: u16 = size_of::<f32>() as u16;

/// What an audio thread reports after it has started.
pub enum Fault {
    /// The capture device dropped audio.
    Gap,
    /// The thread runs without real-time priority.
    NotRealTime(String),
    /// The stream has ended.
    Failed(anyhow::Error),
}

/// A running stream; dropping it stops the device and joins its thread.
pub struct Stream {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    period_seconds: f64,
}

impl Stream {
    pub fn period_ms(&self) -> f64 {
        self.period_seconds * 1e3
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        if let Some(thread) = self.thread.take() {
            // A panic in the audio thread has already been printed.
            let _ = thread.join();
        }
    }
}

/// Starts capturing. `on_audio` receives interleaved samples and the time, in nanoseconds of
/// the performance counter, at which the first of them was recorded.
pub fn capture(
    device: &cpal::Device,
    mut on_audio: impl FnMut(&[f32], usize, i64) + Send + 'static,
    on_fault: impl FnMut(Fault) + Send + 'static,
) -> Result<Stream> {
    spawn(
        "capture",
        device,
        false,
        on_fault,
        move |client, on_fault, go| {
            let service: IAudioCaptureClient = unsafe { client.audio.GetService()? };
            client.run(go, || {
                client.read_packets(&service, &mut on_audio, on_fault)
            })
        },
    )
}

/// Starts playing. `on_audio` fills interleaved samples and receives the time, in nanoseconds
/// of the performance counter, at which the device clock says the first of them plays.
pub fn playback(
    device: &cpal::Device,
    mut on_audio: impl FnMut(&mut [f32], usize, i64) + Send + 'static,
    on_fault: impl FnMut(Fault) + Send + 'static,
) -> Result<Stream> {
    // Raw streams skip the device's effects, and some drivers take shorter periods from them.
    spawn("playback", device, true, on_fault, move |client, _, go| {
        let service: IAudioRenderClient = unsafe { client.audio.GetService()? };
        let clock = PlaybackClock::new(client)?;
        let mut written = 0;
        let mut refill = || client.refill(&service, &clock, &mut written, &mut on_audio);
        refill()?;
        client.run(go, refill)
    })
}

/// Runs `body` with an open client on a new real-time thread and waits until it has started.
fn spawn<F>(
    name: &str,
    device: &cpal::Device,
    raw: bool,
    mut on_fault: F,
    mut body: impl FnMut(&Client, &mut F, &Started) -> Result<()> + Send + 'static,
) -> Result<Stream>
where
    F: FnMut(Fault) + Send + 'static,
{
    let id = HSTRING::from(device.id()?.id());
    let stop = Arc::new(AtomicBool::new(false));
    let (sender, started) = mpsc::channel();
    let go = Started {
        sender,
        running: Cell::new(false),
        stop: stop.clone(),
    };
    let thread = thread::Builder::new().name(name.into()).spawn(move || {
        // SAFETY: balanced by the CoUninitialize below, after every COM object is dropped.
        let com = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        let outcome = Client::open(&id, raw).and_then(|client| {
            if let Err(error) = audio_thread_priority::promote_current_thread_to_real_time(
                client.period,
                client.rate,
            ) {
                on_fault(Fault::NotRealTime(error.to_string()));
            }
            body(&client, &mut on_fault, &go)
        });
        match outcome {
            Err(error) if go.running.get() => on_fault(Fault::Failed(error)),
            // `spawn` waits for this message until the stream runs.
            Err(error) => drop(go.sender.send(Err(error))),
            Ok(()) => {}
        }
        if com.is_ok() {
            unsafe { CoUninitialize() };
        }
    })?;
    let mut stream = Stream {
        stop,
        thread: Some(thread),
        period_seconds: 0.0,
    };
    stream.period_seconds = started
        .recv()
        .map_err(|_| anyhow!("the audio thread stopped while opening the device"))??;
    Ok(stream)
}

/// The audio thread's side of `Stream`: receives its stop request, reports its period.
struct Started {
    sender: Sender<Result<f64>>,
    running: Cell<bool>,
    stop: Arc<AtomicBool>,
}

struct PlaybackClock {
    clock: IAudioClock,
    /// Units of the clock's position per second.
    frequency: f64,
    /// Constant while the stream exists, and each query waits for the audio service's process.
    latency_ns: i64,
}

impl PlaybackClock {
    fn new(client: &Client) -> Result<Self> {
        unsafe {
            let clock: IAudioClock = client.audio.GetService()?;
            Ok(Self {
                frequency: clock.GetFrequency()? as f64,
                latency_ns: client.audio.GetStreamLatency()? * 100,
                clock,
            })
        }
    }

    /// When frame `frame` of the stream is heard, in nanoseconds of the performance counter.
    fn heard_ns(&self, frame: u64, rate: u32) -> Result<i64> {
        let (mut position, mut now) = (0, 0);
        unsafe { self.clock.GetPosition(&mut position, Some(&mut now))? };
        let ahead = frame as f64 / rate as f64 - position as f64 / self.frequency;
        Ok(now as i64 * 100 + (ahead * 1e9) as i64 + self.latency_ns)
    }
}

struct Client {
    audio: IAudioClient,
    ready: OwnedHandle,
    rate: u32,
    channels: usize,
    /// Frames the engine moves at a time.
    period: u32,
    /// Frames a playback stream keeps queued in the device buffer.
    fill: u32,
}

impl Client {
    fn open(id: &HSTRING, raw: bool) -> Result<Self> {
        // SAFETY: plain COM calls on a thread that has initialised COM; the mix format pointer is
        // read once and freed.
        unsafe {
            let devices: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
            let device = devices.GetDevice(id)?;
            let probe: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
            let mix = probe.GetMixFormat()?;
            let format = float_format(mix);
            CoTaskMemFree(Some(mix.cast()));
            let (audio, period) = open_shortest_period(&device, &format, raw)
                .or_else(|_| open_shortest_period(&device, &format, false))
                .or_else(|_| open_default_period(&device, &format))?;
            let ready = CreateEventW(None, false, false, None)?;
            let ready = OwnedHandle::from_raw_handle(ready.0);
            audio.SetEventHandle(HANDLE(ready.as_raw_handle()))?;
            let fill = audio.GetBufferSize()?.min(PLAYBACK_PERIODS * period);
            Ok(Self {
                audio,
                ready,
                rate: format.Format.nSamplesPerSec,
                channels: format.Format.nChannels as usize,
                period,
                fill,
            })
        }
    }

    /// Starts the device and calls `service` at every device period until asked to stop.
    fn run(&self, go: &Started, mut service: impl FnMut() -> Result<()>) -> Result<()> {
        unsafe { self.audio.Start()? };
        go.sender.send(Ok(self.period as f64 / self.rate as f64))?;
        go.running.set(true);
        while !go.stop.load(Relaxed) {
            let wait =
                unsafe { WaitForSingleObject(HANDLE(self.ready.as_raw_handle()), IDLE_WAIT_MS) };
            if wait == WAIT_FAILED {
                return Err(windows::core::Error::from_thread().into());
            }
            service()?;
        }
        unsafe { self.audio.Stop()? };
        Ok(())
    }

    fn read_packets(
        &self,
        service: &IAudioCaptureClient,
        on_audio: &mut impl FnMut(&[f32], usize, i64),
        on_fault: &mut impl FnMut(Fault),
    ) -> Result<()> {
        // SAFETY: `data` holds `frames` frames of the float format the client was opened with
        // until ReleaseBuffer.
        unsafe {
            while service.GetNextPacketSize()? > 0 {
                let mut data = ptr::null_mut();
                let (mut frames, mut flags) = (0, 0);
                let (mut position, mut recorded) = (0, 0);
                service.GetBuffer(
                    &mut data,
                    &mut frames,
                    &mut flags,
                    Some(&mut position),
                    Some(&mut recorded),
                )?;
                if frames == 0 {
                    break;
                }
                // The flag is undefined on the first packet.
                let gap = flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY.0 as u32 != 0;
                if gap && position != 0 {
                    on_fault(Fault::Gap);
                }
                let samples = slice::from_raw_parts(data.cast(), frames as usize * self.channels);
                on_audio(samples, self.channels, recorded as i64 * 100);
                service.ReleaseBuffer(frames)?;
            }
        }
        Ok(())
    }

    fn refill(
        &self,
        service: &IAudioRenderClient,
        clock: &PlaybackClock,
        written: &mut u64,
        on_audio: &mut impl FnMut(&mut [f32], usize, i64),
    ) -> Result<()> {
        // SAFETY: GetBuffer hands out room for `frames` frames of the float format the client
        // was opened with until ReleaseBuffer.
        unsafe {
            let padding = self.audio.GetCurrentPadding()?;
            let frames = self.fill.saturating_sub(padding);
            if frames == 0 {
                return Ok(());
            }
            let heard = clock.heard_ns(*written, self.rate)?;
            let data = service.GetBuffer(frames)?;
            let samples = slice::from_raw_parts_mut(data.cast(), frames as usize * self.channels);
            on_audio(samples, self.channels, heard);
            service.ReleaseBuffer(frames, 0)?;
            *written += frames as u64;
        }
        Ok(())
    }
}

unsafe fn open_shortest_period(
    device: &IMMDevice,
    format: &WAVEFORMATEXTENSIBLE,
    raw: bool,
) -> Result<(IAudioClient, u32)> {
    unsafe {
        let client: IAudioClient3 = device.Activate(CLSCTX_ALL, None)?;
        // The shortest period depends on these, so they come first.
        client.SetClientProperties(&AudioClientProperties {
            cbSize: size_of::<AudioClientProperties>() as u32,
            bIsOffload: false.into(),
            eCategory: AudioCategory_Other,
            Options: if raw {
                AUDCLNT_STREAMOPTIONS_RAW
            } else {
                AUDCLNT_STREAMOPTIONS_NONE
            },
        })?;
        let (mut default, mut step, mut shortest, mut longest) = (0, 0, 0, 0);
        client.GetSharedModeEnginePeriod(
            &format.Format,
            &mut default,
            &mut step,
            &mut shortest,
            &mut longest,
        )?;
        client.InitializeSharedAudioStream(
            AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
            shortest,
            &format.Format,
            None,
        )?;
        Ok((client.into(), shortest))
    }
}

unsafe fn open_default_period(
    device: &IMMDevice,
    format: &WAVEFORMATEXTENSIBLE,
) -> Result<(IAudioClient, u32)> {
    unsafe {
        let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
        client.Initialize(
            AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_EVENTCALLBACK
                | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
            0,
            0,
            &format.Format,
            None,
        )?;
        let mut period = 0;
        client.GetDevicePeriod(Some(&mut period), None)?;
        ensure!(period > 0, "the device reports no period");
        let rate = format.Format.nSamplesPerSec as u64;
        Ok((client, (period as u64 * rate).div_ceil(10_000_000) as u32))
    }
}

/// The engine's mix format with 32-bit float samples, which is what it normally is already.
unsafe fn float_format(mix: *const WAVEFORMATEX) -> WAVEFORMATEXTENSIBLE {
    let basic = unsafe { *mix };
    let extensible = basic.wFormatTag as u32 == WAVE_FORMAT_EXTENSIBLE;
    let channel_mask = if extensible {
        unsafe { (*mix.cast::<WAVEFORMATEXTENSIBLE>()).dwChannelMask }
    } else {
        0
    };
    let block = basic.nChannels * SAMPLE_BYTES;
    WAVEFORMATEXTENSIBLE {
        Format: WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_EXTENSIBLE as u16,
            nChannels: basic.nChannels,
            nSamplesPerSec: basic.nSamplesPerSec,
            nAvgBytesPerSec: basic.nSamplesPerSec * block as u32,
            nBlockAlign: block,
            wBitsPerSample: SAMPLE_BYTES * 8,
            cbSize: (size_of::<WAVEFORMATEXTENSIBLE>() - size_of::<WAVEFORMATEX>()) as u16,
        },
        Samples: WAVEFORMATEXTENSIBLE_0 {
            wValidBitsPerSample: SAMPLE_BYTES * 8,
        },
        dwChannelMask: channel_mask,
        SubFormat: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
    }
}
