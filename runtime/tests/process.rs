//! `denoise-rt process` against the contracts in `PLAN.md`.

use std::env;
use std::fs;
use std::io::{Write, stderr};
use std::path::{Path, PathBuf};
use std::process::Command;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};

const HOP: usize = 480;

/// Contract 1: with an identity model the chain returns its input one window overlap later.
#[test]
fn identity_model_delays_input_by_the_window_overlap() {
    assert_identity_after("default", "{}", 480);
    assert_identity_after("overlap_480", r#"{"overlap": 480}"#, 480);
    assert_identity_after("overlap_240", r#"{"overlap": 240}"#, 240);
    assert_identity_after("overlap_120", r#"{"overlap": 120}"#, 120);
}

fn assert_identity_after(case: &str, description: &str, delay: usize) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(case);
    fs::create_dir_all(&dir).unwrap();
    let (input, output) = (dir.join("in.wav"), dir.join("out.wav"));
    let model = dir.join("model.onnx");
    let identity = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/identity.onnx");
    fs::copy(identity, &model).unwrap();
    fs::write(dir.join("model.json"), description).unwrap();
    // Two seconds and a bit, so the last hop is partial.
    let samples = tones_with_noise(96_123);
    write_wav(&input, &samples);

    denoise(&input, &output, &model);

    let mut expected = vec![0.0; delay];
    expected.extend_from_slice(&samples[..samples.len() - delay]);
    let actual = read_wav(&output);
    assert_eq!(actual.len(), expected.len());
    assert_max_error(&actual, &expected, 1e-5);
}

/// Contract 3: the Python streaming reference is reproduced on the exported model.
///
/// `DENOISE_RT_ARTIFACTS` points at another folder with `model.onnx` and `testvec/`.
#[test]
fn golden_vectors_match_python_reference() {
    let artifacts = env::var_os("DENOISE_RT_ARTIFACTS").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../artifacts"),
        PathBuf::from,
    );
    let vectors = artifacts.join("testvec");
    if !vectors.exists() {
        // Written to the stream itself: the test harness hides `eprintln!` of passing tests.
        writeln!(
            stderr(),
            "SKIPPED golden_vectors_match_python_reference: {} does not exist",
            vectors.display()
        )
        .unwrap();
        return;
    }
    let output = Path::new(env!("CARGO_TARGET_TMPDIR")).join("enhanced.wav");

    denoise(
        &vectors.join("noisy.wav"),
        &output,
        &artifacts.join("model.onnx"),
    );

    let actual = read_wav(&output);
    let expected = read_wav(&vectors.join("enhanced_ref.wav"));
    // Contract 3 does not say what becomes of a trailing partial hop.
    assert!(actual.len().abs_diff(expected.len()) < HOP);
    let shared = actual.len().min(expected.len());
    assert_max_error(&actual[..shared], &expected[..shared], 1e-3);
}

fn denoise(input: &Path, output: &Path, model: &Path) {
    let result = Command::new(env!("CARGO_BIN_EXE_denoise-rt"))
        .arg("process")
        .args([input, output])
        .arg("--model")
        .arg(model)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

fn assert_max_error(actual: &[f32], expected: &[f32], limit: f32) {
    let (index, error) = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    assert!(error <= limit, "error {error} at sample {index}");
}

fn tones_with_noise(length: usize) -> Vec<f32> {
    let mut seed = 1u32;
    (0..length)
        .map(|n| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = seed as f32 / u32::MAX as f32 - 0.5;
            let t = n as f32 / 48_000.0;
            0.4 * (t * 1_382.0).sin() + 0.3 * (t * 30_000.0).sin() + 0.2 * noise
        })
        .collect()
}

fn write_wav(path: &Path, samples: &[f32]) {
    let spec = WavSpec {
        channels: 1,
        sample_rate: 48_000,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(path, spec).unwrap();
    for &sample in samples {
        writer.write_sample(sample).unwrap();
    }
    writer.finalize().unwrap();
}

fn read_wav(path: &Path) -> Vec<f32> {
    let mut reader = WavReader::open(path).unwrap();
    match reader.spec().sample_format {
        SampleFormat::Float => reader.samples::<f32>().map(Result::unwrap).collect(),
        SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (reader.spec().bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.unwrap() as f32 * scale)
                .collect()
        }
    }
}
