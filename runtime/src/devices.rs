use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait};
use cpal::{Device, SupportedStreamConfig};

#[derive(Clone, Copy)]
pub enum Direction {
    Input,
    Output,
}

impl Direction {
    fn label(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Output => "output",
        }
    }

    fn devices(self) -> Result<Vec<Device>> {
        let host = cpal::default_host();
        Ok(match self {
            Self::Input => host.input_devices()?.collect(),
            Self::Output => host.output_devices()?.collect(),
        })
    }

    fn default_device(self) -> Option<Device> {
        let host = cpal::default_host();
        match self {
            Self::Input => host.default_input_device(),
            Self::Output => host.default_output_device(),
        }
    }

    pub fn default_config(self, device: &Device) -> Result<SupportedStreamConfig, cpal::Error> {
        match self {
            Self::Input => device.default_input_config(),
            Self::Output => device.default_output_config(),
        }
    }
}

pub fn name(device: &Device) -> Result<String> {
    Ok(device.description()?.name().to_owned())
}

pub fn list() -> Result<()> {
    for direction in [Direction::Input, Direction::Output] {
        println!("{} devices", direction.label());
        let default = match direction.default_device() {
            Some(device) => Some(device.id()?),
            None => None,
        };
        for device in direction.devices()? {
            let marker = if Some(device.id()?) == default {
                "*"
            } else {
                " "
            };
            let format = match direction.default_config(&device) {
                Ok(config) => format!(
                    "{} Hz, {} ch, {}",
                    config.sample_rate(),
                    config.channels(),
                    config.sample_format()
                ),
                Err(error) => format!("unavailable: {error}"),
            };
            println!("  {marker} {} ({format})", name(&device)?);
        }
    }
    println!("* Windows default");
    Ok(())
}

/// The only real microphone, or the Windows default one when there are several.
///
/// Virtual cables are skipped: with the denoised signal routed back as the Windows default
/// microphone, the program would otherwise capture its own output.
pub fn default_microphone() -> Result<Device> {
    let mut microphones = Vec::new();
    for device in Direction::Input.devices()? {
        if !name(&device)?.contains("VB-Audio") {
            microphones.push(device);
        }
    }
    if microphones.len() > 1 {
        let default = match Direction::Input.default_device() {
            Some(device) => Some(device.id()?),
            None => None,
        };
        for device in &microphones {
            if Some(device.id()?) == default {
                return Ok(device.clone());
            }
        }
        bail!("several microphones and none is the Windows default; choose one with --input");
    }
    microphones.pop().context("no microphone found")
}

/// Finds a device by exact name or unique case-insensitive part of it.
pub fn find(direction: Direction, wanted: &str) -> Result<Device> {
    let label = direction.label();
    let mut matches = Vec::new();
    for device in direction.devices()? {
        let name = name(&device)?;
        if name == wanted {
            return Ok(device);
        }
        if name.to_lowercase().contains(&wanted.to_lowercase()) {
            matches.push((name, device));
        }
    }
    if matches.len() > 1 {
        let names: Vec<_> = matches.iter().map(|(name, _)| name.as_str()).collect();
        bail!(
            "{wanted:?} matches several {label} devices: {}",
            names.join("; ")
        );
    }
    let (_, device) = matches.pop().with_context(|| {
        format!(
            "no active {label} device matches {wanted:?}; `denoise-rt devices` lists the active \
             ones, and one that is missing may be disabled in the Windows sound settings"
        )
    })?;
    Ok(device)
}
