// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Decodes a file of XMA packets (2048 bytes each) to a 16-bit WAV, for checking the decoder.
//! Usage: decode <packets file> <channels> <sample rate> <out.wav>
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("packets");
    let channels: u32 = args[2].parse().expect("channels");
    let rate: u32 = args[3].parse().expect("rate");
    let mut decoder = frey_xma::Decoder::new(channels, rate).expect("decoder");
    let mut samples: Vec<i16> = Vec::new();
    for (index, packet) in data.chunks_exact(frey_xma::PACKET_BYTES).enumerate() {
        match decoder.decode(packet) {
            Ok(out) => samples.extend(out.iter().map(|v| (v.clamp(-1.0, 1.0) * 32767.0) as i16)),
            Err(code) => eprintln!("packet {index}: error {code}"),
        }
    }
    let bytes = samples.len() as u32 * 2;
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&(channels as u16).to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * channels * 2).to_le_bytes());
    wav.extend_from_slice(&((channels * 2) as u16).to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&bytes.to_le_bytes());
    for s in samples {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(&args[4], wav).expect("wav");
    println!("{} frames", (bytes / 2) / channels);
}
