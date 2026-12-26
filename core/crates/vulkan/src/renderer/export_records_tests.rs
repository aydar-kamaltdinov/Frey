// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use super::*;

const SIGNED: u32 = 1 << 16;
const INTEGER: u32 = 1 << 17;

fn record(address: u32, index: u32, info: u32, n: u32, data: [f32; 4]) -> Vec<u8> {
    let stream = [
        address,
        (TWO_23 + index as f32).to_bits(),
        (TWO_23 + info as f32).to_bits(),
        n,
    ];
    stream
        .into_iter()
        .chain(data.map(f32::to_bits))
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// Every record on its own, in order: (address, bytes)
fn one_by_one(region: &[u8]) -> Vec<(u32, Vec<u8>)> {
    let mut written = Vec::new();
    for record in region.as_chunks::<RECORD_BYTES>().0 {
        if word(record, 0) == 0 {
            continue;
        }
        let info = (f32::from_bits(word(record, 2)) - TWO_23) as u32;
        let data = std::array::from_fn(|k| word(record, DATA_WORD + k));
        let (words, count) = memory_export_words(data, (info >> 8) & 0x3F, info).unwrap();
        let mut bytes: Vec<u8> = words[..count]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        frey_gpu::compressed::swap_endian(&mut bytes, info & 3);
        let address = ((word(record, 0) & BASE_MASK) << 2)
            + element_index(record) as u32 * bytes.len() as u32;
        written.push((address, bytes));
    }
    written
}

fn in_runs(region: &[u8]) -> (usize, Vec<(u32, Vec<u8>)>) {
    let (mut runs, mut written) = (0, Vec::new());
    let mut packed = [0; RUN_BYTES];
    for export in Exports::new(region) {
        let Export::Run(run) = export else {
            panic!("only runs are expected")
        };
        runs += 1;
        let elements = run.pack(&mut packed).chunks_exact(run.element);
        for (element, bytes) in elements.enumerate() {
            written.push((run.address + (element * run.element) as u32, bytes.to_vec()));
        }
    }
    (runs, written)
}

#[test]
fn runs_write_what_the_records_write_one_by_one() {
    let formats = [
        FORMAT_16_16_16_16,
        FORMAT_16_16_16_16_FLOAT,
        FORMAT_32_FLOAT,
        FORMAT_32_32_FLOAT_EXPORT,
        FORMAT_32_32_32_32_FLOAT_EXPORT,
        FORMAT_8_8_8_8,
    ];
    for format in formats {
        for flags in [0, SIGNED, INTEGER, SIGNED | INTEGER] {
            for endian in 0..4 {
                let info = format << 8 | flags | endian;
                let mut region = Vec::new();
                for i in 0..700u32 {
                    let x = i as f32 * 97.3;
                    let data = [x, -x, x / 65535.0, f32::NAN];
                    // Two streams taking turns after element 600, a gap, a record not written
                    let base = if i > 600 && i & 1 == 1 { 0x8000 } else { 0x400 };
                    let index = if i > 300 { i + 5 } else { i };
                    region.extend(record(
                        0x4000_0000 | base,
                        index & !3,
                        info,
                        index & 3,
                        data,
                    ));
                    if i == 100 {
                        region.extend([0; RECORD_BYTES]);
                    }
                }
                let (runs, written) = in_runs(&region);
                assert_eq!(
                    written,
                    one_by_one(&region),
                    "format {format} info {info:X}"
                );
                assert!(runs < 120, "{runs} runs");
            }
        }
    }
}

#[test]
fn unknown_formats_and_negative_indices_are_reported() {
    let mut region = record(0x400, 0, 63 << 8, 0, [0.0; 4]);
    region.extend(record(0x400, 1, 63 << 8, 0, [0.0; 4]));
    let mut negative = record(0x400, 0, FORMAT_32_FLOAT << 8, 0, [0.0; 4]);
    negative[4..8].copy_from_slice(&(TWO_23 - 4.0).to_le_bytes());
    region.extend(negative);
    let found: Vec<_> = Exports::new(&region).collect();
    assert!(matches!(
        found[..],
        [
            Export::UnknownFormat {
                format: 63,
                records: 2
            },
            Export::NegativeAddress
        ]
    ));
}

/// Cost of a record: `cargo test --release -- --ignored --nocapture export_record_cost`
#[test]
#[ignore = "measurement"]
fn export_record_cost() {
    const RECORDS: u32 = 180_224;
    let info = FORMAT_16_16_16_16 << 8 | INTEGER | 1;
    let region: Vec<u8> = (0..RECORDS)
        .flat_map(|i| record(0x4000_0400, i & !3, info, i & 3, [i as f32 % 65536.0; 4]))
        .collect();
    let mut packed = [0; RUN_BYTES];
    let start = std::time::Instant::now();
    for export in Exports::new(&region) {
        if let Export::Run(run) = export {
            std::hint::black_box(run.pack(&mut packed));
        }
    }
    let nanoseconds = start.elapsed().as_nanos() as f64 / f64::from(RECORDS);
    eprintln!("{nanoseconds:.2} ns a record");
}
