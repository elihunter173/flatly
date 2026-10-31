// Run the exact cargo-fuzz harnesses in normal tests and under Miri without
// pulling libFuzzer or any additional dependencies into the library package.
#[path = "../fuzz/src/lib.rs"]
mod harness;

#[test]
fn empty_and_boundary_inputs() {
    harness::vectors(&[]);
    harness::measure(&[]);
    for selector in 0..18 {
        let mut command = [0u8; 24];
        command[1] = selector;
        command[2] = selector;
        command[3] = selector;
        command[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        let repeats = if cfg!(miri) { 3 } else { 16 };
        harness::vectors(&command.repeat(repeats));
        harness::measure(&command);
    }
}

#[test]
fn deterministic_operation_sequences() {
    let cases = if cfg!(miri) { 4 } else { 64 };
    for seed in 1..=cases {
        let mut state = seed as u64;
        let commands = if cfg!(miri) { 8 } else { 64 };
        let data: Vec<_> = (0..24 * commands)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u8
            })
            .collect();
        harness::vectors(&data);
        for command in data.chunks(24) {
            harness::measure(command);
        }
    }
}

#[test]
fn extreme_measurement_offsets_and_partial_commands() {
    for fill in [0, 1, 127, 254, 255] {
        let data = [fill; 24];
        for len in 0..=data.len() {
            harness::measure(&data[..len]);
        }
        harness::vectors(&data[..1]);
        harness::vectors(&data[..23]);
    }
}
