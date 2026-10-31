# Fuzz testing

Install cargo-fuzz (requires a C++ compiler), then run with nightly Rust:

```sh
cargo install cargo-fuzz --locked
cargo +nightly fuzz run vectors -- -max_len=1536 -max_total_time=60
cargo +nightly fuzz run measure -- -max_len=24 -max_total_time=60
```

Omit `-max_total_time` for continuous fuzzing. Both targets use libFuzzer's default
AddressSanitizer instrumentation. Corpus, artifacts, coverage, and fuzz build
products are ignored; the fuzz package has its own lockfile and dependencies.

## Targets

- **vectors** compares `FlatVec` and `FlatColumnVec` with an owned `Vec` model.
  Operations append temporary borrowed inputs, verify full contents, inspect
  exact iterator lengths/size hints, skip elements, re-encode decoded borrows,
  and drop/reset buffers. Schemas cover mixed scalar alignment, padded and
  64-byte-aligned scalars and slice elements, empty slices, zero-sized slice
  elements, unused columns, and zero-column rows. Inputs are freed before reads
  to expose accidentally retained borrows to ASan/Miri.
- **measure** compares `MeasureVisitor` with an independent `u128` layout model,
  including unaligned offsets and offsets near `usize::MAX`. It also checks slice
  lengths on either side of a `u8` length prefix's limit.

The harnesses are bounded: at most 64 vector operations per input, byte payloads
at most 4096 bytes, and at most 16 over-aligned slice elements per row. Longer
inputs are truncated. Fuzz bytes describe valid values, **not arbitrary encoded
buffers**: reading unchecked bytes would violate the unsafe reader contract and
produce meaningless UB reports.

## Deterministic tests and Miri

The same harness code is exercised without fuzz dependencies by:

```sh
cargo test --test fuzz_regressions
cargo miri test --test fuzz_regressions
```

These run boundary cases and reproducible operation sequences. Miri uses fewer
iterations while retaining boundary coverage; it checks uninitialized padding
and provenance in addition to what ASan detects.

## Reproducing failures

libFuzzer prints the failing artifact path. Replay it with:

```sh
cargo +nightly fuzz run vectors fuzz/artifacts/vectors/crash-<hash>
# Or use `measure` and its artifact directory for measurement failures.
```

Minimize a reproducer with `cargo +nightly fuzz tmin vectors <artifact>`, then add
it as a deterministic regression in `tests/fuzz_regressions.rs`.
