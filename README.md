# flatly

Flat, contiguous storage for variable-sized Rust values. `FlatVec` stores records
back-to-back; `FlatColumnVec` stores their fields in separate column buffers.
Schema visitors define the encoding, and decoded references borrow the buffers.

## Development

Install Rust and [just](https://just.systems/) (`cargo install just --locked` or
`brew install just`). Nightly Rust, Miri, and cargo-fuzz are needed for memory
checking and fuzzing; install them with `just setup`. Fuzzing also needs a C++
compiler (Xcode command-line tools on macOS, or Clang/GCC on Linux).

## Fuzz tests

`vectors` compares both vector types against an owned model, exercising growth,
borrowed inputs, alignment, iteration, copying, and resets. `measure` checks
encoded sizes against an independent layout model, including overflow cases.
The shared harness also runs deterministically in `cargo test`.

For continuous fuzzing, run `cargo +nightly fuzz run vectors` or
`cargo +nightly fuzz run measure`; stop with Ctrl-C. See [fuzz/README.md](fuzz/README.md)
for bounds, corpus handling, and crash reproduction.

## Miri tests

Miri checks unsafe-memory behavior that normal tests or ASan may miss, including
uninitialized padding, pointer provenance, and alignment. `just miri` runs the
whole test suite, including the shared fuzz regressions and the Miri-only tests
in `tests/miri.rs`. Those focused tests exercise mixed operations and 256-byte-
aligned zero-sized scalars and slices across allocation growth. Miri runs are
slower; the deterministic fuzz harness uses fewer iterations under Miri.

Equivalent commands:

```sh
MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test
MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test --test miri
```
