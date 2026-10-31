# Show available commands.
default:
    @just --list

# Install the Rust tools needed for fuzzing, linting, formatting, and Miri.
setup:
    rustup toolchain install nightly --component clippy --component rustfmt --component miri
    cargo install cargo-fuzz --locked

# Unit, integration, deterministic fuzz-regression, and documentation tests.
test:
    cargo test

# Clippy for the library, tests, and fuzz package; warnings are errors.
lint:
    cargo clippy --all-targets -- -D warnings
    cargo clippy --manifest-path fuzz/Cargo.toml --all-targets -- -D warnings

# Format both packages.
fmt:
    cargo fmt
    cargo fmt --manifest-path fuzz/Cargo.toml

# Check formatting without modifying files.
fmt-check:
    cargo fmt --check
    cargo fmt --manifest-path fuzz/Cargo.toml --check

# Fast local checks (Miri and live fuzzing are separate).
check: fmt-check lint test

# Run all tests under Miri, including Miri-only memory regressions.
miri:
    env MIRIFLAGS="${MIRIFLAGS:-} -Zmiri-strict-provenance" cargo +nightly miri test

# Run only the focused Miri memory regressions.
miri-only:
    env MIRIFLAGS="${MIRIFLAGS:-} -Zmiri-strict-provenance" cargo +nightly miri test --test miri

# Run one ASan fuzz target for a bounded number of seconds.
fuzz target="vectors" seconds="60":
    cargo +nightly fuzz run "{{target}}" -- "-max_total_time={{seconds}}"

# Smoke-test both fuzz targets.
fuzz-all seconds="60": (fuzz "vectors" seconds) (fuzz "measure" seconds)
