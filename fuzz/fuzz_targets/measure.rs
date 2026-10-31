#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    flatly_fuzz::measure(data);
});
