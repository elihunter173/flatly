//! Focused unsafe-memory regressions, enabled by `cargo miri test`.
#![cfg(miri)]

#[path = "../fuzz/src/lib.rs"]
mod harness;

use flatly::{
    flatcolumnvec::{FlatColumnVec, FlatColumnVecSchema},
    flatvec::{FlatVec, FlatVecSchema},
    visitor::{FlatError, FlatVisitor},
};

#[test]
fn mixed_operations_preserve_borrows_and_alignment() {
    let mut commands = Vec::new();
    for i in 0..12u8 {
        let mut command = [i; 24];
        command[0] = 0; // Append.
        command[1] = i + 6; // 15 through 4096-byte payloads.
        commands.extend(command);
        harness::measure(&command);
    }
    for operation in [4, 5, 6, 4, 7, 0, 4] {
        let mut command = [0; 24];
        command[0] = operation; // Verify, skip, copy, reset, and append again.
        commands.extend(command);
    }
    harness::vectors(&commands);
}

#[repr(align(256))]
#[derive(Clone, Copy, Debug, PartialEq)]
struct AlignedUnit;

struct Schema;

// SAFETY: both traversals initialize all fields using fixed visitor operations.
unsafe impl FlatVecSchema for Schema {
    type Value<'buf> = (AlignedUnit, &'buf [AlignedUnit]);

    unsafe fn visit<'buf, V: FlatVisitor<'buf>>(
        place: *mut Self::Value<'buf>,
        visitor: &mut V,
    ) -> Result<(), FlatError> {
        unsafe {
            visitor.scalar(&raw mut (*place).0)?;
            visitor.slice::<u16, _>(&raw mut (*place).1)
        }
    }
}

unsafe impl FlatColumnVecSchema for Schema {
    type Value<'buf> = (AlignedUnit, &'buf [AlignedUnit]);
    type Columns<T> = [T; 3];

    unsafe fn visit<'buf, V: FlatVisitor<'buf>>(
        place: *mut Self::Value<'buf>,
        visitors: &mut [V; 3],
    ) -> Result<(), FlatError> {
        unsafe {
            visitors[0].scalar(&raw mut (*place).0)?;
            visitors[1].slice::<u16, _>(&raw mut (*place).1)
        }
        // The scalar column is zero-byte but over-aligned; column 2 is unused.
    }
}

#[test]
fn over_aligned_zero_sized_values_survive_growth() {
    let mut flat = FlatVec::<Schema>::new();
    let mut columns = FlatColumnVec::<Schema>::new();
    let lengths = [0, 1, 2, 255, 256, 1024];
    for len in lengths {
        let input = vec![AlignedUnit; len];
        flat.push((AlignedUnit, &input));
        columns.push((AlignedUnit, &input));
        // Drop the borrowed input before decoding the copied representation.
    }
    fn check<'buf>(
        iter: impl ExactSizeIterator<Item = (AlignedUnit, &'buf [AlignedUnit])>,
        lengths: &[usize],
    ) {
        assert_eq!(iter.len(), lengths.len());
        let decoded: Vec<_> = iter.collect();
        assert_eq!(decoded.len(), lengths.len());
        for ((unit, slice), &len) in decoded.into_iter().zip(lengths) {
            assert_eq!(unit, AlignedUnit);
            assert_eq!(slice.len(), len);
            assert!(slice.as_ptr().is_aligned());
        }
    }
    check(flat.iter(), &lengths);
    check(columns.iter(), &lengths);
}
