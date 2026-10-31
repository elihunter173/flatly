//! Bounded differential harnesses shared by cargo-fuzz and normal regression tests.
//!
//! Fuzz bytes describe valid values and operations, not unchecked encoded buffers:
//! arbitrary bytes would violate ReadVisitor's unsafe preconditions.

use flatly::{
    flatcolumnvec::{FlatColumnVec, FlatColumnVecSchema},
    flatvec::{FlatVec, FlatVecSchema},
    visitor::{FlatError, FlatVisitor, MeasureVisitor},
};

const COMMAND_SIZE: usize = 24;
const MAX_COMMANDS: usize = 64;
const BYTE_LENGTHS: [usize; 18] = [
    0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 1024, 4096,
];

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Aligned {
    tag: u8,
    value: u64,
}

#[derive(Debug, PartialEq)]
struct Row<'buf> {
    tag: u8,
    id: u64,
    scalar: Aligned,
    bytes: &'buf [u8],
    words: &'buf [Aligned],
    units: &'buf [()],
    tail: u16,
}

#[derive(Clone, Debug, PartialEq)]
struct OwnedRow {
    tag: u8,
    id: u64,
    scalar: Aligned,
    bytes: Vec<u8>,
    words: Vec<Aligned>,
    units: Vec<()>,
    tail: u16,
}

impl OwnedRow {
    fn from_command(command: &[u8; COMMAND_SIZE]) -> Self {
        let id = u64::from_le_bytes(command[8..16].try_into().unwrap());
        Self {
            tag: command[4],
            id,
            scalar: Aligned {
                tag: command[5],
                value: id.rotate_left(17),
            },
            bytes: (0..BYTE_LENGTHS[command[1] as usize % BYTE_LENGTHS.len()])
                .map(|i| command[4 + i % 20])
                .collect(),
            words: (0..command[2] as usize % 17)
                .map(|i| Aligned {
                    tag: command[6],
                    value: id.wrapping_add(i as u64),
                })
                .collect(),
            units: vec![(); [0, 1, 2, 255, 256, 1024][command[3] as usize % 6]],
            tail: u16::from_le_bytes([command[22], command[23]]),
        }
    }

    fn borrowed(&self) -> Row<'_> {
        Row {
            tag: self.tag,
            id: self.id,
            scalar: self.scalar,
            bytes: &self.bytes,
            words: &self.words,
            units: &self.units,
            tail: self.tail,
        }
    }
}

struct Schema;

// SAFETY: these traversals use only visitor operations, with fixed types and
// column routing, and initialize every field on a successful read.
unsafe impl FlatVecSchema for Schema {
    type Value<'buf> = Row<'buf>;

    unsafe fn visit<'buf, V: FlatVisitor<'buf>>(
        place: *mut Row<'buf>,
        v: &mut V,
    ) -> Result<(), FlatError> {
        unsafe {
            v.scalar(&raw mut (*place).tag)?;
            v.scalar(&raw mut (*place).id)?;
            v.scalar(&raw mut (*place).scalar)?;
            v.slice::<u16, _>(&raw mut (*place).bytes)?;
            v.slice::<u8, _>(&raw mut (*place).words)?;
            v.slice::<u16, _>(&raw mut (*place).units)?;
            v.scalar(&raw mut (*place).tail)
        }
    }
}

unsafe impl FlatColumnVecSchema for Schema {
    type Value<'buf> = Row<'buf>;
    type Columns<T> = [T; 8];

    unsafe fn visit<'buf, V: FlatVisitor<'buf>>(
        place: *mut Row<'buf>,
        v: &mut [V; 8],
    ) -> Result<(), FlatError> {
        unsafe {
            v[0].scalar(&raw mut (*place).tag)?;
            v[1].slice::<u16, _>(&raw mut (*place).bytes)?;
            v[0].scalar(&raw mut (*place).id)?;
            v[2].scalar(&raw mut (*place).scalar)?;
            v[3].slice::<u8, _>(&raw mut (*place).words)?;
            v[4].slice::<u16, _>(&raw mut (*place).units)?;
            v[5].scalar(&raw mut (*place).tail)?;
        }
        // Columns 6 and 7 are unused, exercising empty column handling.
        Ok(())
    }
}

struct EmptySchema;

// SAFETY: () is initialized without any writes. Zero-column rows are supported.
unsafe impl FlatColumnVecSchema for EmptySchema {
    type Value<'buf> = ();
    type Columns<T> = [T; 0];

    unsafe fn visit<'buf, V: FlatVisitor<'buf>>(
        _place: *mut (),
        _v: &mut [V; 0],
    ) -> Result<(), FlatError> {
        Ok(())
    }
}

fn check_row(row: &Row<'_>, expected: &OwnedRow) {
    assert_eq!(row, &expected.borrowed());
    // Empty slices must have aligned pointers too.
    assert_eq!(row.words.as_ptr().addr() % align_of::<Aligned>(), 0);
}

fn check_iter<'buf>(mut iter: impl ExactSizeIterator<Item = Row<'buf>>, expected: &[OwnedRow]) {
    for (i, row) in expected.iter().enumerate() {
        let remaining = expected.len() - i;
        assert_eq!(iter.len(), remaining);
        assert_eq!(iter.size_hint(), (remaining, Some(remaining)));
        check_row(&iter.next().expect("missing row"), row);
    }
    assert_eq!(iter.len(), 0);
    assert_eq!(iter.size_hint(), (0, Some(0)));
    assert_eq!(iter.next(), None);
    assert_eq!(iter.next(), None);
}

fn check_all(flat: &FlatVec<Schema>, columns: &FlatColumnVec<Schema>, expected: &[OwnedRow]) {
    assert_eq!(columns.len(), expected.len());
    assert_eq!(columns.is_empty(), expected.is_empty());
    assert_eq!(flat.iter().len(), expected.len());
    assert_eq!(columns.iter().len(), expected.len());
    match expected.first() {
        Some(first) => {
            check_row(&flat.first().unwrap(), first);
            check_row(&columns.first().unwrap(), first);
        }
        None => {
            assert_eq!(flat.first(), None);
            assert_eq!(columns.first(), None);
        }
    }
    check_iter(flat.iter(), expected);
    check_iter(columns.iter(), expected);
}

/// Exercises appends, input lifetimes, growth, iteration, re-encoding and resets.
/// At most 64 commands are executed; every generated allocation is bounded.
pub fn vectors(data: &[u8]) {
    let mut flat = FlatVec::<Schema>::new();
    let mut columns = FlatColumnVec::<Schema>::new();
    let mut empty = FlatColumnVec::<EmptySchema>::new();
    let mut expected = Vec::<OwnedRow>::new();
    let mut empty_count = 0;

    check_all(&flat, &columns, &expected);
    for chunk in data.chunks(COMMAND_SIZE).take(MAX_COMMANDS) {
        let mut command = [0; COMMAND_SIZE];
        command[..chunk.len()].copy_from_slice(chunk);
        match command[0] % 8 {
            0..=3 => {
                let input = OwnedRow::from_command(&command);
                expected.push(input.clone());
                flat.push(input.borrowed());
                columns.push(input.borrowed());
                // Free input allocations before reading the vectors, so Miri/ASan
                // can detect references accidentally retained instead of copied.
                drop(input);
                assert_eq!(flat.iter().len(), expected.len());
                assert_eq!(columns.iter().len(), expected.len());
            }
            4 => check_all(&flat, &columns, &expected),
            5 => {
                let index = command[1] as usize % (expected.len() + 2);
                let mut flat_iter = flat.iter();
                let mut column_iter = columns.iter();
                match expected.get(index) {
                    Some(row) => {
                        check_row(&flat_iter.nth(index).unwrap(), row);
                        check_row(&column_iter.nth(index).unwrap(), row);
                    }
                    None => {
                        assert_eq!(flat_iter.nth(index), None);
                        assert_eq!(column_iter.nth(index), None);
                    }
                }
                let remaining = expected.len().saturating_sub(index + 1);
                assert_eq!(flat_iter.len(), remaining);
                assert_eq!(column_iter.len(), remaining);
            }
            6 if !expected.is_empty() => {
                // Re-encode decoded borrows into another vector, then clone the
                // source model before mutating either source buffer.
                let row = expected[0].clone();
                flat.push(columns.first().unwrap());
                columns.push(flat.first().unwrap());
                expected.push(row);
            }
            _ => {
                check_all(&flat, &columns, &expected);
                flat = FlatVec::new();
                columns = FlatColumnVec::new();
                expected.clear();
            }
        }
        empty.push(());
        empty_count += 1;
        assert_eq!(empty.iter().len(), empty_count);
    }
    check_all(&flat, &columns, &expected);
    assert_eq!(empty.iter().count(), empty_count);
}

// Independent layout calculation in a wider integer type, so expected overflow
// is not computed by the same checked-usize arithmetic as MeasureVisitor.
fn add<T>(offset: &mut u128, count: usize) {
    *offset =
        offset.next_multiple_of(align_of::<T>() as u128) + size_of::<T>() as u128 * count as u128;
}

fn expected_size(start: usize, row: &OwnedRow) -> Option<usize> {
    let mut end = start as u128;
    add::<u8>(&mut end, 1);
    add::<u64>(&mut end, 1);
    add::<Aligned>(&mut end, 1);
    add::<u16>(&mut end, 1);
    add::<u8>(&mut end, row.bytes.len());
    add::<u8>(&mut end, 1);
    add::<Aligned>(&mut end, row.words.len());
    add::<u16>(&mut end, 1);
    add::<()>(&mut end, row.units.len());
    add::<u16>(&mut end, 1);
    (end <= usize::MAX as u128).then_some((end - start as u128) as usize)
}

/// Compares measurement with an independent layout model, including offsets
/// near usize::MAX and lengths on either side of a u8 prefix's limit.
pub fn measure(data: &[u8]) {
    let mut command = [0; COMMAND_SIZE];
    let len = data.len().min(COMMAND_SIZE);
    command[..len].copy_from_slice(&data[..len]);
    let owned = OwnedRow::from_command(&command);
    let mut row = owned.borrowed();
    let raw = u64::from_le_bytes(command[..8].try_into().unwrap()) as usize;
    for start in [
        0,
        command[0] as usize,
        raw,
        usize::MAX - command[0] as usize,
    ] {
        let mut measure = MeasureVisitor::from_offset(start);
        // SAFETY: row is initialized and matches Schema's fixed traversal.
        let result = unsafe { <Schema as FlatVecSchema>::visit(&raw mut row, &mut measure) };
        match expected_size(start, &owned) {
            Some(expected) => {
                assert_eq!(result, Ok(()));
                assert_eq!(measure.size(), expected);
            }
            None => assert_eq!(result, Err(FlatError::InsufficientSpace)),
        }
        check_row(&row, &owned);
    }

    let mut bytes = owned.bytes.as_slice();
    let mut measure = MeasureVisitor::from_offset(0);
    // SAFETY: bytes is an initialized slice reference.
    let result = unsafe { measure.slice::<u8, _>(&raw mut bytes) };
    if bytes.len() <= u8::MAX as usize {
        assert_eq!(result, Ok(()));
        assert_eq!(measure.size(), 1 + bytes.len());
    } else {
        assert_eq!(result, Err(FlatError::LenOverflow));
        assert_eq!(measure.size(), 0);
    }
}
