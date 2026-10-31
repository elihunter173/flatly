//! [`FlatVec`] is a Vec-like data structure that stores elements in a flat array.
//!
//! This means all variable sized data gets written in a flat buffer.

use std::{
    alloc::{self, Layout},
    marker::PhantomData,
    mem::MaybeUninit,
    ptr::{self, NonNull},
    slice,
};

use crate::visitor::{
    AlignOfVisitor, FlatError, FlatVisitor, MeasureVisitor, ReadVisitor, WriteVisitor,
};

/// Defines how to encode `Value` into a `FlatVec`.
///
/// # Safety
///
/// `visit` must initialize a valid value on a successful read. Successful traversals must use
/// the same sequence of visitor operations and type parameters, independent of the value,
/// lifetime, and visitor implementation. A traversal may terminate early on a visitor error.
pub unsafe trait FlatVecSchema {
    /// The value type, which may borrow from the encoded buffer `'buf`.
    type Value<'buf>;

    /// Visits every field in the encoded representation.
    ///
    /// Implementations may form raw pointers to fields and pass them to the visitor, but must not
    /// dereference `place` themselves.
    ///
    /// # Safety
    ///
    /// `place` must be valid for the concrete [`FlatVisitor`] provided. See the docs there for more
    /// details.
    unsafe fn visit<'buf, V: FlatVisitor<'buf>>(
        place: *mut Self::Value<'buf>,
        v: &mut V,
    ) -> Result<(), FlatError>;
}

/// A Vec-like data structure that stores elements in a flat array.
///
/// `S` is a schema marker implementing [`FlatVecSchema`]. Inputs and decoded
/// elements have type [`S::Value<'buf>`](FlatVecSchema::Value), with decoded
/// references borrowing this vector rather than the original input values.
///
/// Because elements can be variable sized, there is no random access by index.
///
/// # Invariants
///
/// - `count <= len <= capacity`; each tracked element consumes at least one byte.
/// - If `capacity == 0`, `ptr` is dangling. Otherwise, it points to a live allocation.
/// - Bytes `0..len` contain complete encodings of `S`. Field data is initialized,
///   but alignment gaps and padding within scalar or slice elements may not be.
/// - Bytes `len..capacity` are spare storage and may be initialized or uninitialized.
///
/// # Lifetime guarantees
///
/// Decoded values cannot escape the vector:
///
/// ```compile_fail,E0515
/// use flatly::flatvec::{FlatVec, FlatVecSchema};
/// fn escape<'buf, S: FlatVecSchema + 'buf>() -> S::Value<'buf> {
///     let values = FlatVec::<S>::new();
///     values.first().unwrap()
/// }
/// ```
///
/// You cannot invent a 'static:
///
/// ```compile_fail
/// use flatly::flatvec::{FlatVec, FlatVecSchema};
/// fn invent_static<S: FlatVecSchema>(values: &FlatVec<S>) -> S::Value<'static> {
///     values.first().unwrap()
/// }
/// ```
///
/// A decoded value keeps the vector borrowed, preventing mutation:
///
/// ```compile_fail,E0502
/// use flatly::flatvec::{FlatVec, FlatVecSchema};
/// fn mutate<'buf, S: FlatVecSchema>(
///     values: &'buf mut FlatVec<S>, next: S::Value<'_>,
/// ) -> S::Value<'buf> {
///     let first = values.first().unwrap();
///     values.push(next);
///     first
/// }
/// ```
pub struct FlatVec<S: FlatVecSchema> {
    /// Start of the allocation, or [`NonNull::dangling`] when `capacity == 0`.
    ptr: NonNull<u8>,
    /// Number of bytes occupied by encoded elements, including padding.
    len: usize,
    /// Total size of the allocation in bytes.
    capacity: usize,
    /// Number of complete, non-zero-byte element encodings.
    count: usize,
    _marker: PhantomData<S>,
}

impl<S: FlatVecSchema> Default for FlatVec<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: FlatVecSchema> Drop for FlatVec<S> {
    /// Frees the allocation, if there is one.
    fn drop(&mut self) {
        if self.capacity != 0 {
            let layout =
                Layout::from_size_align(self.capacity, Self::alignment()).expect("invalid layout");
            unsafe { alloc::dealloc(self.ptr.as_ptr(), layout) }
        }
    }
}

impl<S: FlatVecSchema> FlatVec<S> {
    /// Creates an empty `FlatVec` without allocating.
    pub fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            capacity: 0,
            count: 0,
            _marker: PhantomData,
        }
    }

    /// Computes the alignment of `S::Value`.
    fn alignment() -> usize {
        let mut visitor = AlignOfVisitor::new();
        let mut place = MaybeUninit::<S::Value<'_>>::uninit();
        // SAFETY: alignment visitor never reads or writes `place`.
        unsafe { S::visit(place.as_mut_ptr(), &mut visitor) }
            .expect("alignment visitor never returns errors");
        visitor.alignment()
    }

    /// Measures the additional bytes needed at the current offset.
    fn measure(&self, v: &S::Value<'_>) -> usize {
        // The allocation base is aligned for every encoded field, so its byte
        // offset gives the same padding as the writer's absolute cursor address.
        let mut measure = MeasureVisitor::from_offset(self.len);
        // SAFETY: `v` is initialized; measurement only reads slice lengths.
        match unsafe { S::visit(ptr::from_ref(v).cast_mut(), &mut measure) } {
            Ok(()) => {}
            Err(FlatError::InsufficientSpace) => panic!("encoded size overflow"),
            Err(FlatError::LenOverflow) => {
                panic!("slice length doesn't fit in its stored length type");
            }
        }
        measure.size()
    }

    /// Returns the encoded region (`0..len`), which may contain uninitialized padding.
    fn as_slice(&self) -> &[MaybeUninit<u8>] {
        if self.capacity == 0 {
            &[]
        } else {
            // SAFETY: the encoded region is within the allocation. MaybeUninit
            // permits both initialized field data and uninitialized padding.
            unsafe { slice::from_raw_parts(self.ptr.as_ptr().cast(), self.len) }
        }
    }

    /// Returns spare storage after the encoded region. A failed write may have
    /// initialized part of this storage; callers must not assume it is initialized.
    fn spare_capacity_mut(&mut self) -> &mut [MaybeUninit<u8>] {
        if self.capacity == 0 {
            &mut []
        } else {
            unsafe {
                let ptr = self.ptr.as_ptr().add(self.len) as *mut MaybeUninit<u8>;
                slice::from_raw_parts_mut(ptr, self.capacity - self.len)
            }
        }
    }

    /// Ensures `required` bytes fit, growing geometrically with a single reallocation even for a
    /// large append.
    ///
    /// # Panics
    ///
    /// Panics if the new layout is invalid or if the allocator returns null.
    fn reserve(&mut self, required: usize) {
        if required <= self.capacity {
            return;
        }
        let new_capacity = self
            .capacity
            .checked_mul(2)
            .unwrap_or(required)
            .max(required)
            .max(8);

        let alignment = Self::alignment();
        let new_layout = Layout::from_size_align(new_capacity, alignment).expect("invalid layout");

        let new_ptr = if self.capacity == 0 {
            unsafe { alloc::alloc(new_layout) }
        } else {
            let old_layout =
                Layout::from_size_align(self.capacity, alignment).expect("invalid layout");
            unsafe { alloc::realloc(self.ptr.as_ptr(), old_layout, new_capacity) }
        };

        self.ptr = NonNull::new(new_ptr).expect("allocation failed");
        self.capacity = new_capacity;
    }

    /// Pushes `v` to the back of the `FlatVec`.
    ///
    /// Borrowed data is copied into the buffer, so its input lifetime is independent
    /// of the vector.
    ///
    /// # Panics
    ///
    /// Panics if growing the buffer fails, or `v`'s [`FlatVecSchema`] encoding fails. Failures
    /// leave the `FlatVec` unchanged. In debug builds, also panics if the schema encodes a value
    /// without consuming any bytes.
    pub fn push(&mut self, mut v: S::Value<'_>) {
        // Check each value against the alignment discovered from the schema.
        if cfg!(debug_assertions) {
            let mut align_visitor = AlignOfVisitor::new();
            unsafe {
                S::visit(&raw mut v, &mut align_visitor)
                    .expect("alignment visitor never returns errors")
            };
            debug_assert!(
                Self::alignment() == align_visitor.alignment(),
                "FlatVec schema alignment changed between traversals"
            );
        }

        let size = self.measure(&v);
        debug_assert!(size != 0, "FlatVec schema encoded no bytes");
        if size == 0 {
            // Zero-byte encodings are not tracked as elements.
            return;
        }
        let new_len = self.len.checked_add(size).expect("encoded size overflow");
        self.reserve(new_len);

        let mut writer = WriteVisitor::from_uninit_bytes(&mut self.spare_capacity_mut()[..size]);
        let start = writer.as_ptr();
        // SAFETY: `v` is initialized and the measured encoding fits in spare
        // storage. The writer copies borrowed data without modifying `v`.
        unsafe { S::visit(&raw mut v, &mut writer) }
            .expect("FlatVec schema write failed after successful measurement");
        let written = writer.as_ptr().addr().get() - start.addr().get();
        assert_eq!(
            written, size,
            "FlatVec schema size changed between measurement and write"
        );
        self.len = new_len;
        // Each counted element consumes at least one byte, so count + 1 is
        // bounded by the validated encoded length.
        self.count += 1;
    }

    /// Returns the first element, or `None` if the `FlatVec` is empty.
    pub fn first(&self) -> Option<S::Value<'_>> {
        self.iter().next()
    }

    /// Returns an iterator over the `FlatVec`.
    ///
    /// The iterator yields all elements in insertion order, with references
    /// borrowing this vector for the lifetime of `iter`.
    pub fn iter(&self) -> FlatVecIter<'_, S> {
        FlatVecIter {
            reader: ReadVisitor::from_uninit_bytes(self.as_slice()),
            remaining: self.count,
            _marker: PhantomData,
        }
    }
}

/// Iterator over the elements of a [`FlatVec`].
///
/// Returned by [`FlatVec::iter`].
pub struct FlatVecIter<'buf, S: FlatVecSchema> {
    /// Cursor over the vector's in-use bytes, positioned at the start of the
    /// next element to decode.
    reader: ReadVisitor<'buf>,
    /// Number of encoded elements not yet yielded.
    remaining: usize,
    _marker: PhantomData<&'buf FlatVec<S>>,
}

impl<'buf, S: FlatVecSchema> Iterator for FlatVecIter<'buf, S> {
    type Item = S::Value<'buf>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let remaining = self.reader.remaining();
        let mut out = MaybeUninit::<S::Value<'_>>::uninit();
        unsafe {
            if S::visit(out.as_mut_ptr(), &mut self.reader).is_err() {
                self.remaining = 0;
                return None;
            }
            debug_assert!(
                self.reader.remaining() < remaining,
                "FlatVec schema decoded no bytes"
            );
            self.remaining -= 1;
            Some(out.assume_init())
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<S: FlatVecSchema> ExactSizeIterator for FlatVecIter<'_, S> {}
impl<S: FlatVecSchema> std::iter::FusedIterator for FlatVecIter<'_, S> {}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(debug_assertions)]
    use std::sync::atomic::{AtomicBool, Ordering};

    ////////////////////////////////
    //   Zero-sized Type Schemas  //
    ////////////////////////////////

    struct UnitSchema;

    unsafe impl FlatVecSchema for UnitSchema {
        type Value<'buf> = ();

        unsafe fn visit<'buf, V: FlatVisitor<'buf>>(
            place: *mut Self::Value<'buf>,
            v: &mut V,
        ) -> Result<(), FlatError> {
            unsafe { v.scalar(place) }
        }
    }

    #[test]
    fn test_empty_encoding_leaves_vector_empty() {
        let mut values = FlatVec::<UnitSchema>::new();
        // TODO: don't use debug_assert! to check we actually encode something. just track it right
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| values.push(())));
        assert_eq!(result.is_err(), cfg!(debug_assertions));
        assert_eq!(values.len, 0);
        assert_eq!(values.first(), None);
    }

    struct UnitSliceSchema;

    unsafe impl FlatVecSchema for UnitSliceSchema {
        type Value<'buf> = &'buf [()];

        unsafe fn visit<'buf, V: FlatVisitor<'buf>>(
            place: *mut Self::Value<'buf>,
            v: &mut V,
        ) -> Result<(), FlatError> {
            unsafe { v.slice::<u8, _>(place) }
        }
    }

    #[test]
    fn test_empty_and_zero_sized_slices_with_length_prefix_are_supported() {
        let mut values = FlatVec::<UnitSliceSchema>::new();
        values.push(&[]);
        values.push(&[(); 3]);
        let lengths: Vec<_> = values.iter().map(|value| value.len()).collect();
        assert_eq!(lengths, [0, 3]);
    }

    #[test]
    fn test_invalid_first_append_does_not_allocate() {
        let mut values = FlatVec::<UnitSliceSchema>::new();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            values.push(&[(); 256]);
        }));
        assert!(result.is_err());
        assert_eq!(values.capacity, 0);
        assert_eq!(values.len, 0);
        assert_eq!(values.first(), None);
        values.push(&[(); 3]);
        assert_eq!(values.first().unwrap().len(), 3);
    }

    ////////////////////////////////
    //  Fixed-sized Type Schemas  //
    ////////////////////////////////

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Point {
        val: f64,
        ts: u64,
    }

    struct PointSchema;

    unsafe impl FlatVecSchema for PointSchema {
        type Value<'buf> = Point;

        unsafe fn visit<'buf, V: FlatVisitor<'buf>>(
            place: *mut Self::Value<'buf>,
            v: &mut V,
        ) -> Result<(), FlatError> {
            unsafe {
                v.scalar(&raw mut (*place).val)?;
                v.scalar(&raw mut (*place).ts)?;
            }
            Ok(())
        }
    }

    #[test]
    fn test_empty_iterator() {
        let vec = FlatVec::<PointSchema>::new();
        let collected: Vec<Point> = vec.iter().collect();
        assert_eq!(collected.len(), 0);
    }

    #[test]
    fn test_push_and_first() {
        let mut vec = FlatVec::<PointSchema>::new();
        let point = Point { val: 3.5, ts: 255 };
        vec.push(point);
        let retrieved = vec.first().unwrap();
        assert_eq!(retrieved, point);
    }

    #[test]
    fn test_iterator() {
        let mut flatvec = FlatVec::<PointSchema>::new();
        let points = vec![
            Point { val: 1.0, ts: 100 },
            Point { val: 2.0, ts: 200 },
            Point { val: 3.0, ts: 300 },
        ];

        for point in &points {
            flatvec.push(*point);
        }

        let collected: Vec<Point> = flatvec.iter().collect();
        assert_eq!(collected, points);
    }

    /////////////////////////////////
    // Variable-sized Type Schemas //
    /////////////////////////////////

    #[derive(Debug, PartialEq, Clone)]
    struct Tag<'buf> {
        val: &'buf str,
        ts: f64,
    }

    struct TagSchema;

    unsafe impl FlatVecSchema for TagSchema {
        type Value<'buf> = Tag<'buf>;

        unsafe fn visit<'buf, V: FlatVisitor<'buf>>(
            place: *mut Self::Value<'buf>,
            v: &mut V,
        ) -> Result<(), FlatError> {
            unsafe {
                let val = (&raw mut (*place).val).cast::<&'buf [u8]>();
                v.slice::<u16, _>(val)?;
                v.scalar(&raw mut (*place).ts)?;
            }
            Ok(())
        }
    }

    #[test]
    fn test_tag_with_string() {
        let mut flatvec = FlatVec::<TagSchema>::new();
        let tags = vec![
            Tag {
                val: "hello",
                ts: 10.0,
            },
            Tag {
                val: "world",
                ts: 20.0,
            },
            Tag {
                val: "rust!",
                ts: 30.0,
            },
        ];

        for tag in &tags {
            flatvec.push(tag.clone());
        }

        let collected: Vec<_> = flatvec.iter().collect();
        assert_eq!(collected, tags);
    }

    #[test]
    fn test_exact_size_iterator_with_variable_sized_elements_and_growth() {
        let inputs = [
            String::new(),
            "short".to_owned(),
            "x".repeat(1024),
            "last".to_owned(),
        ];
        let mut values = FlatVec::<TagSchema>::new();
        assert_eq!(values.iter().len(), 0);
        assert_eq!(values.iter().size_hint(), (0, Some(0)));
        for (i, input) in inputs.iter().enumerate() {
            values.push(Tag {
                val: input,
                ts: i as f64,
            });
            assert_eq!(values.iter().len(), i + 1);
        }

        let mut iter = values.iter();
        for (i, input) in inputs.iter().enumerate() {
            let remaining = inputs.len() - i;
            assert_eq!(iter.len(), remaining);
            assert_eq!(iter.size_hint(), (remaining, Some(remaining)));
            assert_eq!(
                iter.next(),
                Some(Tag {
                    val: input,
                    ts: i as f64
                })
            );
        }
        assert_eq!(iter.len(), 0);
        assert_eq!(iter.size_hint(), (0, Some(0)));
        assert_eq!(iter.next(), None);
        assert_eq!(iter.next(), None);
        assert_eq!(values.iter().len(), inputs.len());

        let mut skipped = values.iter();
        assert_eq!(skipped.nth(1).unwrap().val, inputs[1]);
        assert_eq!(skipped.len(), 2);
        assert_eq!(skipped.size_hint(), (2, Some(2)));
        assert_eq!(skipped.nth(10), None);
        assert_eq!(skipped.len(), 0);
        assert_eq!(skipped.size_hint(), (0, Some(0)));
    }

    #[test]
    fn test_failied_pushes_dont_block_future_pushes() {
        let mut values = FlatVec::<TagSchema>::new();
        values.push(Tag {
            val: "abc",
            ts: 1.0,
        });

        let large = "x".repeat(32_768);
        values.push(Tag {
            val: &large,
            ts: 2.0,
        });
        assert_eq!(
            values.iter().collect::<Vec<_>>(),
            [
                Tag {
                    val: "abc",
                    ts: 1.0,
                },
                Tag {
                    val: &large,
                    ts: 2.0,
                },
            ]
        );

        let too_long = "x".repeat(65_536);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            values.push(Tag {
                val: &too_long,
                ts: 999.0,
            });
        }));
        assert!(result.is_err());
        assert_eq!(values.iter().len(), 2);

        values.push(Tag {
            val: "last",
            ts: 3.0,
        });
        assert_eq!(
            values.iter().collect::<Vec<_>>(),
            [
                Tag {
                    val: "abc",
                    ts: 1.0,
                },
                Tag {
                    val: &large,
                    ts: 2.0,
                },
                Tag {
                    val: "last",
                    ts: 3.0,
                },
            ]
        );
    }

    #[test]
    fn test_tag_copies_borrowed_input() {
        let input = "x".repeat(1024);
        let mut flatvec = FlatVec::<TagSchema>::new();
        flatvec.push(Tag {
            val: &input,
            ts: 1.0,
        });
        let first = flatvec.first().unwrap();
        assert_eq!(first.val, input);
        assert_ne!(first.val.as_ptr(), input.as_ptr());
    }

    #[test]
    fn test_tag_read_push_read_with_short_lived_inputs() {
        let mut flatvec = FlatVec::<TagSchema>::new();
        {
            let input = String::from("hello");
            flatvec.push(Tag {
                val: &input,
                ts: 1.0,
            });
        }
        assert_eq!(flatvec.first().unwrap().val, "hello");

        // Both the input borrow and the previous buffer borrows have ended.
        // Force growth, then borrow the vector again with a fresh value lifetime.
        let capacity = flatvec.capacity;
        {
            let input = "x".repeat(capacity + 1);
            flatvec.push(Tag {
                val: &input,
                ts: 2.0,
            });
        }
        assert!(flatvec.capacity > capacity);
        let collected: Vec<_> = flatvec.iter().collect();
        assert_eq!(collected.len(), 2);
        assert_eq!(collected[0].val, "hello");
        assert_eq!(collected[1].val, "x".repeat(capacity + 1));
    }

    ////////////////////////////////
    //       Nested Schemas       //
    ////////////////////////////////

    #[derive(Debug, PartialEq, Clone)]
    struct Series<'buf> {
        name: Tag<'buf>,
        points: &'buf [Point],
        flag: u8,
    }

    struct SeriesSchema;

    unsafe impl FlatVecSchema for SeriesSchema {
        type Value<'buf> = Series<'buf>;

        unsafe fn visit<'buf, V: FlatVisitor<'buf>>(
            place: *mut Self::Value<'buf>,
            v: &mut V,
        ) -> Result<(), FlatError> {
            unsafe {
                TagSchema::visit(&raw mut (*place).name, v)?;
                v.slice::<u16, _>(&raw mut (*place).points)?;
                v.scalar(&raw mut (*place).flag)?;
            }
            Ok(())
        }
    }

    #[test]
    fn test_series_with_slices() {
        let pts = [Point { val: 1.0, ts: 1 }, Point { val: 2.0, ts: 2 }];
        let series = vec![
            Series {
                name: Tag { val: "a", ts: 0.5 },
                points: &pts,
                flag: 1,
            },
            Series {
                name: Tag { val: "", ts: 1.5 },
                points: &[],
                flag: 2,
            },
            Series {
                name: Tag {
                    val: "a much longer name to force growth",
                    ts: 2.5,
                },
                points: &pts[1..],
                flag: 3,
            },
        ];

        let mut flatvec = FlatVec::<SeriesSchema>::new();
        for s in &series {
            flatvec.push(s.clone());
        }

        let collected: Vec<_> = flatvec.iter().collect();
        assert_eq!(collected, series);
    }

    ////////////////////////////////
    //   Funny Alignment Schemas  //
    ////////////////////////////////

    #[repr(align(64))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Overaligned(u64);

    struct OveralignedSliceSchema;

    unsafe impl FlatVecSchema for OveralignedSliceSchema {
        type Value<'buf> = &'buf [Overaligned];

        unsafe fn visit<'buf, V: FlatVisitor<'buf>>(
            place: *mut Self::Value<'buf>,
            v: &mut V,
        ) -> Result<(), FlatError> {
            unsafe { v.slice::<u8, _>(place) }
        }
    }

    #[test]
    fn test_overaligned_slices_including_empty_survive_growth() {
        let mut values = FlatVec::<OveralignedSliceSchema>::new();
        assert_eq!(FlatVec::<OveralignedSliceSchema>::alignment(), 64);
        values.push(&[]);
        let initial_capacity = values.capacity;
        for i in 0..20 {
            values.push(&[Overaligned(i)]);
        }
        assert!(values.capacity > initial_capacity);
        assert_eq!(values.ptr.as_ptr().addr() % 64, 0);

        let mut iter = values.iter();
        let empty = iter.next().unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.as_ptr().addr() % 64, 0);
        for i in 0..20 {
            let slice = iter.next().unwrap();
            assert_eq!(slice, &[Overaligned(i)]);
            assert_eq!(slice.as_ptr().addr() % 64, 0);
        }
        assert_eq!(iter.next(), None);
    }

    #[cfg(debug_assertions)]
    static INCLUDE_ALIGNED: AtomicBool = AtomicBool::new(false);

    #[cfg(debug_assertions)]
    struct ChangingSchema;

    #[cfg(debug_assertions)]
    unsafe impl FlatVecSchema for ChangingSchema {
        type Value<'buf> = (u8, Overaligned);

        unsafe fn visit<'buf, V: FlatVisitor<'buf>>(
            place: *mut Self::Value<'buf>,
            v: &mut V,
        ) -> Result<(), FlatError> {
            unsafe {
                v.scalar(&raw mut (*place).0)?;
                if INCLUDE_ALIGNED.swap(true, Ordering::Relaxed) {
                    v.scalar(&raw mut (*place).1)?;
                }
            }
            Ok(())
        }
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "FlatVec schema alignment changed between traversals")]
    fn test_changed_schema_alignment_debug_assert() {
        INCLUDE_ALIGNED.store(false, Ordering::Relaxed);
        let mut values = FlatVec::<ChangingSchema>::new();
        values.push((0, Overaligned(0)));
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Padded {
        prefix: u8,
        value: u64,
    }

    struct PaddedSchema;

    unsafe impl FlatVecSchema for PaddedSchema {
        type Value<'buf> = (Padded, &'buf [Padded], u8);

        unsafe fn visit<'buf, V: FlatVisitor<'buf>>(
            place: *mut Self::Value<'buf>,
            v: &mut V,
        ) -> Result<(), FlatError> {
            unsafe {
                v.scalar(&raw mut (*place).0)?;
                v.slice::<u16, _>(&raw mut (*place).1)?;
                v.scalar(&raw mut (*place).2)?;
            }
            Ok(())
        }
    }

    #[test]
    fn test_uninitialized_padding_survives_growth_and_typed_reads() {
        assert!(size_of::<Padded>() > size_of::<u8>() + size_of::<u64>());
        let mut flatvec = FlatVec::<PaddedSchema>::new();
        for i in 0..20 {
            let scalar = Padded {
                prefix: i,
                value: u64::from(i) * 10,
            };
            let items = [
                scalar,
                Padded {
                    prefix: i + 1,
                    value: u64::from(i) * 10 + 1,
                },
            ];
            flatvec.push((scalar, &items, i));
        }

        // This type assertion guards the buffer boundary: exposing &[u8] here
        // would wrongly promise initialized alignment and struct padding.
        let encoded: &[MaybeUninit<u8>] = flatvec.as_slice();
        assert_eq!(encoded.len(), flatvec.len);

        let (scalar, items, suffix) = flatvec.first().unwrap();
        assert_eq!(
            scalar,
            Padded {
                prefix: 0,
                value: 0
            }
        );
        assert_eq!(items.len(), 2);
        assert_eq!(suffix, 0);
        let mut count = 0;
        for (i, (scalar, items, suffix)) in flatvec.iter().enumerate() {
            assert_eq!(
                scalar,
                Padded {
                    prefix: i as u8,
                    value: i as u64 * 10
                }
            );
            assert_eq!(
                items,
                &[
                    scalar,
                    Padded {
                        prefix: i as u8 + 1,
                        value: i as u64 * 10 + 1
                    }
                ]
            );
            assert_eq!(suffix, i as u8);
            count += 1;
        }
        assert_eq!(count, 20);
    }
}
