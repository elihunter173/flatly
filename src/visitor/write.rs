use std::{marker::PhantomData, mem::MaybeUninit, ptr::NonNull};

use super::{FlatError, FlatLen, FlatVisitor};

/// Visitor that reads values from the provided `place`s and writes them to the output buffer
/// provided at construction.
///
/// # Safety
///
/// For all methods, `place` MUST:
///
/// - Be valid for reads and correctly aligned.
/// - Contain an initialized, valid value. Padding may be uninitialized.
/// - Not overlap the output buffer. The elements of a slice must also not overlap it.
///
/// `place` may come from a shared reference.
pub struct WriteVisitor<'out> {
    start: NonNull<u8>,
    end: NonNull<u8>,
    _lifetime: PhantomData<&'out mut [MaybeUninit<u8>]>,
}

impl<'out> WriteVisitor<'out> {
    pub fn from_uninit_bytes(bytes: &'out mut [MaybeUninit<u8>]) -> Self {
        let range = bytes.as_mut_ptr_range();
        Self {
            start: NonNull::new(range.start.cast()).unwrap(),
            end: NonNull::new(range.end.cast()).unwrap(),
            _lifetime: PhantomData,
        }
    }

    pub fn as_ptr(&self) -> NonNull<u8> {
        self.start
    }

    fn take_array<T>(&mut self, len: usize) -> Result<NonNull<T>, FlatError> {
        let size = size_of::<T>()
            .checked_mul(len)
            .ok_or(FlatError::InsufficientSpace)?;
        let pad = self.start.align_offset(align_of::<T>());
        let remaining = self.end.addr().get() - self.start.addr().get();
        let needed = pad.checked_add(size).ok_or(FlatError::InsufficientSpace)?;
        if needed > remaining {
            return Err(FlatError::InsufficientSpace);
        }
        unsafe {
            let ptr = self.start.add(pad);
            self.start = ptr.add(size);
            Ok(ptr.cast())
        }
    }
}

// The writer copies borrowed data out, so it doesn't care what lifetime the borrows have.
impl<'buf> FlatVisitor<'buf> for WriteVisitor<'_> {
    unsafe fn scalar<T: Copy + 'static>(&mut self, place: *mut T) -> Result<(), FlatError> {
        unsafe {
            let v = place.read();
            self.take_array::<T>(1)?.write(v);
        }
        Ok(())
    }

    unsafe fn slice<L: FlatLen, T: Copy + 'static>(
        &mut self,
        place: *mut &'buf [T],
    ) -> Result<(), FlatError> {
        unsafe {
            let src = place.read();
            let mut stored = L::from_usize(src.len()).ok_or(FlatError::LenOverflow)?;
            self.scalar(&raw mut stored)?;
            let dst = self.take_array::<T>(src.len())?;
            dst.as_ptr()
                .copy_from_nonoverlapping(src.as_ptr(), src.len());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::mem::MaybeUninit;

    use crate::visitor::{FlatError, FlatVisitor, ReadVisitor};

    use super::WriteVisitor;

    #[test]
    fn test_len_overflow() {
        let mut long = [0u8; 300].as_slice();
        let mut buf = [MaybeUninit::<u8>::uninit(); 512];
        let mut writer = WriteVisitor::from_uninit_bytes(&mut buf);

        let result = unsafe { writer.slice::<u8, u8>(&raw mut long) };
        assert_eq!(result, Err(FlatError::LenOverflow));

        let result = unsafe { writer.slice::<u16, u8>(&raw mut long) };
        assert_eq!(result, Ok(()));

        let mut reader = ReadVisitor::from_uninit_bytes(&buf);
        let mut out = MaybeUninit::<&[u8]>::uninit();
        unsafe {
            reader.slice::<u16, u8>(out.as_mut_ptr()).unwrap();
            assert_eq!(out.assume_init(), long);
        }
    }
}
