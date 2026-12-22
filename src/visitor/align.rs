use std::mem::align_of;

use super::{FlatError, FlatLen, FlatVisitor};

/// Visitor that computes the largest alignment used by a `FlatVecSchema` encoding.
///
/// # Safety
///
/// There are no requirements on the `place`s passed in. `AlignOfVisitor` only uses their type
/// information.
pub struct AlignOfVisitor {
    alignment: usize,
}

impl Default for AlignOfVisitor {
    fn default() -> Self {
        Self::new()
    }
}

impl AlignOfVisitor {
    pub fn new() -> Self {
        Self { alignment: 1 }
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    fn include<T>(&mut self) {
        self.alignment = self.alignment.max(align_of::<T>());
    }
}

impl<'buf> FlatVisitor<'buf> for AlignOfVisitor {
    unsafe fn scalar<T: Copy + 'static>(&mut self, _place: *mut T) -> Result<(), FlatError> {
        self.include::<T>();
        Ok(())
    }

    unsafe fn slice<L: FlatLen, T: Copy + 'static>(
        &mut self,
        _place: *mut &'buf [T],
    ) -> Result<(), FlatError> {
        self.include::<L>();
        self.include::<T>();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{MaybeUninit, align_of};

    use crate::visitor::FlatVisitor;

    use super::AlignOfVisitor;

    #[test]
    fn test_slice_alignment_includes_length_and_elements_without_reading_place() {
        // Neither the slice reference nor any elements are initialized.
        let mut bytes = MaybeUninit::<&[u8]>::uninit();
        let mut visitor = AlignOfVisitor::new();
        unsafe { visitor.slice::<u64, u8>(bytes.as_mut_ptr()).unwrap() };
        assert_eq!(visitor.alignment(), align_of::<u64>());

        #[repr(align(64))]
        #[derive(Clone, Copy)]
        struct Aligned;

        let mut elements = MaybeUninit::<&[Aligned]>::uninit();
        let mut visitor = AlignOfVisitor::new();
        unsafe { visitor.slice::<u8, Aligned>(elements.as_mut_ptr()).unwrap() };
        assert_eq!(visitor.alignment(), 64);
    }
}
