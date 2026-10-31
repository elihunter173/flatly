//! Flat, contiguous storage for variable-sized values.
//!
//! This library is primarily intended for those creating bespoke data structures. [`flatly::visitor`]
//! contains a collection of useful tools for creating such data structures that store
//! variable-sized data contiguously. The interface is unsafe, but meant to be easy to understand.
//! Miri is your friend.
//!
//! The other modules in this crate serve primarily as examples of how to effectively use `flatly`
//! when creating your own datastructures:
//! - [`flatly::flatvec`]: Stores data like a `Vec` in a single resizing allocation, but flat.
//! - [`flatly::flatcolumnvec`]: Stores data like `flatvec`, but across multiple parallel resizing
//!   allocations.

mod sealed {
    /// Prevents downstream crates from implementing traits whose implementations should be
    /// controlled by this crate.
    pub trait Sealed {}
}

pub mod flatcolumnvec;
pub mod flatvec;
pub mod visitor;
