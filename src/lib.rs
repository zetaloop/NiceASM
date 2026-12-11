#![no_std]

extern crate alloc;

#[cfg(any(feature = "aarch64", feature = "x86"))]
mod label;
mod runs;
pub use runs::Runs;

#[cfg(feature = "aarch64")]
pub mod aarch64;
#[cfg(feature = "x86")]
pub mod x86;
