#![no_std]

extern crate alloc;

#[cfg(feature = "aarch64")]
pub mod aarch64;
#[cfg(feature = "x86")]
pub mod x86;
