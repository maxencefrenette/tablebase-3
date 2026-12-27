//! Retrograde tablebase generation.
mod generate;

pub use generate::{generate, generate_five, generate_four};
pub use tablebase_probe::{Tablebase, Wdl};
