//! Retrograde tablebase generation.
mod generate;

pub use generate::{Codec, Target, generate, generate_five, generate_four, generate_six};
pub use tablebase_probe::{Tablebase, Wdl};
