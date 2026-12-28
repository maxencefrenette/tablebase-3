//! Each codec owns its reader and optional writer. The archive records the
//! chosen representation so reading does not depend on generation defaults.
pub mod dense;
#[cfg(feature = "encode")]
mod encode;
pub(crate) mod nnue;
pub(crate) mod packets;
#[cfg(feature = "encode")]
pub use encode::{Encoding, ILLEGAL, Policy};

#[cfg(feature = "training")]
pub use nnue::train;
pub use packets::slices;
