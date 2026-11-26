//! Viewport icons: camera-facing sprites a kind shows for its objects in the
//! editor's viewport (a light's bulb, a sound source's speaker).
//!
//! A kind publishes [`BillboardRow`]s under a buffer key of its own and names
//! that key with the image to draw them with (an [`IconImage`], registered by
//! its plugin root through the engine). The icon pass draws every registered
//! image over its own rows, so kinds never share a buffer or an image.

/// The authoritative row of one icon.
///
/// The packed layout is intentional: the shader reads the three fields as one
/// 48-byte instance record.
#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct BillboardRow {
    /// Where the billboard is, in the frame's space, as every position in a
    /// pass row: metres from the frame's world origin
    /// (`Renderer::world_origin`). W is the owner's coordinate-space slot,
    /// numerically encoded. Zero is the default world.
    pub world_pos: [f32; 4],
    /// xy: bounds the source image fits inside, preserving its aspect ratio;
    /// z > 0.5: multiply size by view depth; w: reserved.
    pub scale_flags: [f32; 4],
    pub color: [f32; 4],
}

// SAFETY: a `#[repr(C)]` bytemuck `Pod` row: no padding bytes, any bit
// pattern valid. Lets an engine's SceneDB component embed it.
unsafe impl pulsar_scenedb::Pod for BillboardRow {}

/// The icon rows a standalone host authors, and the lights' icons.
pub const BILLBOARD_INSTANCES: helio_core::BufferContract<BillboardRow> =
    helio_core::BufferContract::new("billboard_instances");

/// One kind of icon: the buffer its rows are published under and the image
/// each of them is drawn with.
#[derive(Clone, Copy, Debug)]
pub struct IconImage {
    /// The key of a buffer of [`BillboardRow`]s.
    pub rows: &'static str,
    /// A PNG. The row's colour multiplies it.
    pub png: &'static [u8],
}

/// An editor icon's size: its larger side in world units per unit of view
/// depth, so it keeps its size on screen.
pub const ICON_SCREEN_SIZE: f32 = 0.04;
