//! A billboard's row as a SceneDB component, for standalone hosts (examples, tests):
//! it carries its contract row's exact fields (`same_layout!`), so SceneDB
//! mirrors it into the buffer the passes read. Engines derive the rows from
//! their own components instead. Behind the `host-rows` feature.

use pulsar_scenedb_derive::SceneStore;

/// The authoritative SceneDB record consumed by the billboard pass.
///
/// The packed layout is intentional: the shader reads the three fields as one
/// 48-byte instance record. `World::insert`/`get_mut` update this record and
/// SceneDB owns the deferred GPU upload.
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "billboard_instances")]
pub struct BillboardComponent {
    /// Where the billboard is, in the frame's space, as every position in a
    /// pass row: metres from the frame's world origin
    /// (`Renderer::world_origin`).
    #[gpu]
    pub world_pos: [f32; 4],
    #[gpu]
    pub scale_flags: [f32; 4],
    #[gpu]
    pub color: [f32; 4],
}
// The component is its contract row, field for field: the row is the api's
// type, so the conversions and layout checks are written here rather than by
// `same_layout!` (which must implement a trait on the row's own crate).
const _: () = {
    use crate::BillboardRow;
    use core::mem::{align_of, offset_of, size_of};
    assert!(size_of::<BillboardComponent>() == size_of::<BillboardRow>());
    assert!(align_of::<BillboardComponent>() == align_of::<BillboardRow>());
    assert!(offset_of!(BillboardComponent, world_pos) == offset_of!(BillboardRow, world_pos));
    assert!(offset_of!(BillboardComponent, scale_flags) == offset_of!(BillboardRow, scale_flags));
    assert!(offset_of!(BillboardComponent, color) == offset_of!(BillboardRow, color));
    crate::BILLBOARD_INSTANCES.assert_producer::<BillboardComponent>("billboard_instances");
};

impl From<crate::BillboardRow> for BillboardComponent {
    fn from(row: crate::BillboardRow) -> Self {
        bytemuck::cast(row)
    }
}

impl From<BillboardComponent> for crate::BillboardRow {
    fn from(component: BillboardComponent) -> Self {
        bytemuck::cast(component)
    }
}
