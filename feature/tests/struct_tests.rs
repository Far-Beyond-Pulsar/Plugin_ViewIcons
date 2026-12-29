//! Structural layout tests for `BillboardInstance`.
//!
//! These tests document and enforce the memory layout guarantees that the GPU
//! pipeline relies on. `BillboardInstance` is `#[repr(C)]` so field order and
//! offsets are stable across compiler versions.

use helio_pass_billboard::BillboardInstance;
use std::mem::{align_of, offset_of, size_of};

// ── Size ─────────────────────────────────────────────────────────────────────

#[test]
fn size_of_billboard_instance_is_48() {
    // 3 fields, each [f32; 4] = 16 bytes → 3 × 16 = 48 bytes.
    assert_eq!(size_of::<BillboardInstance>(), 48);
}

// ── Alignment ────────────────────────────────────────────────────────────────

#[test]
fn align_of_billboard_instance_is_four() {
    // Contains only f32 fields → alignment is 4 bytes.
    assert_eq!(align_of::<BillboardInstance>(), 4);
}

// ── Field offsets (repr(C) guarantees these) ─────────────────────────────────

#[test]
fn world_pos_is_at_offset_0() {
    assert_eq!(offset_of!(BillboardInstance, world_pos), 0);
}

#[test]
fn scale_flags_is_at_offset_16() {
    // After one [f32; 4] (16 bytes).
    assert_eq!(offset_of!(BillboardInstance, scale_flags), 16);
}

#[test]
fn color_is_at_offset_32() {
    // After two [f32; 4] fields (2 × 16 = 32 bytes).
    assert_eq!(offset_of!(BillboardInstance, color), 32);
}
