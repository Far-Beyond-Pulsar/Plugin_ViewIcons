//! Billboards as a feature: camera-facing sprites over the lit scene, drawn
//! from every kind of icon the host names.

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{FrameNode, Phase};

use crate::{BillboardPass, BillboardPorts, IconImage};

/// Camera-facing sprites ([`crate`]).
pub struct BillboardFeature {
    icons: Vec<IconImage>,
    visible: fn() -> bool,
}

impl BillboardFeature {
    /// Draws each of `icons` over its own rows.
    pub fn new(icons: Vec<IconImage>) -> Self {
        Self {
            icons,
            visible: || true,
        }
    }

    /// Draw only while `visible` says so (an editor capture hides the icons).
    pub fn with_visibility(mut self, visible: fn() -> bool) -> Self {
        self.visible = visible;
        self
    }
}

impl Feature for BillboardFeature {
    fn id(&self) -> &'static str {
        "helio.billboards"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        // The rows are not declared as consumed buffers: their format is this
        // service's own (`view_icons_api`), and the kinds that publish them are
        // its users, which it must not depend on. The pass declares a scene
        // port for each key.
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<BillboardPass>();
        let icons = self.icons.clone();
        let visible = self.visible;
        let keys: Vec<&'static str> = self.icons.iter().map(|icon| icon.rows).collect();
        registrar.node(
            pass_node(
                "billboard",
                "Overlay: Billboards",
                "Passes: Overlays",
                "Camera-facing sprites, depth-tested against the scene.",
                move |build| {
                    let mut pass = BillboardPass::new(
                        build.env.device,
                        build.env.queue,
                        build.env.camera_buffer,
                        build.env.scene_format(),
                        &icons,
                    );
                    pass.set_visibility(visible);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_declare(move |io| {
                BillboardPorts::declare(io, &keys);
            })
            .with_marker_after()
            .drawer(Phase::Overlay, 50),
        );
    }
}
