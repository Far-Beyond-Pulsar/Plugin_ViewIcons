//! Viewport icons (`pulsar.view_icons`): the plugin's root crate. It adds the
//! icon pass, built with every image a plugin registered
//! ([`ViewIconImageRegistration`]).

use engine_backend::subsystems::render::RenderFeatureRegistration;
use engine_backend::subsystems::render::helio_renderer::ViewIconImageRegistration;
use helio_pass_billboard::{BillboardFeature, IconImage};

pulsar_plugins::installed!("pulsar-plugin.toml", build);

/// Everything the plugin registers.
pub fn build(p: &mut pulsar_plugins::PluginBuilder) {
    p.add(RenderFeatureRegistration {
        origin: p.origin(),
        features: render_features,
        configure: |config| config,
    });
}

/// The icon pass over the enabled plugins' icons, in a stable order.
fn render_features() -> helio_feature_api::FeatureSet {
    let mut registered: Vec<_> =
        pulsar_plugins::registered::<ViewIconImageRegistration>().collect();
    registered.sort_by_key(|registration| registration.name);
    let icons = registered
        .into_iter()
        .map(|registration| IconImage {
            rows: registration.rows,
            png: registration.png,
        })
        .collect();
    helio_feature_api::FeatureSet::new().with(
        BillboardFeature::new(icons)
            .with_visibility(engine_backend::scene::helio_bridge::editor_icons_visible),
    )
}

#[cfg(feature = "dll")]
plugin_editor_api::export_library_plugin!();

#[cfg(test)]
mod tests {
    use engine_backend::subsystems::render::helio_renderer::render_features;

    #[test]
    fn registers_the_icon_pass() {
        let features = render_features::plugin_features();
        assert!(
            features.ids().contains(&"helio.billboards"),
            "features: {:?}",
            features.ids()
        );
    }

    #[test]
    fn every_registration_resolves_to_the_plugin() {
        let ours: Vec<_> = pulsar_plugins::contributions()
            .into_iter()
            .filter(|summary| summary.origin == pulsar_plugins::origin!())
            .collect();
        assert!(!ours.is_empty());
        for summary in &ours {
            assert_eq!(
                pulsar_plugins::plugin_of(summary.origin).map(|plugin| plugin.id.as_str()),
                Some("pulsar.view_icons"),
                "{summary:?}"
            );
        }
    }
}
