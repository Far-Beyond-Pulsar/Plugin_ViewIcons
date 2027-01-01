# Viewport icons (`pulsar.view_icons`)

See and click things that have no shape of their own. The editor's viewport shows an icon that faces the camera for lights (a bulb) and sounds (speakers), and clicking an icon picks its object.

## Getting started

1. Open your project in the Pulsar editor.
2. Add a light or an audio component to your level. Its icon appears in the viewport.
3. Click the icon to select the object.

## What you need

- [Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native). The plugin comes with its source (`plugins/vendor/view_icons`), so there is nothing else to download. It is on by default. To turn it off for a project, add `"pulsar.view_icons" = false` under `[plugins]` in the project's `Pulsar.toml`.

## Limits

Not yet possible: hiding icons in screenshots, an icon visibility toggle, mipmaps for the icon images.

## For developers

Pulsar-Native vendors this repository as a git submodule at `plugins/vendor/view_icons`. It builds only inside a Pulsar-Native checkout.

The plugin draws the icons of any kind. A plugin registers an image and the key of the icon rows it
publishes (`engine_backend`'s `ViewIconImageRegistration`); the icon pass (`feature/`, moved here from the lights
plugin) draws each registered image over its own rows, one instanced draw per kind. The row format is the api crate's
(`api/`, `view_icons_api::BillboardRow`). A kind publishes rows only in the editor's renderer (its `ObjectJoinContext`),
and registers a `ViewIconRegistration` so clicking picks the icon.

Users: lights (the bulb), audio (three speakers). Graph node: `helio.pass.billboard` (Overlay phase, order 50).
