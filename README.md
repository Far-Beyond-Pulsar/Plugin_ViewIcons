# Viewport icons (`pulsar.view_icons`)

The editor viewport's camera-facing icons, for any kind. A plugin registers an image and the key of the icon rows it
publishes (`engine_backend`'s `ViewIconImageRegistration`); the icon pass (`feature/`, moved here from the lights
plugin) draws each registered image over its own rows, one instanced draw per kind. The row format is the api crate's
(`api/`, `view_icons_api::BillboardRow`). A kind publishes rows only in the editor's renderer (its `ObjectJoinContext`),
and registers a `ViewIconRegistration` so clicking picks the icon.

Users: lights (the bulb), audio (three speakers). Graph node: `helio.pass.billboard` (Overlay phase, order 50).

Not yet: hiding icons in screenshots, an icon visibility toggle, mipmaps for the icon images.
