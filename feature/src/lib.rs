//! Billboard pass — camera-facing instanced quads.
//!
//! Each billboard is a 6-vertex quad (2 triangles) rendered with alpha blending.
//! The rows are GPU-side. The pass draws every kind of icon it is built with
//! ([`IconImage`]) over that kind's own rows: one instanced draw a kind, so
//! its CPU cost follows the kinds of icon, not the icons.

pub mod feature;
pub use feature::BillboardFeature;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ResourceBuilder;
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_portal_api::{PORTAL_CHAINS, PORTAL_CHAIN_COUNT, PORTAL_MASK, PORTAL_STAGES};

#[cfg(feature = "host-rows")]
pub mod host_rows;
pub use view_icons_api::{BillboardRow, IconImage, BILLBOARD_INSTANCES};

const MAX_BILLBOARDS: u32 = 65536;

/// Per-billboard instance data uploaded to the GPU.
/// Compatibility name for the pass's SceneDB-owned instance record.
pub type BillboardInstance = BillboardRow;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BillboardGlobals {
    instance_count: u32,
    _pad: [u32; 3],
}

pub struct BillboardPass {
    pipeline: wgpu::RenderPipeline,
    portal_pipeline: wgpu::RenderPipeline,
    portal_layout: wgpu::BindGroupLayout,
    portal_group: helio_core::CachedBindGroup,
    bgl_0: wgpu::BindGroupLayout,
    sources: Vec<IconSource>,
    /// The sources' buffer keys, for the graph's declaration.
    row_keys: &'static [&'static str],
    occluded_by_geometry: bool,
    /// Asked every frame: whether the icons draw now (an editor capture hides them).
    visible: fn() -> bool,
}

/// One kind of icon: its image, and the rows it is drawn over.
struct IconSource {
    rows: &'static str,
    image: wgpu::BindGroup,
    globals: wgpu::Buffer,
    /// The camera, this kind's globals and its rows; made when the rows'
    /// buffer is first seen and again when it is reallocated.
    bindings: Option<wgpu::BindGroup>,
    epoch: Option<u64>,
    instances: u32,
}

/// `keys` as a `'static` list, shared by every pass with the same keys, so a
/// rebuilt pipeline allocates nothing new.
fn interned(keys: Vec<&'static str>) -> &'static [&'static str] {
    static LISTS: std::sync::Mutex<Vec<&'static [&'static str]>> =
        std::sync::Mutex::new(Vec::new());
    let mut lists = LISTS.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(list) = lists.iter().find(|list| ***list == *keys) {
        return list;
    }
    let list: &'static [&'static str] = Box::leak(keys.into_boxed_slice());
    lists.push(list);
    list
}

/// The image `png` decodes to, as a texture view; one white texel if it does
/// not decode.
fn icon_view(device: &wgpu::Device, queue: &wgpu::Queue, png: &[u8]) -> wgpu::TextureView {
    let rgba = match image::load_from_memory(png) {
        Ok(image) => image.into_rgba8(),
        Err(error) => {
            log::warn!("a viewport icon's image does not decode: {error}");
            image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4]))
        }
    };
    let (width, height) = rgba.dimensions();
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Billboard Icon"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    helio_core::upload::write_texture(
        queue,
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba.as_raw(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        size,
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

impl BillboardPass {
    /// Create the billboard pass.
    ///
    /// - `camera_buf`    — camera uniform (must match `Camera` struct in billboard.wgsl)
    /// - `target_format` — colour attachment format (e.g. `Rgba16Float`)
    /// - `icons`         — the kinds of icon to draw
    ///
    /// The pass resolves each icon's rows by key every frame
    /// (`ctx.scene_buffers`, see `prepare()`); there is no setter for a SceneDB
    /// handle: whoever publishes rows under a key has them drawn.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera_buf: &wgpu::Buffer,
        target_format: wgpu::TextureFormat,
        icons: &[IconImage],
    ) -> Self {
        let shader = helio_core::shader::module_with(
            device,
            "Billboard Shader",
            helio_core::include_wgsl!("../shaders/billboard.wgsl"),
            &[helio_portal_api::PORTAL_CHAIN_SNIPPET],
        );

        // ── Group 0: camera (b0) + globals (b1) ──────────────────────────────
        let bgl_0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Billboard BGL0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        // ── Group 1: sprite_tex (b0) + sprite_sampler (b1) ───────────────────
        let bgl_1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Billboard BGL1"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Billboard Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let portal_storage = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let portal_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Billboard Portal Layout"),
            entries: &[
                portal_storage(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                portal_storage(1, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        // ── Render pipeline ───────────────────────────────────────────────────
        let make_pipeline = |label, vertex, fragment, portal| {
            let layouts = [Some(&bgl_0), Some(&bgl_1), Some(&portal_layout)];
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &layouts[..if portal { 3 } else { 2 }],
                immediate_size: 0,
            });
            helio_core::shader::create_render_pipeline(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vertex),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(fragment),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target_format,
                            blend: Some(wgpu::BlendState {
                                color: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::SrcAlpha,
                                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                    operation: wgpu::BlendOperation::Add,
                                },
                                alpha: wgpu::BlendComponent::OVER,
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None, // billboards are always camera-facing
                        ..Default::default()
                    },
                    // Depth read-only: billboards depth-test against scene geometry but don't write depth.
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(helio_core::depth::NEARER_EQUAL),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let pipeline = make_pipeline("Billboard Pipeline", "vs_main", "fs_main", false);
        let portal_pipeline =
            make_pipeline("Billboard Portal Pipeline", "vs_portal", "fs_portal", true);

        let sources = icons
            .iter()
            .map(|icon| {
                let view = icon_view(device, queue, icon.png);
                IconSource {
                    rows: icon.rows,
                    image: device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("Billboard Icon Image"),
                        layout: &bgl_1,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&sampler),
                            },
                        ],
                    }),
                    globals: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("Billboard Globals"),
                        size: std::mem::size_of::<BillboardGlobals>() as u64,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                    bindings: None,
                    epoch: None,
                    instances: 0,
                }
            })
            .collect();
        let _ = camera_buf;

        Self {
            pipeline,
            portal_pipeline,
            portal_layout,
            portal_group: helio_core::CachedBindGroup::new(),
            bgl_0,
            sources,
            row_keys: interned(icons.iter().map(|icon| icon.rows).collect()),
            occluded_by_geometry: true,
            visible: || true,
        }
    }

    /// Draw only while `visible` says so, asked every frame.
    pub fn set_visibility(&mut self, visible: fn() -> bool) {
        self.visible = visible;
    }

    pub fn set_occluded_by_geometry(&mut self, value: bool) {
        self.occluded_by_geometry = value;
    }
}

impl RenderPass for BillboardPass {
    fn scene_buffers(&self) -> &'static [&'static str] {
        self.row_keys
    }

    fn name(&self) -> &'static str {
        "Billboard"
    }

    /// A member while some icon has a live row. Hosts register columns up
    /// front, so a column's presence alone says nothing.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.row_keys.iter().any(|rows| scene.holds_rows(rows))
    }

    fn reads(&self) -> &'static [&'static str] {
        &[
            helio_frame_api::color::SCENE_COLOR,
            helio_frame_api::depth::FULL_RES_DEPTH,
            "billboards",
            helio_frame_api::gbuffer::DEPTH,
        ]
    }

    fn writes(&self) -> &'static [&'static str] {
        // Draws (LoadOp::Load) directly onto pre_aa when occluded_by_geometry —
        // see render_pass_descriptor() below. Declaring this lets the render
        // graph see the real dependency for subpass fusion.
        &[helio_frame_api::color::SCENE_COLOR]
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read(helio_frame_api::color::SCENE_COLOR);
        builder.read(helio_frame_api::depth::FULL_RES_DEPTH);
        builder.read("billboards");
        builder.read_optional(PORTAL_CHAINS);
        builder.read_optional(PORTAL_STAGES);
        builder.read_optional(PORTAL_MASK);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        // Resolve each icon's rows by key every frame: no renderer method, no
        // stored SceneDB handle. A kind with no buffer yet draws nothing.
        for source in &mut self.sources {
            let Some(handle) = ctx
                .scene_buffers
                .get(helio_core::BufferKey::of(source.rows))
            else {
                source.instances = 0;
                continue;
            };
            // Capacity, not a live count: unused rows are zero (a zero-area
            // billboard), so drawing every row needs no per-frame CPU query.
            // Draw only the rows the buffer has; instances past its end would
            // read out of bounds.
            source.instances = match handle.row_capacity() {
                0 => MAX_BILLBOARDS,
                rows => rows.min(MAX_BILLBOARDS),
            };
            if source.epoch != Some(handle.epoch) {
                source.bindings = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Billboard Rows"),
                    layout: &self.bgl_0,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ctx.camera.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: source.globals.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: handle.buffer.as_entire_binding(),
                        },
                    ],
                }));
                source.epoch = Some(handle.epoch);
            }
            let globals = BillboardGlobals {
                instance_count: source.instances,
                _pad: [0; 3],
            };
            ctx.write_buffer(&source.globals, 0, bytemuck::bytes_of(&globals));
        }
        Ok(())
    }

    fn render_pass_descriptor_with_storage<'a>(
        &'a self,
        target: &'a wgpu::TextureView,
        depth: &'a wgpu::TextureView,
        resources: &'a helio_core::ResourceRegistry<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        // Always returns Some, even with zero instances (execute() then draws
        // nothing) — a pass that conditionally returns None based on per-frame
        // state can never safely participate in subpass-chain fusion, since the
        // executor decides chain membership once via a lock-time probe.
        let pre_aa = resources.get(helio_core::ResourceKey::new(
            helio_frame_api::color::SCENE_COLOR,
        ));
        let target_view = if self.occluded_by_geometry {
            pre_aa.unwrap_or(target)
        } else {
            target
        };

        // `pre_aa` is internal-resolution (render-scaled); `target` is full
        // output resolution. Depth must track whichever one color actually
        // resolved to, or wgpu rejects the pass for mismatched attachment
        // extents whenever render_scale < 1.0.
        let depth_view = if self.occluded_by_geometry && pre_aa.is_some() {
            depth
        } else {
            resources
                .get(helio_core::ResourceKey::new(
                    helio_frame_api::depth::FULL_RES_DEPTH,
                ))
                .unwrap_or(depth)
        };
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("Billboard"),
            color_attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !(self.visible)() || self.sources.iter().all(|source| source.instances == 0) {
            return Ok(());
        }
        let count = ctx.registry.get(PORTAL_CHAIN_COUNT).unwrap_or_default();
        let portal_group = match (
            wgpu::BufferSize::new(
                u64::from(count) * size_of::<helio_portal_api::GpuPortalChain>() as u64,
            ),
            ctx.registry.buffer_binding(PORTAL_CHAINS),
            ctx.registry.buffer_binding(PORTAL_STAGES),
            ctx.registry
                .texture_view(helio_core::ResourceKey::new(PORTAL_MASK)),
        ) {
            (Some(size), Some(chains), Some(stages), Some(mask)) => {
                Some(self.portal_group.get_or_create(
                    ctx.device,
                    &wgpu::BindGroupDescriptor {
                        label: Some("Billboard Portals"),
                        layout: &self.portal_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: chains,
                                    offset: 0,
                                    size: Some(size),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: stages.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(mask),
                            },
                        ],
                    },
                ))
            }
            _ => None,
        };
        let mut rp = ctx.render_cmds().unwrap();
        // With portals each row draws once in the open and once through each
        // aperture.
        let occurrences = if let Some(group) = portal_group {
            rp.set_pipeline(&self.portal_pipeline);
            rp.set_bind_group(2, group, &[]);
            count + 1
        } else {
            rp.set_pipeline(&self.pipeline);
            1
        };
        for source in &self.sources {
            let Some(bindings) = source.bindings.as_ref().filter(|_| source.instances > 0) else {
                continue;
            };
            rp.set_bind_group(0, bindings, &[]);
            rp.set_bind_group(1, &source.image, &[]);
            rp.draw(0..6, 0..source.instances * occurrences);
        }
        Ok(())
    }
}
