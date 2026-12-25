//! Billboard pass — camera-facing instanced quads.
//!
//! Each billboard is a 6-vertex quad (2 triangles) rendered with alpha blending.
//! The rows are GPU-side. The pass draws every kind of icon it is built with
//! ([`IconImage`]) over that kind's own rows: one instanced draw a kind, so
//! its CPU cost follows the kinds of icon, not the icons.

pub mod feature;
pub use feature::BillboardFeature;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Access, Buffer, Io, Opt, Port, PortDecl, Texture, Value};
use helio_core::{
    BufferContract, DescriptorContext, PassContext, PortReads, PrepareContext, RenderPass,
    Result as HelioResult,
};
use helio_frame_api::{color, gbuffer};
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

/// The pass's ports. Each kind of icon adds a port for its own rows, so this
/// is declared over the icons rather than through [`helio_core::graph::ports::Ports`].
#[derive(Clone)]
pub struct BillboardPorts {
    color: Port<Texture>,
    depth: Port<Texture>,
    chains: Opt<Buffer>,
    stages: Opt<Buffer>,
    chain_count: Opt<Value<u32>>,
    mask: Opt<Texture>,
    /// One per distinct rows key, in the order of the icons.
    rows: Vec<(&'static str, Port<Buffer>)>,
}

impl BillboardPorts {
    pub fn declare(io: &mut Io, keys: &[&'static str]) -> Self {
        let color = io.draw("color", color::SCENE_COLOR);
        let depth = io.read_as("depth", gbuffer::DEPTH, Access::DepthAttachment);
        let chains = io.maybe("portal_chains", PORTAL_CHAINS);
        let stages = io.maybe("portal_stages", PORTAL_STAGES);
        let chain_count = io.maybe("portal_chain_count", PORTAL_CHAIN_COUNT);
        let mask = io.maybe("portal_mask", PORTAL_MASK);
        let mut rows: Vec<(&'static str, Port<Buffer>)> = Vec::new();
        for &key in keys {
            if !rows.iter().any(|(k, _)| *k == key) {
                rows.push((key, io.scene(BufferContract::<BillboardRow>::new(key))));
            }
        }
        Self {
            color,
            depth,
            chains,
            stages,
            chain_count,
            mask,
            rows,
        }
    }
}

pub struct BillboardPass {
    decls: Vec<PortDecl>,
    io: BillboardPorts,
    pipeline: wgpu::RenderPipeline,
    portal_pipeline: wgpu::RenderPipeline,
    portal_layout: wgpu::BindGroupLayout,
    portal_group: helio_core::CachedBindGroup,
    bgl_0: wgpu::BindGroupLayout,
    sources: Vec<IconSource>,
    /// Asked every frame: whether the icons draw now (an editor capture hides them).
    visible: fn() -> bool,
}

/// One kind of icon: its image, and the rows it is drawn over.
struct IconSource {
    rows: &'static str,
    port: Port<Buffer>,
    image: wgpu::BindGroup,
    globals: wgpu::Buffer,
    /// The camera, this kind's globals and its rows; made when the rows'
    /// buffer is first seen and again when it is reallocated.
    bindings: Option<wgpu::BindGroup>,
    epoch: Option<u64>,
    instances: u32,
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
    /// Each icon's rows are a scene port of the pass: whoever publishes rows
    /// under a key has them drawn.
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

        let keys: Vec<&'static str> = icons.iter().map(|icon| icon.rows).collect();
        let mut io = Io::default();
        let ports = BillboardPorts::declare(&mut io, &keys);
        let decls = io.into_ports();
        let sources = icons
            .iter()
            .map(|icon| {
                let view = icon_view(device, queue, icon.png);
                let port = ports
                    .rows
                    .iter()
                    .find(|(key, _)| *key == icon.rows)
                    .expect("every icon's rows have a port")
                    .1;
                IconSource {
                    rows: icon.rows,
                    port,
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
            decls,
            io: ports,
            pipeline,
            portal_pipeline,
            portal_layout,
            portal_group: helio_core::CachedBindGroup::new(),
            bgl_0,
            sources,
            visible: || true,
        }
    }

    /// Draw only while `visible` says so, asked every frame.
    pub fn set_visibility(&mut self, visible: fn() -> bool) {
        self.visible = visible;
    }
}

impl RenderPass for BillboardPass {
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn name(&self) -> &'static str {
        "Billboard"
    }

    /// A member while some icon has a live row. Hosts register columns up
    /// front, so a column's presence alone says nothing.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.sources
            .iter()
            .any(|source| scene.holds_rows(source.rows))
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        // A kind with no buffer yet draws nothing.
        for source in &mut self.sources {
            let Some(handle) = ctx.rows(source.port) else {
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

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        // Always returns Some, even with zero instances (execute() then draws
        // nothing) — a pass that conditionally returns None based on per-frame
        // state can never safely participate in subpass-chain fusion, since the
        // executor decides chain membership once via a lock-time probe.
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: ctx.ports.view(self.io.color),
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
                view: ctx.ports.view(self.io.depth),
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
        let count = ctx.try_value(self.io.chain_count).map_or(0, |count| *count);
        let portal_group = match (
            wgpu::BufferSize::new(
                u64::from(count) * size_of::<helio_portal_api::GpuPortalChain>() as u64,
            ),
            ctx.try_buffer(self.io.chains),
            ctx.try_buffer(self.io.stages),
            ctx.try_view(self.io.mask),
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
                                    buffer: &chains,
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
                                resource: wgpu::BindingResource::TextureView(&mask),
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
