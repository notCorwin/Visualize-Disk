//! Metal-backed tree map rasterization into a texture shared with egui.

use crate::render::{BACKGROUND, HEIGHT_TILE_SIDE, MetalRaster, RasterPatch, RasterPixels};
use eframe::egui::{TextureId, epaint::mutex::RwLock};
use eframe::egui_wgpu::{self, RenderState, wgpu};
use std::sync::Arc;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const WORKGROUP_SIDE: u32 = 8;
const UNIFORM_WORDS: usize = 22;

pub struct MapTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    id: TextureId,
    egui_renderer: Arc<RwLock<egui_wgpu::Renderer>>,
}

impl MapTexture {
    pub fn id(&self) -> TextureId {
        self.id
    }
}

impl Drop for MapTexture {
    fn drop(&mut self) {
        self.egui_renderer.write().free_texture(&self.id);
    }
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    egui_renderer: Arc<RwLock<egui_wgpu::Renderer>>,
    rasterizer: Rasterizer,
}

impl Renderer {
    pub fn new(render_state: &RenderState) -> Self {
        Self {
            device: render_state.device.clone(),
            queue: render_state.queue.clone(),
            egui_renderer: Arc::clone(&render_state.renderer),
            rasterizer: Rasterizer::new(&render_state.device),
        }
    }

    pub fn create_texture(&self, size: [usize; 2]) -> MapTexture {
        let texture = create_texture(&self.device, size);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let id = self.egui_renderer.write().register_native_texture(
            &self.device,
            &view,
            wgpu::FilterMode::Nearest,
        );
        MapTexture {
            texture,
            view,
            id,
            egui_renderer: Arc::clone(&self.egui_renderer),
        }
    }

    pub fn resize_texture(&self, target: &mut MapTexture, size: [usize; 2]) {
        if target.texture.size() == extent(size) {
            return;
        }
        let texture = create_texture(&self.device, size);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.egui_renderer
            .write()
            .update_egui_texture_from_wgpu_texture(
                &self.device,
                &view,
                wgpu::FilterMode::Nearest,
                target.id,
            );
        target.texture = texture;
        target.view = view;
    }

    pub fn draw(&mut self, target: &MapTexture, patch: &RasterPatch) {
        self.rasterizer.draw(
            &self.device,
            &self.queue,
            &target.texture,
            &target.view,
            patch,
        );
    }
}

fn create_texture(device: &wgpu::Device, size: [usize; 2]) -> wgpu::Texture {
    let mut usage = wgpu::TextureUsages::TEXTURE_BINDING
        | wgpu::TextureUsages::STORAGE_BINDING
        | wgpu::TextureUsages::COPY_DST;
    if cfg!(test) {
        usage |= wgpu::TextureUsages::COPY_SRC;
    }
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("disk-map"),
        size: extent(size),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage,
        view_formats: &[],
    })
}

fn extent([width, height]: [usize; 2]) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: width as u32,
        height: height as u32,
        depth_or_array_layers: 1,
    }
}

struct Rasterizer {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    height_pipeline: wgpu::ComputePipeline,
    height_layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    primitives: StorageBuffer,
    paint_tile_offsets: StorageBuffer,
    primitive_indices: StorageBuffer,
    elevations: StorageBuffer,
    platforms: StorageBuffer,
    tile_offsets: StorageBuffer,
    platform_indices: StorageBuffer,
    mask: StorageBuffer,
    padded_mask: Vec<u8>,
}

impl Rasterizer {
    fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("disk-map lighting"),
            source: wgpu::ShaderSource::Wgsl(include_str!("treemap.wgsl").into()),
        });
        let constants = [("tile_side", HEIGHT_TILE_SIDE as f64)];
        let compilation_options = wgpu::PipelineCompilationOptions {
            constants: &constants,
            ..Default::default()
        };
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("disk-map lighting"),
            layout: None,
            module: &shader,
            entry_point: Some("paint"),
            compilation_options: compilation_options.clone(),
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        let height_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("disk-map height field"),
            layout: None,
            module: &shader,
            entry_point: Some("build_heights"),
            compilation_options,
            cache: None,
        });
        let height_layout = height_pipeline.get_bind_group_layout(0);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("disk-map lighting parameters"),
            size: size_of::<[u32; UNIFORM_WORDS]>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            layout,
            height_pipeline,
            height_layout,
            params,
            primitives: StorageBuffer::new("disk-map base primitives"),
            paint_tile_offsets: StorageBuffer::new("disk-map paint tile offsets"),
            primitive_indices: StorageBuffer::new("disk-map primitive indices"),
            elevations: StorageBuffer::new("disk-map heights"),
            platforms: StorageBuffer::new("disk-map platforms"),
            tile_offsets: StorageBuffer::new("disk-map platform tile offsets"),
            platform_indices: StorageBuffer::new("disk-map platform indices"),
            mask: StorageBuffer::new("disk-map lighting mask"),
            padded_mask: Vec::new(),
        }
    }

    fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        view: &wgpu::TextureView,
        patch: &RasterPatch,
    ) {
        let input = match &patch.pixels {
            RasterPixels::Metal(input) => input,
            RasterPixels::Cpu(image) => {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: patch.origin[0] as u32,
                            y: patch.origin[1] as u32,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    image.as_raw(),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(patch.size[0] as u32 * 4),
                        rows_per_image: None,
                    },
                    extent(patch.size),
                );
                return;
            }
        };

        queue.write_buffer(
            &self.params,
            0,
            bytemuck::cast_slice(&uniforms(patch, input)),
        );
        let primitives =
            self.primitives
                .upload(device, queue, bytemuck::cast_slice(&input.base.primitives));
        let paint_tile_offsets = self.paint_tile_offsets.upload(
            device,
            queue,
            bytemuck::cast_slice(&input.base.tile_offsets),
        );
        let primitive_indices = self.primitive_indices.upload(
            device,
            queue,
            bytemuck::cast_slice(&input.base.primitive_indices),
        );
        let elevations = self
            .elevations
            .ensure(device, input.grid.size.iter().product::<usize>() * 4);
        let platforms = self.platforms.upload(
            device,
            queue,
            bytemuck::cast_slice(&input.geometry.platforms),
        );
        let tile_offsets = self.tile_offsets.upload(
            device,
            queue,
            bytemuck::cast_slice(&input.geometry.tile_offsets),
        );
        let platform_indices = self.platform_indices.upload(
            device,
            queue,
            bytemuck::cast_slice(&input.geometry.platform_indices),
        );
        let height_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("disk-map height field inputs"),
            layout: &self.height_layout,
            entries: &[
                buffer_entry(0, &self.params),
                buffer_entry(2, elevations),
                buffer_entry(5, platforms),
                buffer_entry(6, tile_offsets),
                buffer_entry(7, platform_indices),
            ],
        });
        let mask_bytes = if input.mask.len().is_multiple_of(4) {
            &input.mask
        } else {
            self.padded_mask.clear();
            self.padded_mask.extend_from_slice(&input.mask);
            self.padded_mask
                .resize(input.mask.len().next_multiple_of(4), 0);
            &self.padded_mask
        };
        let mask = self.mask.upload(device, queue, mask_bytes);

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("disk-map lighting inputs"),
            layout: &self.layout,
            entries: &[
                buffer_entry(0, &self.params),
                buffer_entry(1, primitives),
                buffer_entry(2, elevations),
                buffer_entry(3, mask),
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                buffer_entry(8, paint_tile_offsets),
                buffer_entry(9, primitive_indices),
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("disk-map lighting"),
        });
        if !input.mask.is_empty() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("disk-map height field"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.height_pipeline);
            pass.set_bind_group(0, &height_bind_group, &[]);
            pass.dispatch_workgroups(
                (input.grid.size[0] as u32).div_ceil(WORKGROUP_SIDE),
                (input.grid.size[1] as u32).div_ceil(WORKGROUP_SIDE),
                1,
            );
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("disk-map lighting"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                (patch.size[0] as u32).div_ceil(WORKGROUP_SIDE),
                (patch.size[1] as u32).div_ceil(WORKGROUP_SIDE),
                1,
            );
        }
        // Each patch has distinct staging writes, ordered before its compute pass.
        queue.submit([encoder.finish()]);
    }
}

fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn uniforms(patch: &RasterPatch, input: &MetalRaster) -> [u32; UNIFORM_WORDS] {
    let fields = [
        patch.origin,
        patch.size,
        input.grid.size,
        input.grid.offset,
        input.grid.full_size,
    ];
    let floats = [
        input.grid.origin,
        input.grid.inv_step,
        input.world_origin,
        input.world_pixel_step,
        input.grid.step,
    ];
    let mut uniforms = [0; UNIFORM_WORDS];
    uniforms[20] = u32::from(!input.mask.is_empty());
    uniforms[21] = u32::from_le_bytes(BACKGROUND.to_array());
    for (target, value) in uniforms.iter_mut().zip(
        fields
            .into_iter()
            .flatten()
            .map(|value| value as u32)
            .chain(floats.into_iter().flatten().map(f32::to_bits)),
    ) {
        *target = value;
    }
    uniforms
}

struct StorageBuffer {
    label: &'static str,
    buffer: Option<wgpu::Buffer>,
}

impl StorageBuffer {
    fn new(label: &'static str) -> Self {
        Self {
            label,
            buffer: None,
        }
    }

    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: &[u8],
    ) -> &wgpu::Buffer {
        let buffer = self.ensure(device, bytes.len());
        if !bytes.is_empty() {
            queue.write_buffer(buffer, 0, bytes);
        }
        buffer
    }

    fn ensure(&mut self, device: &wgpu::Device, bytes: usize) -> &wgpu::Buffer {
        // Empty storage arrays still need a valid binding for their first element.
        let bytes = bytes.max(48) as u64;
        if self
            .buffer
            .as_ref()
            .is_none_or(|buffer| buffer.size() < bytes)
        {
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: bytes.next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        self.buffer.as_ref().unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{Platform, RenderEntry, raster_region_for_backend};
    use crate::treemap::Rect;
    use eframe::egui::Color32;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn metal_raster_matches_cpu_and_composes_odd_sized_patches() {
        let mut instance = wgpu::InstanceDescriptor::new_without_display_handle();
        instance.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(instance);
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("Skipping Metal parity test: no adapter available");
            return;
        };
        assert_eq!(adapter.get_info().backend, wgpu::Backend::Metal);
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        let mut rasterizer = Rasterizer::new(&device);
        // Fractional and negative coordinates, nested platforms, tinted alpha,
        // and odd patch sizes exercise pixel centers, the halo, and upload padding.
        let size = [151, 119];
        let bounds = Rect {
            x: -22.25,
            y: -13.5,
            w: 245.5,
            h: 193.0,
        };
        let platform = Platform::new(
            Rect {
                x: -12.5,
                y: -10.25,
                w: 174.25,
                h: 154.5,
            },
            Color32::from_rgb(35, 42, 52),
            0,
            1.0,
        )
        .unwrap();
        let nested = Platform::new(
            Rect {
                x: 1.25,
                y: 0.0,
                w: 115.0,
                h: 78.5,
            },
            Color32::from_rgb(45, 52, 62),
            1,
            1.0,
        )
        .unwrap();
        let entries = [
            RenderEntry {
                id: 1,
                rect: nested.top,
                color: Color32::from_rgb(83, 124, 110),
                grain: 2,
            },
            RenderEntry {
                id: 2,
                rect: Rect {
                    x: 12.0,
                    y: 40.0,
                    w: 31.0,
                    h: 15.5,
                },
                color: Color32::from_rgba_premultiplied(86, 56, 22, 128),
                grain: 0,
            },
        ];
        let token = AtomicU64::new(1);
        let raster = |region, deferred| {
            raster_region_for_backend(
                &entries,
                &[platform, nested],
                bounds,
                size,
                region,
                &token,
                1,
                deferred,
            )
            .unwrap()
        };
        let region = [0, 0, size[0], size[1]];
        let cpu = raster(region, false);
        let gpu = raster(region, true);
        assert_eq!(cpu.owners, gpu.owners);
        assert!(matches!(&gpu.pixels, RasterPixels::Metal(_)));

        let target = create_texture(&device, size);
        let view = target.create_view(&Default::default());
        rasterizer.draw(&device, &queue, &target, &view, &gpu);
        let full = read_texture(&device, &queue, &target, size);
        for (index, (&actual, &expected)) in full.iter().zip(cpu.cpu_image().as_raw()).enumerate() {
            assert!(
                actual.abs_diff(expected) <= 1,
                "byte {index}: GPU {actual}, CPU {expected}"
            );
        }

        let target = create_texture(&device, size);
        let view = target.create_view(&Default::default());
        for part in [
            [0, 0, 73, size[1]],
            [73, 0, size[0], 65],
            [73, 65, size[0], size[1]],
        ] {
            let patch = raster(part, true);
            rasterizer.draw(&device, &queue, &target, &view, &patch);
        }
        assert_eq!(read_texture(&device, &queue, &target, size), full);

        // Removing all geometry from a dirty region must overwrite old pixels
        // even when both geometry buffers are empty and lighting is skipped.
        let dirty = [72, 57, 93, 78];
        let cleared =
            raster_region_for_backend(&[], &[], bounds, size, dirty, &token, 1, true).unwrap();
        rasterizer.draw(&device, &queue, &target, &view, &cleared);
        let mut expected = full;
        for y in dirty[1]..dirty[3] {
            for x in dirty[0]..dirty[2] {
                let index = (y * size[0] + x) * 4;
                expected[index..index + 4].copy_from_slice(&BACKGROUND.to_array());
            }
        }
        assert_eq!(read_texture(&device, &queue, &target, size), expected);
    }

    #[test]
    #[ignore = "run manually in release mode on a Metal-capable Mac"]
    fn benchmark_metal_raster() {
        use std::time::Instant;

        let mut instance = wgpu::InstanceDescriptor::new_without_display_handle();
        instance.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(instance);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        let mut rasterizer = Rasterizer::new(&device);
        let bounds = Rect {
            x: 0.0,
            y: 0.0,
            w: 1200.0,
            h: 900.0,
        };
        let mut platforms = Vec::new();
        let mut entries = Vec::new();
        for row in 0..20 {
            for column in 0..25 {
                let x = column as f32 * 48.0;
                let y = row as f32 * 45.0;
                let platform = Platform::new(
                    Rect {
                        x,
                        y,
                        w: 47.5,
                        h: 44.5,
                    },
                    Color32::from_rgb(35, 42, 52),
                    0,
                    1.0,
                )
                .unwrap();
                platforms.push(platform);
                for tile_y in 0..4 {
                    for tile_x in 0..5 {
                        entries.push(RenderEntry {
                            id: entries.len() as u32,
                            rect: Rect {
                                x: x + 0.7 + tile_x as f32 * 9.0,
                                y: y + 0.7 + tile_y as f32 * 10.5,
                                w: 9.0,
                                h: 10.5,
                            },
                            color: Color32::from_rgb(83, 124, 110),
                            grain: 1,
                        });
                    }
                }
            }
        }
        let token = AtomicU64::new(1);
        for (name, size, region) in [
            ("preview", [1024, 768], [0, 0, 1024, 768]),
            ("full", [2048, 1536], [0, 0, 2048, 1536]),
            ("dirty", [2048, 1536], [137, 125, 201, 189]),
        ] {
            let target = create_texture(&device, size);
            let view = target.create_view(&Default::default());
            let mut samples = [Vec::new(), Vec::new()];
            for round in 0..28 {
                for index in [round % 2, (round + 1) % 2] {
                    let start = Instant::now();
                    let patch = raster_region_for_backend(
                        &entries,
                        &platforms,
                        bounds,
                        size,
                        region,
                        &token,
                        1,
                        index == 1,
                    )
                    .unwrap();
                    rasterizer.draw(&device, &queue, &target, &view, &patch);
                    if matches!(&patch.pixels, RasterPixels::Cpu(_)) {
                        queue.submit([]);
                    }
                    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    if round >= 4 {
                        samples[index].push(start.elapsed().as_secs_f64() * 1000.0);
                    }
                }
            }
            for (renderer, runs) in ["CPU + Metal upload", "Metal tree map"]
                .into_iter()
                .zip(&mut samples)
            {
                runs.sort_by(f64::total_cmp);
                eprintln!(
                    "{name} {renderer}: p50 {:.2} ms, p95 {:.2} ms",
                    runs[11], runs[22]
                );
            }
        }
    }

    fn read_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        size: [usize; 2],
    ) -> Vec<u8> {
        let width_bytes = size[0] * 4;
        let stride = width_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test texture readback"),
            size: (stride * size[1]) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride as u32),
                    rows_per_image: None,
                },
            },
            extent(size),
        );
        let submission_index = queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission_index),
                timeout: Some(std::time::Duration::from_secs(5)),
            })
            .unwrap();
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .unwrap()
            .unwrap();
        slice
            .get_mapped_range()
            .unwrap()
            .chunks_exact(stride)
            .flat_map(|row| row[..width_bytes].iter().copied())
            .collect()
    }
}
