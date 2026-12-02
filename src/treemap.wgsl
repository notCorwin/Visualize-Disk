struct LightingParams {
    patch_origin: vec2<u32>,
    patch_size: vec2<u32>,
    field_size: vec2<u32>,
    field_offset: vec2<u32>,
    field_full_size: vec2<u32>,
    field_origin: vec2<f32>,
    field_inverse_step: vec2<f32>,
    world_origin: vec2<f32>,
    world_pixel_step: vec2<f32>,
    field_step: vec2<f32>,
    has_lighting: u32,
    background: u32,
}

@group(0) @binding(0) var<uniform> params: LightingParams;
@group(0) @binding(1) var<storage, read> primitives: array<PaintPrimitive>;
@group(0) @binding(2) var<storage, read_write> elevations: array<f32>;
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@group(0) @binding(4) var output_pixels: texture_storage_2d<rgba8unorm, write>;

@group(0) @binding(5) var<storage, read> platforms: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> tile_offsets: array<u32>;
@group(0) @binding(7) var<storage, read> platform_indices: array<u32>;

@group(0) @binding(8) var<storage, read> paint_tile_offsets: array<u32>;
@group(0) @binding(9) var<storage, read> primitive_indices: array<u32>;

override tile_side: u32 = 16u;

struct PaintPrimitive {
    bounds: vec4<u32>,
    material: vec4<u32>,
    geometry: vec4<u32>,
}

@compute @workgroup_size(8, 8)
fn build_heights(@builtin(global_invocation_id) thread: vec3<u32>) {
    let local = thread.xy;
    if any(local >= params.field_size) {
        return;
    }
    let columns = (params.field_size.x + tile_side - 1u) / tile_side;
    let tile = (local.y / tile_side) * columns + local.x / tile_side;
    let grid = local + params.field_offset;
    let world = params.field_origin + (vec2<f32>(grid) + 0.5) * params.field_step;
    var elevation = 0.0;
    let end = tile_offsets[tile + 1u];
    for (var index = tile_offsets[tile]; index < end; index++) {
        let bounds = platforms[platform_indices[index]];
        let distance = min(min(world.x - bounds.x, bounds.z - world.x),
                           min(world.y - bounds.y, bounds.w - world.y));
        let t = clamp(distance * (1.0 / 3.0), 0.0, 1.0);
        elevation += 4.0 * t * t * (3.0 - 2.0 * t);
    }
    elevations[local.y * params.field_size.x + local.x] = elevation;
}

fn field_value(grid: vec2<u32>) -> f32 {
    let local = min(max(grid, params.field_offset) - params.field_offset,
                    params.field_size - vec2<u32>(1u));
    return elevations[local.y * params.field_size.x + local.x];
}

fn sample_height(world: vec2<f32>) -> f32 {
    let last = params.field_full_size - vec2<u32>(1u);
    let position = clamp((world - params.field_origin) * params.field_inverse_step - 0.5,
                         vec2<f32>(0.0), vec2<f32>(last));
    let low = vec2<u32>(position);
    let high = min(low + vec2<u32>(1u), last);
    let fraction = position - vec2<f32>(low);
    let a = mix(field_value(low), field_value(vec2<u32>(high.x, low.y)), fraction.x);
    let b = mix(field_value(vec2<u32>(low.x, high.y)), field_value(high), fraction.x);
    return mix(a, b, fraction.y);
}

fn contact_occlusion(world: vec2<f32>) -> f32 {
    let height = sample_height(world);
    let distances = array<f32, 3>(1.5, 3.0, 5.0);
    var occlusion = 0.0;
    for (var index = 0u; index < 3u; index++) {
        let distance = distances[index];
        let blocker = sample_height(world - vec2<f32>(distance * 0.70710677));
        let obstruction = clamp((blocker - height - distance * 0.45) / 4.0, 0.0, 1.0);
        occlusion = max(occlusion, obstruction * (1.0 - distance / 8.0));
    }
    return occlusion;
}

fn illuminate(color: vec4<f32>, world: vec2<f32>) -> vec4<f32> {
    let horizontal = vec2<f32>(0.6, 0.0);
    let vertical = vec2<f32>(0.0, 0.6);
    let gx = (sample_height(world + horizontal) - sample_height(world - horizontal)) / 1.2;
    let gy = (sample_height(world + vertical) - sample_height(world - vertical)) / 1.2;
    let normal = clamp(0.46 * (gx + gy) / (1.0 + sqrt(gx * gx + gy * gy)), -0.36, 0.34);
    let light = normal - 0.48 * contact_occlusion(world);
    var channels = color.rgb * (1.0 + light);
    if light >= 0.0 {
        channels = color.rgb + (vec3<f32>(color.a) - color.rgb) * light;
    }
    // CPU Color32 rounds positive channel values toward the nearest byte.
    return vec4<f32>(floor(channels * 255.0 + 0.5) / 255.0, color.a);
}

// Match CPU `tile_grain_delta` using global full-canvas pixel coordinates.
fn tile_grain_delta(pixel: vec2<u32>, level: u32) -> f32 {
    if level == 0u {
        return 0.0;
    }
    var h = (pixel.x * 0x9e3779b1u) ^ (pixel.y * 0x85ebca77u);
    h = h ^ (h >> 15u);
    h = h * 0x2c1b3c6du;
    h = h ^ (h >> 12u);
    let centered = f32(h >> 24u) * (1.0 / 127.5) - 1.0;
    var amp = 0.060;
    if level == 1u {
        amp = 0.025;
    } else if level == 2u {
        amp = 0.042;
    }
    return centered * amp;
}

// Match the CPU's positive-byte rounding and premultiplied color bounds.
fn shade(packed: u32, factor: f32) -> vec4<f32> {
    let color = unpack4x8unorm(packed);
    let channels = min(floor(color.rgb * 255.0 * factor + 0.5) / 255.0,
                       vec3<f32>(color.a));
    return vec4<f32>(channels, color.a);
}

fn platform_color(primitive: PaintPrimitive, local: vec2<u32>, world: vec2<f32>) -> vec4<f32> {
    let top = bitcast<vec4<f32>>(primitive.geometry);
    let rise = bitcast<f32>(primitive.material.y);
    let color = primitive.material.x;
    let right = top.x + top.z;
    let bottom = top.y + top.w;
    if world.y >= top.y && world.y < bottom {
        if local.x >= primitive.material.z && local.x < primitive.material.w {
            let row = 1.055 + (world.y - top.y) * (-0.07 / top.w);
            return shade(color, row + (world.x - top.x) * (-0.025 / top.z));
        }
        if world.x >= top.x && world.x < right {
            let factor = 1.055 - 0.07 * (world.y - top.y) / top.w
                              - 0.025 * (world.x - top.x) / top.z;
            return shade(color, factor);
        }
    }
    let dx = rise * 0.25;
    if world.y >= bottom && world.y < bottom + rise {
        let offset = dx * ((world.y - top.y - top.w) / rise);
        if world.x >= top.x + offset && world.x < right + offset {
            return unpack4x8unorm(color);
        }
    }
    if world.x >= right && world.x < right + dx {
        let offset = rise * ((world.x - top.x - top.z) / dx);
        if world.y >= top.y + offset && world.y < bottom + offset {
            return unpack4x8unorm(color);
        }
    }
    // Negative alpha is an internal marker for no geometry at this pixel.
    return vec4<f32>(-1.0);
}

@compute @workgroup_size(8, 8)
fn paint(@builtin(global_invocation_id) thread: vec3<u32>) {
    let local = thread.xy;
    if any(local >= params.patch_size) {
        return;
    }
    let pixel = params.patch_origin + local;
    let world = params.world_origin + (vec2<f32>(pixel) + 0.5) * params.world_pixel_step;
    let columns = (params.patch_size.x + tile_side - 1u) / tile_side;
    let tile = (local.y / tile_side) * columns + local.x / tile_side;
    let background = unpack4x8unorm(params.background);
    var color = background;
    var file = false;
    let start = paint_tile_offsets[tile];
    // Rectangles in each tile follow CPU paint order. Search from top to bottom.
    for (var index = paint_tile_offsets[tile + 1u]; index > start; index--) {
        let primitive = primitives[primitive_indices[index - 1u]];
        if any(local < primitive.bounds.xy) || any(local >= primitive.bounds.zw) {
            continue;
        }
        if primitive.material.y == 0u {
            let gradient = bitcast<vec4<f32>>(primitive.geometry);
            let row = gradient.x + f32(pixel.y) * gradient.z;
            var factor = row + f32(pixel.x) * gradient.y
                + tile_grain_delta(pixel, primitive.material.z);
            let edges = primitive.material.w;
            let is_shadow = ((edges & 4u) != 0u && local.x + 1u == primitive.bounds.z)
                || ((edges & 8u) != 0u && local.y + 1u == primitive.bounds.w);
            let is_light = ((edges & 1u) != 0u && local.x == primitive.bounds.x)
                || ((edges & 2u) != 0u && local.y == primitive.bounds.y);
            if is_shadow {
                factor = factor * 0.78;
            } else if is_light {
                factor = factor * 1.07;
            }
            color = shade(primitive.material.x, max(factor, 0.0));
            file = true;
            break;
        }
        let platform = platform_color(primitive, local, world);
        if platform.a >= 0.0 {
            color = platform;
            break;
        }
    }
    if params.has_lighting != 0u && (file || any(color != background)) {
        let offset = local.y * params.patch_size.x + local.x;
        let lit = (mask[offset / 4u] >> ((offset % 4u) * 8u)) & 255u;
        if lit != 0u {
            color = illuminate(color, world);
        }
    }
    textureStore(output_pixels, vec2<i32>(pixel), color);
}
