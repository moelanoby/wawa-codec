// Color Correction Compute Shader
// Calculates and applies color adjustments between tiles

@group(0) @binding(0)
var<storage, read> source_tile: array<u8>;

@group(0) @binding(1)
var<storage, read> target_tile: array<u8>;

@group(0) @binding(2)
var<storage, read_write> color_adjust: vec4<f32>;  // (offset_r, offset_g, offset_b, scale)

@group(0) @binding(3)
var<uniform> params: ColorParams;

struct ColorParams {
    tile_width: u32,
    tile_height: u32,
    sample_count: u32,
    _padding: u32,
};

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let pixel_idx = global_id.x;
    let sample_count = min(params.sample_count, params.tile_width * params.tile_height);
    
    if (pixel_idx >= sample_count) {
        return;
    }
    
    let offset = pixel_idx * 3;
    
    // Calculate color differences
    let r_diff = i32(target_tile[offset]) - i32(source_tile[offset]);
    let g_diff = i32(target_tile[offset + 1]) - i32(source_tile[offset + 1]);
    let b_diff = i32(target_tile[offset + 2]) - i32(source_tile[offset + 2]);
    
    // Store in shared memory for reduction (simplified - just accumulate)
    color_adjust.x = color_adjust.x + f32(r_diff);
    color_adjust.y = color_adjust.y + f32(g_diff);
    color_adjust.z = color_adjust.z + f32(b_diff);
    color_adjust.w = color_adjust.w + 1.0;
}

// Entry point for applying color adjustment
@group(1) @binding(0)
var<storage, read_write> output_tile: array<u8>;

@group(1) @binding(1)
var<uniform> adjust_params: AdjustApplyParams;

struct AdjustApplyParams {
    tile_width: u32,
    tile_height: u32,
    r_offset: i32,
    g_offset: i32,
    b_offset: i32,
    r_scale: f32,
    g_scale: f32,
    b_scale: f32,
};

@compute @workgroup_size(64)
fn apply_color(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let pixel_idx = global_id.x;
    let total_pixels = params.tile_width * params.tile_height;
    
    if (pixel_idx >= total_pixels) {
        return;
    }
    
    let offset = pixel_idx * 3;
    
    // Apply scale then offset
    var r = f32(source_tile[offset]) * adjust_params.r_scale / 128.0 + f32(adjust_params.r_offset);
    var g = f32(source_tile[offset + 1]) * adjust_params.g_scale / 128.0 + f32(adjust_params.g_offset);
    var b = f32(source_tile[offset + 2]) * adjust_params.b_scale / 128.0 + f32(adjust_params.b_offset);
    
    // Clamp to valid range
    r = clamp(r, 0.0, 255.0);
    g = clamp(g, 0.0, 255.0);
    b = clamp(b, 0.0, 255.0);
    
    output_tile[offset] = u8(r);
    output_tile[offset + 1] = u8(g);
    output_tile[offset + 2] = u8(b);
}
