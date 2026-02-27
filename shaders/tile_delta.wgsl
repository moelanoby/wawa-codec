// Tile Delta Calculation Compute Shader
// Compares two frames and outputs per-tile change information

// Each workgroup processes one tile
@group(0) @binding(0)
var<storage, read> prev_frame: array<u8>;

@group(0) @binding(1)
var<storage, read> curr_frame: array<u8>;

@group(0) @binding(2)
var<storage, read_write> tile_changes: array<u32>;

@group(0) @binding(3)
var<uniform> params: Params;

struct Params {
    frame_width: u32,
    frame_height: u32,
    tile_width: u32,
    tile_height: u32,
    tiles_per_row: u32,
    pixels_per_tile: u32,
};

// Shared memory for counting changes within a tile
var<workgroup> change_count: atomic<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let tile_idx = global_id.x;
    let pixel_idx = global_id.y;
    
    if (pixel_idx >= params.pixels_per_tile) {
        return;
    }
    
    // Calculate tile position
    let tile_x = tile_idx % params.tiles_per_row;
    let tile_y = tile_idx / params.tiles_per_row;
    
    // Calculate pixel position within frame
    let pixel_x_in_tile = pixel_idx % params.tile_width;
    let pixel_y_in_tile = pixel_idx / params.tile_width;
    
    let frame_x = tile_x * params.tile_width + pixel_x_in_tile;
    let frame_y = tile_y * params.tile_height + pixel_y_in_tile;
    
    // Bounds check
    if (frame_x >= params.frame_width || frame_y >= params.frame_height) {
        return;
    }
    
    let pixel_offset = (frame_y * params.frame_width + frame_x) * 3;
    
    // Compare RGB values
    let prev_r = prev_frame[pixel_offset];
    let prev_g = prev_frame[pixel_offset + 1];
    let prev_b = prev_frame[pixel_offset + 2];
    
    let curr_r = curr_frame[pixel_offset];
    let curr_g = curr_frame[pixel_offset + 1];
    let curr_b = curr_frame[pixel_offset + 2];
    
    // Mark pixel as changed if any channel differs
    if (prev_r != curr_r || prev_g != curr_g || prev_b != curr_b) {
        atomicAdd(&tile_changes[tile_idx], 1u);
    }
}
