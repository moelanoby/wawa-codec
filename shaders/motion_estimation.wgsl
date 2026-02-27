// Motion Estimation Compute Shader
// Finds best matching block using full search within a search range

@group(0) @binding(0)
var<storage, read> prev_frame: array<u8>;

@group(0) @binding(1)
var<storage, read> curr_frame: array<u8>;

@group(0) @binding(2)
var<storage, read_write> motion_vectors: array<vec3<i16>>;  // (x, y, cost)

@group(0) @binding(3)
var<uniform> params: MotionParams;

struct MotionParams {
    frame_width: u32,
    frame_height: u32,
    tile_width: u32,
    tile_height: u32,
    tiles_per_row: u32,
    tiles_per_col: u32,
    search_range: i32,
    _padding: u32,
};

// Calculate Sum of Absolute Differences (SAD) between two blocks
fn calculate_sad(
    curr_start_x: u32,
    curr_start_y: u32,
    prev_start_x: u32,
    prev_start_y: u32,
) -> u32 {
    var sad: u32 = 0;
    
    for (var y: u32 = 0; y < params.tile_height; y = y + 1) {
        for (var x: u32 = 0; x < params.tile_width; x = x + 1) {
            let curr_px = min(curr_start_x + x, params.frame_width - 1);
            let curr_py = min(curr_start_y + y, params.frame_height - 1);
            let prev_px = min(prev_start_x + x, params.frame_width - 1);
            let prev_py = min(prev_start_y + y, params.frame_height - 1);
            
            let curr_offset = (curr_py * params.frame_width + curr_px) * 3;
            let prev_offset = (prev_py * params.frame_width + prev_px) * 3;
            
            // SAD for RGB channels
            sad = sad + abs(i32(curr_frame[curr_offset]) - i32(prev_frame[prev_offset]));
            sad = sad + abs(i32(curr_frame[curr_offset + 1]) - i32(prev_frame[prev_offset + 1]));
            sad = sad + abs(i32(curr_frame[curr_offset + 2]) - i32(prev_frame[prev_offset + 2]));
        }
    }
    
    return sad;
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let tile_idx = global_id.x;
    
    if (tile_idx >= params.tiles_per_row * params.tiles_per_col) {
        return;
    }
    
    // Calculate tile position
    let tile_x = tile_idx % params.tiles_per_row;
    let tile_y = tile_idx / params.tiles_per_row;
    
    let curr_start_x = tile_x * params.tile_width;
    let curr_start_y = tile_y * params.tile_height;
    
    // Initialize best match
    var best_mv_x: i16 = 0;
    var best_mv_y: i16 = 0;
    var best_sad: u32 = 0xFFFFFFFF;
    
    // Search range bounds
    let min_x = i32(max(curr_start_x as i32 - params.search_range, 0));
    let max_x = i32(min(
        (curr_start_x + params.tile_width) as i32 + params.search_range - i32(params.tile_width as i32),
        i32(params.frame_width as i32 - params.tile_width as i32).max(0)
    ));
    let min_y = i32(max(curr_start_y as i32 - params.search_range, 0));
    let max_y = i32(min(
        (curr_start_y + params.tile_height) as i32 + params.search_range - i32(params.tile_height as i32),
        i32(params.frame_height as i32 - params.tile_height as i32).max(0)
    ));
    
    // Full search motion estimation
    for (var search_y = min_y; search_y <= max_y; search_y = search_y + 1) {
        for (var search_x = min_x; search_x <= max_x; search_x = search_x + 1) {
            let sad = calculate_sad(
                curr_start_x,
                curr_start_y,
                search_x as u32,
                search_y as u32,
            );
            
            if (sad < best_sad) {
                best_sad = sad;
                best_mv_x = i16(search_x as i32 - curr_start_x as i32);
                best_mv_y = i16(search_y as i32 - curr_start_y as i32);
            }
        }
    }
    
    // Store motion vector with cost
    // Cost threshold: if SAD < tile_pixels * 10, motion is useful
    let tile_pixels = params.tile_width * params.tile_height;
    if (best_sad < tile_pixels * 10) {
        motion_vectors[tile_idx] = vec3<i16>(best_mv_x, best_mv_y, i16(min(best_sad, 32767)));
    } else {
        motion_vectors[tile_idx] = vec3<i16>(0, 0, -1);  // No good match found
    }
}
