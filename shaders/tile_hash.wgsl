// Tile Hash Calculation Compute Shader
// Computes CRC32 or simple hash for each tile in parallel

@group(0) @binding(0)
var<storage, read> frame_data: array<u8>;

@group(0) @binding(1)
var<storage, read_write> tile_hashes: array<u32>;

@group(0) @binding(2)
var<uniform> params: HashParams;

struct HashParams {
    frame_width: u32,
    frame_height: u32,
    tile_width: u32,
    tile_height: u32,
    tiles_per_row: u32,
    seed: u32,
};

// Simple hash function (can be replaced with CRC32 lookup)
fn hash_pixels(pixels: array<u8>, start: u32, count: u32) -> u32 {
    var h: u32 = params.seed;
    for (var i: u32 = 0; i < count; i = i + 1) {
        h = h ^ u32(pixels[start + i]);
        h = h * 16777619u;  // FNV prime
    }
    return h;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let tile_idx = global_id.x;
    
    // Calculate tile position
    let tile_x = tile_idx % params.tiles_per_row;
    let tile_y = tile_idx / params.tiles_per_row;
    
    // Calculate tile bounds
    let start_x = tile_x * params.tile_width;
    let start_y = tile_y * params.tile_height;
    let end_x = min(start_x + params.tile_width, params.frame_width);
    let end_y = min(start_y + params.tile_height, params.frame_height);
    
    let tile_pixels = (end_x - start_x) * (end_y - start_y);
    
    if (tile_pixels == 0) {
        return;
    }
    
    // Calculate starting offset in frame data
    let frame_start = (start_y * params.frame_width + start_x) * 3;
    
    // Compute hash for this tile
    // Note: This is a simplified hash - for production, use proper CRC32
    var h: u32 = params.seed;
    
    for (var y: u32 = start_y; y < end_y; y = y + 1) {
        for (var x: u32 = start_x; x < end_x; x = x + 1) {
            let offset = (y * params.frame_width + x) * 3;
            h = h ^ u32(frame_data[offset]);
            h = h * 16777619u;
            h = h ^ u32(frame_data[offset + 1]);
            h = h * 16777619u;
            h = h ^ u32(frame_data[offset + 2]);
            h = h * 16777619u;
        }
    }
    
    tile_hashes[tile_idx] = h;
}
