// Perceptual Hash (pHash) Compute Shader
// Computes DCT-based perceptual hash for each tile

@group(0) @binding(0)
var<storage, read> frame_data: array<u8>;

@group(0) @binding(1)
var<storage, read_write> tile_phashes: array<u64>;

@group(0) @binding(2)
var<uniform> params: PhashParams;

struct PhashParams {
    frame_width: u32,
    frame_height: u32,
    tile_width: u32,
    tile_height: u32,
    tiles_per_row: u32,
    tiles_per_col: u32,
    phash_size: u32,  // 8 for 8x8
};

// Convert RGB to grayscale
fn rgb_to_gray(r: u32, g: u32, b: u32) -> u32 {
    return (299u32 * r + 587u32 * g + 114u32 * b) / 1000u32;
}

// 1D DCT-II (8-point) - simplified integer version
fn dct_1d_8(input: array<f32>) -> array<f32> {
    var output: array<f32, 8>;
    
    // Simplified DCT using butterfly operations
    let s0 = input[0] + input[7];
    let s1 = input[1] + input[6];
    let s2 = input[2] + input[5];
    let s3 = input[3] + input[4];
    let d0 = input[0] - input[7];
    let d1 = input[1] - input[6];
    let d2 = input[2] - input[5];
    let d3 = input[3] - input[4];
    
    output[0] = s0 + s3 + s1 + s2;  // DC
    output[4] = s0 + s3 - s1 - s2;
    output[2] = s0 - s3 + s1 - s2;
    output[6] = s0 - s3 - s1 + s2;
    output[1] = d0;
    output[3] = d1;
    output[5] = d2;
    output[7] = d3;
    
    return output;
}

// Compute average of a region for downscaling
fn get_average_pixel(start_x: u32, start_y: u32, region_w: f32, region_h: f32) -> f32 {
    var sum: f32 = 0.0;
    var count: u32 = 0;
    
    for (var sy: u32 = 0; sy < u32(ceil(region_h)); sy = sy + 1) {
        for (var sx: u32 = 0; sx < u32(ceil(region_w)); sx = sx + 1) {
            let px = min(start_x + sx, params.frame_width - 1);
            let py = min(start_y + sy, params.frame_height - 1);
            let offset = (py * params.frame_width + px) * 3;
            
            let gray = rgb_to_gray(
                u32(frame_data[offset]),
                u32(frame_data[offset + 1]),
                u32(frame_data[offset + 2])
            );
            sum += f32(gray);
            count = count + 1;
        }
    }
    
    if count > 0 {
        return sum / f32(count);
    }
    return 0.0;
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
    
    let start_x = tile_x * params.tile_width;
    let start_y = tile_y * params.tile_height;
    
    let scale_x = f32(params.tile_width) / f32(params.phash_size);
    let scale_y = f32(params.tile_height) / f32(params.phash_size);
    
    // Step 1: Downscale to 8x8 grayscale
    var grayscale: array<f32, 64>;
    
    for (var y: u32 = 0; y < params.phash_size; y = y + 1) {
        for (var x: u32 = 0; x < params.phash_size; x = x + 1) {
            let px = start_x + u32(f32(x) * scale_x);
            let py = start_y + u32(f32(y) * scale_y);
            grayscale[y * params.phash_size + x] = get_average_pixel(px, py, scale_x, scale_y);
        }
    }
    
    // Step 2: Apply 2D DCT (row then column)
    var dct_row: array<f32, 64>;
    var dct_2d: array<f32, 64>;
    
    // Row DCT
    for (var y: u32 = 0; y < params.phash_size; y = y + 1) {
        var row_input: array<f32, 8>;
        for (var x: u32 = 0; x < params.phash_size; x = x + 1) {
            row_input[x] = grayscale[y * params.phash_size + x];
        }
        let row_output = dct_1d_8(row_input);
        for (var x: u32 = 0; x < params.phash_size; x = x + 1) {
            dct_row[y * params.phash_size + x] = row_output[x];
        }
    }
    
    // Column DCT
    for (var x: u32 = 0; x < params.phash_size; x = x + 1) {
        var col_input: array<f32, 8>;
        for (var y: u32 = 0; y < params.phash_size; y = y + 1) {
            col_input[y] = dct_row[y * params.phash_size + x];
        }
        let col_output = dct_1d_8(col_input);
        for (var y: u32 = 0; y < params.phash_size; y = y + 1) {
            dct_2d[y * params.phash_size + x] = col_output[y];
        }
    }
    
    // Step 3: Create 64-bit hash from AC coefficients
    var hash: u64 = 0u64;
    var bit: u32 = 0;
    
    // Calculate average of AC coefficients (excluding DC at [0,0])
    var ac_sum: f32 = 0.0;
    var ac_count: u32 = 0;
    for (var y: u32 = 0; y < params.phash_size; y = y + 1) {
        for (var x: u32 = 0; x < params.phash_size; x = x + 1) {
            if (y == 0 && x == 0) { continue; }
            ac_sum = ac_sum + dct_2d[y * params.phash_size + x];
            ac_count = ac_count + 1;
        }
    }
    let ac_avg = ac_sum / f32(ac_count);
    
    // Generate hash bits
    for (var y: u32 = 0; y < params.phash_size; y = y + 1) {
        for (var x: u32 = 0; x < params.phash_size; x = x + 1) {
            if (y == 0 && x == 0) { continue; }  // Skip DC
            if (bit >= 64) { break; }
            
            if (dct_2d[y * params.phash_size + x] > ac_avg) {
                hash = hash | (1u64 << bit);
            }
            bit = bit + 1;
        }
    }
    
    tile_phashes[tile_idx] = hash;
}
