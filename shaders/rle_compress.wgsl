// Parallel RLE Compression Compute Shader
// Performs run-length encoding on tile data in parallel

@group(0) @binding(0)
var<storage, read> input_data: array<u8>;

@group(0) @binding(1)
var<storage, read_write> output_runs: array<u32>;

@group(0) @binding(2)
var<storage, read_write> run_counts: array<atomic<u32>>;

@group(0) @binding(3)
var<uniform> params: RleParams;

struct RleParams {
    data_size: u32,
    max_runs: u32,
    tile_index: u32,
    padding: u32,
};

// Each workgroup handles a segment of the input data
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>,
        @builtin(workgroup_id) wg_id: vec3<u32>) {
    
    let idx = global_id.x;
    
    if (idx >= params.data_size) {
        return;
    }
    
    let value = input_data[idx];
    
    // Check if this is the start of a new run
    var is_run_start: bool = true;
    if (idx > 0) {
        is_run_start = (input_data[idx - 1] != value);
    }
    
    if (!is_run_start) {
        return;
    }
    
    // Count run length
    var run_length: u32 = 1;
    while ((idx + run_length) < params.data_size && 
           input_data[idx + run_length] == value &&
           run_length < 0xFFFFFFFFu) {
        run_length = run_length + 1;
    }
    
    // Atomically reserve a slot in the output
    let slot = atomicAdd(&run_counts[0], 1u);
    
    if (slot < params.max_runs) {
        // Write run: [count, value]
        let out_idx = slot * 2;
        output_runs[out_idx] = run_length;
        output_runs[out_idx + 1] = u32(value);
    }
}
