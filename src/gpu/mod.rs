//! GPU compute pipeline for parallel tile processing
//!
//! Uses wgpu for cross-platform GPU compute shaders.

use bytemuck::{Pod, Zeroable};
use wgpu::{util::DeviceExt, BufferUsages};

/// GPU context holding all necessary resources
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

/// Parameters for delta calculation shader
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct DeltaParams {
    pub frame_width: u32,
    pub frame_height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles_per_row: u32,
    pub pixels_per_tile: u32,
    pub _padding: [u32; 2],
}

/// Parameters for hash calculation shader
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct HashParams {
    pub frame_width: u32,
    pub frame_height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles_per_row: u32,
    pub seed: u32,
    pub _padding: [u32; 2],
}

/// Parameters for RLE compression shader
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct RleParams {
    pub data_size: u32,
    pub max_runs: u32,
    pub tile_index: u32,
    pub _padding: u32,
}

impl GpuContext {
    /// Initialize GPU context
    pub async fn new() -> Result<Self, wgpu::RequestDeviceError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .expect("Failed to find a suitable GPU adapter");

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("WawaCodec Device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                },
                None,
            )
            .await?;

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
        })
    }

    /// Create a compute pipeline from shader source
    pub fn create_pipeline(
        &self,
        shader_source: &str,
        entry_point: &str,
    ) -> wgpu::ComputePipeline {
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Tile Shader"),
                source: wgpu::ShaderSource::Wgsl(shader_source.into()),
            });

        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Tile Compute Pipeline"),
                layout: None,
                module: &shader,
                entry_point,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            })
    }
}

/// GPU-accelerated tile processor
pub struct TileProcessor {
    ctx: GpuContext,
    delta_pipeline: wgpu::ComputePipeline,
    hash_pipeline: wgpu::ComputePipeline,
    rle_pipeline: wgpu::ComputePipeline,
}

impl TileProcessor {
    /// Create a new tile processor
    pub async fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = GpuContext::new().await?;

        // Load shader sources
        let delta_shader = include_str!("../../shaders/tile_delta.wgsl");
        let hash_shader = include_str!("../../shaders/tile_hash.wgsl");
        let rle_shader = include_str!("../../shaders/rle_compress.wgsl");

        let delta_pipeline = ctx.create_pipeline(delta_shader, "main");
        let hash_pipeline = ctx.create_pipeline(hash_shader, "main");
        let rle_pipeline = ctx.create_pipeline(rle_shader, "main");

        Ok(Self {
            ctx,
            delta_pipeline,
            hash_pipeline,
            rle_pipeline,
        })
    }

    /// Calculate tile deltas on GPU
    pub fn calculate_deltas(
        &self,
        prev_frame: &[u8],
        curr_frame: &[u8],
        tile_width: u32,
        tile_height: u32,
        tiles_per_row: u32,
        total_tiles: u32,
    ) -> Vec<u32> {
        let frame_width = (curr_frame.len() / 3) as u32 / ((curr_frame.len() as f32).sqrt() / 3.0) as u32;
        let _frame_height = (curr_frame.len() / 3) as u32 / frame_width;
        
        // Approximate frame dimensions from data size
        let estimated_width = ((curr_frame.len() as f32 / 3.0).sqrt()) as u32;
        let estimated_height = estimated_width;

        let params = DeltaParams {
            frame_width: estimated_width,
            frame_height: estimated_height,
            tile_width,
            tile_height,
            tiles_per_row,
            pixels_per_tile: tile_width * tile_height,
            _padding: [0; 2],
        };

        // Create buffers
        let prev_buffer = self.ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Prev Frame Buffer"),
            contents: prev_frame,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });

        let curr_buffer = self.ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Curr Frame Buffer"),
            contents: curr_frame,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });

        let change_counts = vec![0u32; total_tiles as usize];
        let change_buffer = self.ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Change Count Buffer"),
            contents: bytemuck::cast_slice(&change_counts),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        });

        let param_buffer = self.ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Params Buffer"),
            contents: bytemuck::bytes_of(&params),
            usage: BufferUsages::UNIFORM,
        });

        // Create bind group
        let bind_group_layout = self.delta_pipeline.get_bind_group_layout(0);
        let bind_group = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Delta Bind Group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: prev_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: curr_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: change_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });

        // Encode commands
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Delta Calculation Encoder"),
            });

        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Delta Calculation Pass"),
                ..Default::default()
            });
            compute_pass.set_pipeline(&self.delta_pipeline);
            compute_pass.set_bind_group(0, &bind_group, &[]);
            compute_pass.dispatch_workgroups(total_tiles, 1, 1);
        }

        // Read back results
        let result_buffer = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Result Buffer"),
            size: change_counts.len() as u64 * 4,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        encoder.copy_buffer_to_buffer(&change_buffer, 0, &result_buffer, 0, result_buffer.size());

        self.ctx.queue.submit(Some(encoder.finish()));

        // Map and read results
        let buffer_slice = result_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();

        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).unwrap();
        });

        self.ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();

        let data = buffer_slice.get_mapped_range();
        bytemuck::cast_slice(&data).to_vec()
    }

    /// Calculate tile hashes on GPU
    pub fn calculate_hashes(
        &self,
        frame_data: &[u8],
        tile_width: u32,
        tile_height: u32,
        tiles_per_row: u32,
        total_tiles: u32,
    ) -> Vec<u32> {
        let estimated_width = ((frame_data.len() as f32 / 3.0).sqrt()) as u32;
        let estimated_height = estimated_width;

        let params = HashParams {
            frame_width: estimated_width,
            frame_height: estimated_height,
            tile_width,
            tile_height,
            tiles_per_row,
            seed: 0x811C9DC5, // FNV-1a offset basis
            _padding: [0; 2],
        };

        // Create buffers
        let frame_buffer = self.ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Frame Buffer"),
            contents: frame_data,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });

        let hashes = vec![0u32; total_tiles as usize];
        let hash_buffer = self.ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Hash Buffer"),
            contents: bytemuck::cast_slice(&hashes),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        });

        let param_buffer = self.ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Params Buffer"),
            contents: bytemuck::bytes_of(&params),
            usage: BufferUsages::UNIFORM,
        });

        // Create bind group
        let bind_group_layout = self.hash_pipeline.get_bind_group_layout(0);
        let bind_group = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Hash Bind Group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: hash_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });

        // Encode commands
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Hash Calculation Encoder"),
            });

        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Hash Calculation Pass"),
                ..Default::default()
            });
            compute_pass.set_pipeline(&self.hash_pipeline);
            compute_pass.set_bind_group(0, &bind_group, &[]);
            compute_pass.dispatch_workgroups(total_tiles, 1, 1);
        }

        // Read back results
        let result_buffer = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Result Buffer"),
            size: hashes.len() as u64 * 4,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        encoder.copy_buffer_to_buffer(&hash_buffer, 0, &result_buffer, 0, result_buffer.size());

        self.ctx.queue.submit(Some(encoder.finish()));

        // Map and read results
        let buffer_slice = result_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();

        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).unwrap();
        });

        self.ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();

        let data = buffer_slice.get_mapped_range();
        bytemuck::cast_slice(&data).to_vec()
    }

    /// Get reference to device for custom operations
    pub fn device(&self) -> &wgpu::Device {
        &self.ctx.device
    }

    /// Get reference to queue for custom operations
    pub fn queue(&self) -> &wgpu::Queue {
        &self.ctx.queue
    }
}

/// Result of GPU tile processing
#[derive(Debug)]
pub struct GpuTileResult {
    pub tile_index: u32,
    pub change_count: u32,
    pub hash: u32,
    pub is_changed: bool,
}

/// Process all tiles in a frame pair
pub async fn process_frame_tiles(
    processor: &TileProcessor,
    prev_frame: Option<&[u8]>,
    curr_frame: &[u8],
    tile_width: u32,
    tile_height: u32,
    tiles_per_row: u32,
    total_tiles: u32,
) -> Vec<GpuTileResult> {
    let mut results = Vec::with_capacity(total_tiles as usize);

    // Calculate hashes for current frame
    let curr_hashes = processor.calculate_hashes(
        curr_frame,
        tile_width,
        tile_height,
        tiles_per_row,
        total_tiles,
    );

    if let Some(prev) = prev_frame {
        // Calculate change counts
        let change_counts = processor.calculate_deltas(
            prev,
            curr_frame,
            tile_width,
            tile_height,
            tiles_per_row,
            total_tiles,
        );

        for i in 0..total_tiles as usize {
            results.push(GpuTileResult {
                tile_index: i as u32,
                change_count: change_counts[i],
                hash: curr_hashes[i],
                is_changed: change_counts[i] > 0,
            });
        }
    } else {
        // First frame - all tiles are "changed"
        for i in 0..total_tiles as usize {
            results.push(GpuTileResult {
                tile_index: i as u32,
                change_count: u32::MAX,
                hash: curr_hashes[i],
                is_changed: true,
            });
        }
    }

    results
}
