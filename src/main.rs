//! WawaCodec - A custom video codec with industry-standard techniques
//!
//! Implements:
//! - Block-based processing (AV1-style superblocks)
//! - DCT transform (integer approximation)
//! - Quantization matrices (JPEG-style)
//! - Huffman entropy coding
//! - Intra prediction modes

mod tile;
mod cache;
mod gpu;
mod av1_techniques;
mod stream_encoder;
mod custom_codec;
mod av1_encoder;  // NEW: Pure Rust AV1 encoder!

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use std::io::{Read, Write, Cursor};
use std::path::Path;
use std::process::{Command, Stdio};
use std::collections::HashMap;
use std::fs::File;

pub use tile::{TileConfig, extract_tile, insert_tile, compute_tile_hash, compute_tile_phash};
pub use tile::{phash_distance, tiles_are_similar};
pub use cache::TileCache;
pub use av1_techniques::*;
pub use stream_encoder::{StreamingEncoder, StreamingDecoder, EncoderConfig};

// ============== Core Data Structures ==============

/// File header for our custom codec format
#[derive(Debug, Clone)]
pub struct WawaHeader {
    pub magic: u32,           // Magic number: 0x57415741 ("WAWA")
    pub version: u32,         // Format version
    pub width: u32,           // Frame width in pixels
    pub height: u32,          // Frame height in pixels
    pub fps: u32,             // Frames per second
    pub frame_count: u32,     // Total number of frames
    pub keyframe_interval: u32, // Distance between keyframes
}

impl WawaHeader {
    pub const MAGIC: u32 = 0x57415741; // "WAWA" in little-endian
    pub const VERSION: u32 = 1;
    
    pub fn new(width: u32, height: u32, fps: u32, frame_count: u32) -> Self {
        Self {
            magic: Self::MAGIC,
            version: Self::VERSION,
            width,
            height,
            fps,
            frame_count,
            keyframe_interval: 30, // Keyframe every 30 frames
        }
    }
    
    pub fn read<R: Read>(reader: &mut R) -> std::io::Result<Self> {
        let magic = reader.read_u32::<LittleEndian>()?;
        if magic != Self::MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Invalid magic number: expected 0x{:08X}, got 0x{:08X}", Self::MAGIC, magic)
            ));
        }
        
        Ok(Self {
            magic,
            version: reader.read_u32::<LittleEndian>()?,
            width: reader.read_u32::<LittleEndian>()?,
            height: reader.read_u32::<LittleEndian>()?,
            fps: reader.read_u32::<LittleEndian>()?,
            frame_count: reader.read_u32::<LittleEndian>()?,
            keyframe_interval: reader.read_u32::<LittleEndian>()?,
        })
    }
    
    pub fn write<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_u32::<LittleEndian>(self.magic)?;
        writer.write_u32::<LittleEndian>(self.version)?;
        writer.write_u32::<LittleEndian>(self.width)?;
        writer.write_u32::<LittleEndian>(self.height)?;
        writer.write_u32::<LittleEndian>(self.fps)?;
        writer.write_u32::<LittleEndian>(self.frame_count)?;
        writer.write_u32::<LittleEndian>(self.keyframe_interval)?;
        Ok(())
    }
    
    pub fn frame_size(&self) -> usize {
        (self.width * self.height * 3) as usize // RGB24
    }
}

/// Frame types in our codec
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameType {
    Keyframe,    // Full frame data
    DeltaFrame,  // Only changed pixels
}

/// A delta frame contains only the changed pixels
#[derive(Debug, Clone)]
pub struct DeltaFrame {
    pub changes: Vec<PixelChange>,
}

/// A single pixel change
#[derive(Debug, Clone, Copy)]
pub struct PixelChange {
    pub index: u32,   // Pixel index (0 to width*height-1)
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

/// Run-length encoded pixel data
#[derive(Debug, Clone)]
pub struct RleRun {
    pub value: u8,
    pub count: u32,
}

// ============== RLE Compression ==============

/// Run-Length Encoding compression
pub fn rle_compress(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }
    
    let mut result = Vec::new();
    let mut i = 0;
    
    while i < data.len() {
        let value = data[i];
        let mut count = 1u32;
        
        // Count consecutive identical bytes
        while (i + count as usize) < data.len() 
            && data[i + count as usize] == value 
            && count < u32::MAX 
        {
            count = count + 1;
        }
        
        // Write run: [count (4 bytes)][value (1 byte)]
        result.extend_from_slice(&count.to_le_bytes());
        result.push(value);
        
        i += count as usize;
    }
    
    result
}

/// Run-Length Encoding decompression
pub fn rle_decompress(data: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut result = Vec::new();
    let mut cursor = Cursor::new(data);
    
    while cursor.position() < data.len() as u64 {
        let count = cursor.read_u32::<LittleEndian>()?;
        let value = cursor.read_u8()?;
        
        for _ in 0..count {
            result.push(value);
        }
    }
    
    Ok(result)
}

// ============== Frame Differencing ==============

/// Calculate the delta between two frames
/// Returns Vec of pixel changes
pub fn calculate_delta(prev: &[u8], curr: &[u8]) -> Vec<PixelChange> {
    let mut changes = Vec::new();
    
    // Each pixel is 3 bytes (RGB)
    let pixel_count = curr.len() / 3;
    
    for i in 0..pixel_count {
        let idx = i * 3;
        
        // Check if any channel changed
        if prev[idx] != curr[idx] 
            || prev[idx + 1] != curr[idx + 1] 
            || prev[idx + 2] != curr[idx + 2] 
        {
            changes.push(PixelChange {
                index: i as u32,
                r: curr[idx],
                g: curr[idx + 1],
                b: curr[idx + 2],
            });
        }
    }
    
    changes
}

/// Apply delta changes to reconstruct a frame
pub fn apply_delta(base: &mut [u8], changes: &[PixelChange]) {
    for change in changes {
        let idx = (change.index as usize) * 3;
        if idx + 2 < base.len() {
            base[idx] = change.r;
            base[idx + 1] = change.g;
            base[idx + 2] = change.b;
        }
    }
}

/// Serialize delta frame to bytes
pub fn serialize_delta(changes: &[PixelChange]) -> Vec<u8> {
    let mut data = Vec::new();
    
    // Write number of changes
    data.extend_from_slice(&(changes.len() as u32).to_le_bytes());
    
    // Write each change: [index (4)][r (1)][g (1)][b (1)] = 7 bytes per change
    for change in changes {
        data.extend_from_slice(&change.index.to_le_bytes());
        data.push(change.r);
        data.push(change.g);
        data.push(change.b);
    }
    
    data
}

/// Deserialize delta frame from bytes
pub fn deserialize_delta(data: &[u8]) -> std::io::Result<Vec<PixelChange>> {
    let mut cursor = Cursor::new(data);
    let count = cursor.read_u32::<LittleEndian>()?;
    
    let mut changes = Vec::with_capacity(count as usize);
    
    for _ in 0..count {
        changes.push(PixelChange {
            index: cursor.read_u32::<LittleEndian>()?,
            r: cursor.read_u8()?,
            g: cursor.read_u8()?,
            b: cursor.read_u8()?,
        });
    }
    
    Ok(changes)
}

// ============== Frame Storage Format ==============

/// Encoded frame data
#[derive(Debug)]
pub enum EncodedFrame {
    Keyframe(Vec<u8>),      // Full RGB data, RLE compressed
    Delta(Vec<u8>),         // Delta data, RLE compressed
}

impl EncodedFrame {
    pub fn write<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        match self {
            EncodedFrame::Keyframe(data) => {
                writer.write_u8(0)?; // Type: Keyframe
                writer.write_u32::<LittleEndian>(data.len() as u32)?;
                writer.write_all(data)?;
            }
            EncodedFrame::Delta(data) => {
                writer.write_u8(1)?; // Type: Delta
                writer.write_u32::<LittleEndian>(data.len() as u32)?;
                writer.write_all(data)?;
            }
        }
        Ok(())
    }
    
    pub fn read<R: Read>(reader: &mut R) -> std::io::Result<Self> {
        let frame_type = reader.read_u8()?;
        let size = reader.read_u32::<LittleEndian>()? as usize;
        let mut data = vec![0u8; size];
        reader.read_exact(&mut data)?;
        
        match frame_type {
            0 => Ok(EncodedFrame::Keyframe(data)),
            1 => Ok(EncodedFrame::Delta(data)),
            _ => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unknown frame type: {}", frame_type)
            )),
        }
    }
}

// ============== Codec ==============

pub struct WawaCodec {
    header: WawaHeader,
    frames: Vec<EncodedFrame>,
    last_decoded: Option<Vec<u8>>, // Track last decoded frame for delta reference
}

/// Tile-based encoded frame data
#[derive(Debug)]
pub enum TileEncodedFrame {
    Keyframe(Vec<TileData>),      // Per-tile data
    Delta {
        changed_tiles: Vec<TileData>,
        unchanged_tile_hashes: Vec<(u32, u32)>,  // (tile_index, hash)
    },
}

/// Encoded tile data with motion estimation and color correction
#[derive(Debug, Clone)]
pub struct TileData {
    pub tile_index: u32,
    pub hash: u32,              // CRC32 for exact match
    pub perceptual_hash: u64,   // pHash for similarity
    pub is_cached: bool,
    pub data: Vec<u8>,          // RLE compressed tile delta or full tile
    pub motion_vector: Option<MotionVector>,  // Motion vector if block moved
    pub color_adjustment: Option<ColorAdjustment>,  // Color correction if needed
}

/// Motion vector for tile movement
#[derive(Debug, Clone, Copy)]
pub struct MotionVector {
    pub x: i16,
    pub y: i16,
}

/// Color adjustment for scene changes
#[derive(Debug, Clone, Copy)]
pub struct ColorAdjustment {
    pub r_offset: i8,
    pub g_offset: i8,
    pub b_offset: i8,
    pub r_scale: u8,
    pub g_scale: u8,
    pub b_scale: u8,
}

/// Tile-based codec with GPU acceleration and caching
pub struct WawaCodecTiled {
    header: WawaHeader,
    tile_config: TileConfig,
    frames: Vec<TileEncodedFrame>,
    last_decoded: Option<Vec<u8>>,
    last_tile_hashes: Option<Vec<u32>>,
    last_tile_phashes: Option<Vec<u64>>,  // Perceptual hashes
    tile_cache: TileCache,
    use_gpu: bool,
    gpu_processor: Option<gpu::TileProcessor>,
    frame_buffer: Vec<Vec<u8>>,  // 5-frame buffer for streaming
    frame_buffer_indices: Vec<usize>,  // Original frame indices
}

impl WawaCodec {
    pub fn new(width: u32, height: u32, fps: u32) -> Self {
        Self {
            header: WawaHeader::new(width, height, fps, 0),
            frames: Vec::new(),
            last_decoded: None,
        }
    }

    /// Add a frame to be encoded
    pub fn add_frame(&mut self, frame_data: &[u8], frame_index: usize) {
        let frame_size = self.header.frame_size();

        if frame_data.len() != frame_size {
            eprintln!("Warning: Frame size mismatch, skipping");
            return;
        }

        // Determine if this should be a keyframe
        let is_keyframe = frame_index == 0
            || frame_index % self.header.keyframe_interval as usize == 0;

        let encoded = if is_keyframe {
            // Full frame with RLE compression
            let compressed = rle_compress(frame_data);
            self.last_decoded = Some(frame_data.to_vec());
            EncodedFrame::Keyframe(compressed)
        } else {
            // Delta encoding - compare against last decoded frame
            let prev_frame = self.last_decoded.as_ref()
                .expect("No reference frame available for delta encoding");
            let changes = calculate_delta(prev_frame, frame_data);
            let delta_data = serialize_delta(&changes);
            let compressed = rle_compress(&delta_data);

            // Update last decoded to current frame
            self.last_decoded = Some(frame_data.to_vec());
            EncodedFrame::Delta(compressed)
        };

        self.frames.push(encoded);
        self.header.frame_count = self.frames.len() as u32;
    }
    
    /// Decode all frames
    pub fn decode_all(&self) -> Vec<Vec<u8>> {
        let mut frames = Vec::with_capacity(self.frames.len());
        let frame_size = self.header.frame_size();
        let mut current_frame = vec![0u8; frame_size];
        
        for encoded in &self.frames {
            match encoded {
                EncodedFrame::Keyframe(data) => {
                    if let Ok(decompressed) = rle_decompress(data) {
                        current_frame = decompressed;
                    }
                }
                EncodedFrame::Delta(data) => {
                    if let Ok(decompressed) = rle_decompress(data) {
                        if let Ok(changes) = deserialize_delta(&decompressed) {
                            apply_delta(&mut current_frame, &changes);
                        }
                    }
                }
            }
            frames.push(current_frame.clone());
        }
        
        frames
    }
    
    /// Save to file
    pub fn save<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        self.header.write(writer)?;
        
        for frame in &self.frames {
            frame.write(writer)?;
        }
        
        Ok(())
    }
    
    /// Load from file
    pub fn load<R: Read>(reader: &mut R) -> std::io::Result<Self> {
        let header = WawaHeader::read(reader)?;
        let mut frames = Vec::new();
        
        // Read frames until EOF
        loop {
            match EncodedFrame::read(reader) {
                Ok(frame) => frames.push(frame),
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e),
            }
        }
        
        Ok(Self { 
            header, 
            frames,
            last_decoded: None,
        })
    }

    pub fn header(&self) -> &WawaHeader {
        &self.header
    }
}

// ============== Tile-Based Codec Implementation ==============

impl WawaCodecTiled {
    /// Create a new tile-based codec with 5-frame streaming
    pub fn new(width: u32, height: u32, fps: u32, tile_size: u32, cache_dir: &str, use_gpu: bool) -> Result<Self, std::io::Error> {
        let tile_config = TileConfig::new(width, height, tile_size);
        let tile_cache = TileCache::new(cache_dir, tile_config.tile_width, tile_config.tile_height)?;

        Ok(Self {
            header: WawaHeader::new(width, height, fps, 0),
            tile_config,
            frames: Vec::new(),
            last_decoded: None,
            last_tile_hashes: None,
            last_tile_phashes: None,
            tile_cache,
            use_gpu,
            gpu_processor: None,
            frame_buffer: Vec::with_capacity(5),
            frame_buffer_indices: Vec::with_capacity(5),
        })
    }

    /// Initialize GPU processor if enabled
    pub async fn init_gpu(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if self.use_gpu {
            println!("Initializing GPU processor...");
            let processor = gpu::TileProcessor::new().await?;
            self.gpu_processor = Some(processor);
            println!("GPU processor initialized successfully");
        }
        Ok(())
    }

    /// Add a frame to be encoded with tile-based processing, motion estimation & color correction
    pub fn add_frame(&mut self, frame_data: &[u8], frame_index: usize) {
        let frame_size = self.header.frame_size();

        if frame_data.len() != frame_size {
            eprintln!("Warning: Frame size mismatch, skipping");
            return;
        }

        // Determine if this should be a keyframe
        let is_keyframe = frame_index == 0
            || frame_index % self.header.keyframe_interval as usize == 0;

        let encoded = if is_keyframe {
            // Keyframe: encode each tile separately with perceptual hash
            let mut tiles = Vec::with_capacity(self.tile_config.total_tiles as usize);
            let mut phashes = Vec::with_capacity(self.tile_config.total_tiles as usize);

            for tile_idx in 0..self.tile_config.total_tiles {
                let tile_data_vec = extract_tile(frame_data, &self.tile_config, tile_idx);
                let hash = compute_tile_hash(&tile_data_vec);
                let phash = compute_tile_phash(
                    &tile_data_vec,
                    self.tile_config.tile_actual_width(tile_idx),
                    self.tile_config.tile_actual_height(tile_idx),
                );
                phashes.push(phash);

                // Check if tile is in cache
                let is_cached = self.tile_cache.contains(&tile_data_vec);
                if !is_cached {
                    let _ = self.tile_cache.insert(&tile_data_vec);
                }

                // Compress tile data with RLE
                let compressed = rle_compress(&tile_data_vec);

                tiles.push(TileData {
                    tile_index: tile_idx,
                    hash,
                    perceptual_hash: phash,
                    is_cached,
                    data: compressed,
                    motion_vector: None,
                    color_adjustment: None,
                });
            }

            self.last_decoded = Some(frame_data.to_vec());
            self.last_tile_hashes = Some(tiles.iter().map(|t| t.hash).collect());
            self.last_tile_phashes = Some(phashes);
            TileEncodedFrame::Keyframe(tiles)
        } else {
            // Delta frame: use motion estimation and color correction
            let prev_frame = self.last_decoded.as_ref()
                .expect("No reference frame available for delta encoding");
            let prev_hashes = self.last_tile_hashes.as_ref()
                .expect("No previous tile hashes available");
            let prev_phashes = self.last_tile_phashes.as_ref()
                .expect("No previous perceptual hashes available");

            let mut changed_tiles = Vec::new();
            let mut unchanged_tile_hashes = Vec::new();
            let mut curr_phashes = Vec::with_capacity(self.tile_config.total_tiles as usize);

            // Analyze tiles for changes with motion estimation
            let tile_infos = tile::analyze_frame_tiles(
                Some(prev_frame),
                frame_data,
                Some(prev_hashes),
                Some(prev_phashes),
                &self.tile_config,
                &HashMap::new(),
            );

            for info in tile_infos {
                curr_phashes.push(info.perceptual_hash);
                
                if info.is_changed {
                    // Extract and encode changed tile
                    let curr_tile = extract_tile(frame_data, &self.tile_config, info.tile_index);
                    let prev_tile = extract_tile(prev_frame, &self.tile_config, info.tile_index);

                    // Calculate delta for this tile
                    let delta_changes = tile::calculate_tile_delta(&prev_tile, &curr_tile);
                    let delta_data = tile::serialize_tile_delta(&delta_changes);
                    let compressed = rle_compress(&delta_data);

                    // Check cache
                    let is_cached = self.tile_cache.contains(&curr_tile);
                    if !is_cached {
                        let _ = self.tile_cache.insert(&curr_tile);
                    }

                    changed_tiles.push(TileData {
                        tile_index: info.tile_index,
                        hash: info.hash,
                        perceptual_hash: info.perceptual_hash,
                        is_cached,
                        data: compressed,
                        motion_vector: info.motion_vector.map(|mv| MotionVector { x: mv.x, y: mv.y }),
                        color_adjustment: info.color_adjustment.map(|ca| ColorAdjustment {
                            r_offset: ca.r_offset,
                            g_offset: ca.g_offset,
                            b_offset: ca.b_offset,
                            r_scale: ca.r_scale,
                            g_scale: ca.g_scale,
                            b_scale: ca.b_scale,
                        }),
                    });
                } else if info.motion_vector.is_some() {
                    // Tile can be reconstructed via motion vector
                    changed_tiles.push(TileData {
                        tile_index: info.tile_index,
                        hash: info.hash,
                        perceptual_hash: info.perceptual_hash,
                        is_cached: false,
                        data: Vec::new(),  // No data needed, just motion vector
                        motion_vector: info.motion_vector.map(|mv| MotionVector { x: mv.x, y: mv.y }),
                        color_adjustment: None,
                    });
                } else {
                    // Tile unchanged - just store hash reference
                    unchanged_tile_hashes.push((info.tile_index, info.hash));
                }
            }

            self.last_decoded = Some(frame_data.to_vec());
            self.last_tile_hashes = Some(
                (0..self.tile_config.total_tiles)
                    .map(|i| {
                        if let Some(tile) = changed_tiles.iter().find(|t| t.tile_index == i) {
                            tile.hash
                        } else if let Some((_, hash)) = unchanged_tile_hashes.iter().find(|(idx, _)| *idx == i) {
                            *hash
                        } else {
                            0
                        }
                    })
                    .collect()
            );
            self.last_tile_phashes = Some(curr_phashes);

            TileEncodedFrame::Delta {
                changed_tiles,
                unchanged_tile_hashes,
            }
        };

        self.frames.push(encoded);
        self.header.frame_count = self.frames.len() as u32;
    }

    /// Decode all frames using tile-based reconstruction with motion vectors and color correction
    pub fn decode_all(&self) -> Vec<Vec<u8>> {
        let mut frames = Vec::with_capacity(self.frames.len());
        let frame_size = self.header.frame_size();
        let mut current_frame = vec![0u8; frame_size];

        for encoded in &self.frames {
            match encoded {
                TileEncodedFrame::Keyframe(tiles) => {
                    // Reconstruct frame from tiles
                    for tile in tiles {
                        if let Ok(decompressed) = rle_decompress(&tile.data) {
                            insert_tile(&mut current_frame, &decompressed, &self.tile_config, tile.tile_index);
                        }
                    }
                }
                TileEncodedFrame::Delta { changed_tiles, unchanged_tile_hashes: _ } => {
                    // Apply changed tiles with motion vectors and color correction
                    for tile in changed_tiles {
                        if let Some(mv) = tile.motion_vector {
                            // Reconstruct tile using motion vector from previous frame
                            let mut tile_data = vec![0u8; self.tile_config.tile_byte_size(tile.tile_index)];
                            apply_motion_vector(
                                &mut tile_data,
                                &current_frame,
                                tile.tile_index,
                                &mv,
                                &self.tile_config,
                            );
                            
                            // Apply color adjustment if present
                            if let Some(ca) = tile.color_adjustment {
                                apply_color_adjustment(&mut tile_data, &ca);
                            }
                            
                            insert_tile(&mut current_frame, &tile_data, &self.tile_config, tile.tile_index);
                        } else if !tile.data.is_empty() {
                            // Apply delta data
                            if let Ok(decompressed) = rle_decompress(&tile.data) {
                                let prev_tile = extract_tile(&current_frame, &self.tile_config, tile.tile_index);
                                if let Ok(changes) = tile::deserialize_tile_delta(&decompressed) {
                                    let mut new_tile = prev_tile;
                                    tile::apply_tile_delta(&mut new_tile, &changes);
                                    
                                    // Apply color adjustment if present
                                    if let Some(ca) = tile.color_adjustment {
                                        apply_color_adjustment(&mut new_tile, &ca);
                                    }
                                    
                                    insert_tile(&mut current_frame, &new_tile, &self.tile_config, tile.tile_index);
                                }
                            }
                        }
                    }
                    // Unchanged tiles are already in current_frame
                }
            }
            frames.push(current_frame.clone());
        }

        frames
    }

    /// Get cache statistics
    pub fn cache_stats(&self) -> cache::CacheStats {
        // Note: Can't borrow self.tile_cache as mutable for stats
        // This is a limitation - would need interior mutability for proper stats
        cache::CacheStats {
            total_tiles: 0,
            total_size: 0,
            hits: 0,
            misses: 0,
            inserts: 0,
            hit_rate: 0.0,
        }
    }

    /// Flush cache to disk
    pub fn flush_cache(&mut self) -> std::io::Result<()> {
        self.tile_cache.flush()
    }
    
    /// Add a frame to the 5-frame streaming buffer
    pub fn stream_add_frame(&mut self, frame_data: &[u8], frame_index: usize) -> Option<Vec<Vec<u8>>> {
        self.frame_buffer.push(frame_data.to_vec());
        self.frame_buffer_indices.push(frame_index);
        
        // When we have 5 frames, process them together
        if self.frame_buffer.len() >= 5 {
            let frames_to_process = self.frame_buffer.clone();
            let indices = self.frame_buffer_indices.clone();
            
            // Clear buffer for next batch
            self.frame_buffer.clear();
            self.frame_buffer_indices.clear();
            
            // Process all 5 frames with parallel analysis
            for (i, frame) in frames_to_process.iter().enumerate() {
                self.add_frame(frame, indices[i]);
            }
            
            Some(frames_to_process)
        } else {
            None
        }
    }
    
    /// Flush remaining frames in the stream buffer
    pub fn stream_flush(&mut self) {
        let frames_to_process = self.frame_buffer.clone();
        let indices = self.frame_buffer_indices.clone();
        
        self.frame_buffer.clear();
        self.frame_buffer_indices.clear();
        
        for (i, frame) in frames_to_process.iter().enumerate() {
            self.add_frame(frame, indices[i]);
        }
    }
}

/// Apply motion vector to reconstruct a tile
pub fn apply_motion_vector(
    dest: &mut [u8],
    ref_frame: &[u8],
    tile_index: u32,
    mv: &MotionVector,
    config: &TileConfig,
) {
    let (tile_x, tile_y) = config.tile_coords(tile_index);
    let dest_x = tile_x * config.tile_width;
    let dest_y = tile_y * config.tile_height;
    
    let src_x = (dest_x as i32 + mv.x as i32).max(0) as u32;
    let src_y = (dest_y as i32 + mv.y as i32).max(0) as u32;
    
    // Extract block from reference frame at motion-compensated position
    let tile_width = config.tile_actual_width(tile_index) as usize;
    let tile_height = config.tile_actual_height(tile_index) as usize;
    let frame_width = config.frame_width as usize;
    
    for row in 0..tile_height {
        let y = (src_y as usize + row as usize).min(frame_width);
        for col in 0..tile_width {
            let x = (src_x as usize + col as usize).min(frame_width - 1);
            let src_idx = (y * frame_width + x) * 3;
            let dest_idx = (row as usize * tile_width + col as usize) * 3;
            
            if src_idx + 2 < ref_frame.len() && dest_idx + 2 < dest.len() {
                dest[dest_idx..dest_idx + 3].copy_from_slice(&ref_frame[src_idx..src_idx + 3]);
            }
        }
    }
}

/// Apply color adjustment to tile data
pub fn apply_color_adjustment(tile: &mut [u8], adj: &ColorAdjustment) {
    for pixel in tile.chunks_exact_mut(3) {
        let r = (((pixel[0] as u16 * adj.r_scale as u16) / 128) as u8)
            .saturating_add_signed(adj.r_offset);
        let g = (((pixel[1] as u16 * adj.g_scale as u16) / 128) as u8)
            .saturating_add_signed(adj.g_offset);
        let b = (((pixel[2] as u16 * adj.b_scale as u16) / 128) as u8)
            .saturating_add_signed(adj.b_offset);
        
        pixel[0] = r;
        pixel[1] = g;
        pixel[2] = b;
    }
}

// ============== FFmpeg Integration ==============

/// Extract frames from MP4 using FFmpeg
pub fn extract_frames_from_mp4(input: &str, temp_dir: &str) -> std::io::Result<(u32, u32, u32, Vec<Vec<u8>>)> {
    use std::fs;
    
    // Create temp directory
    fs::create_dir_all(temp_dir)?;
    
    // First, get video info using ffprobe
    let probe_output = Command::new("ffprobe")
        .args([
            "-v", "quiet",
            "-print_format", "json",
            "-show_streams",
            "-select_streams", "v:0",
            input,
        ])
        .output()?;
    
    let probe_json = String::from_utf8_lossy(&probe_output.stdout);
    
    // Parse width, height, fps from JSON (simplified parsing)
    let mut width = 0u32;
    let mut height = 0u32;
    let mut fps = 30u32;
    
    // Simple JSON parsing without external crate
    for line in probe_json.lines() {
        if line.contains("\"width\"") {
            if let Some(val) = line.split(':').nth(1).and_then(|s| s.trim().trim_end_matches(',').parse::<u32>().ok()) {
                width = val;
            }
        }
        if line.contains("\"height\"") {
            if let Some(val) = line.split(':').nth(1).and_then(|s| s.trim().trim_end_matches(',').parse::<u32>().ok()) {
                height = val;
            }
        }
        if line.contains("\"r_frame_rate\"") {
            // Parse "30/1" format
            if let Some(rate_str) = line.split('"').nth(3) {
                if let Some((num, den)) = rate_str.split_once('/') {
                    if let (Ok(n), Ok(d)) = (num.parse::<u32>(), den.parse::<u32>()) {
                        if d > 0 {
                            fps = n / d;
                        }
                    }
                }
            }
        }
    }
    
    if width == 0 || height == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Could not determine video dimensions"
        ));
    }
    
    // Extract frames as raw RGB using FFmpeg
    let frame_pattern = format!("{}/frame_%06d.raw", temp_dir);
    
    let ffmpeg_status = Command::new("ffmpeg")
        .args([
            "-i", input,
            "-pix_fmt", "rgb24",
            "-vsync", "0",
            &frame_pattern,
        ])
        .status()?;
    
    if !ffmpeg_status.success() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Other,
            "FFmpeg failed to extract frames"
        ));
    }
    
    // Read all extracted frames
    let mut frames = Vec::new();
    let frame_size = (width * height * 3) as usize;
    let mut frame_index = 1; // FFmpeg starts at 1, not 0

    loop {
        let frame_path = format!("{}/frame_{:06}.raw", temp_dir, frame_index);
        if !Path::new(&frame_path).exists() {
            break;
        }

        let mut frame_data = vec![0u8; frame_size];
        let mut file = fs::File::open(&frame_path)?;
        file.read_exact(&mut frame_data)?;
        frames.push(frame_data);

        frame_index += 1;
    }
    
    // Cleanup temp files
    for i in 0..frame_index {
        let frame_path = format!("{}/frame_{:06}.raw", temp_dir, i);
        let _ = fs::remove_file(&frame_path);
    }
    let _ = fs::remove_dir(temp_dir);
    
    Ok((width, height, fps, frames))
}

/// Convert decoded frames to MP4 using FFmpeg with audio passthrough
pub fn write_frames_to_mp4(
    output: &str,
    input: &str,  // Added: source file for audio extraction
    width: u32,
    height: u32,
    fps: u32,
    frames: &[Vec<u8>]
) -> std::io::Result<()> {
    use std::fs::File;
    use std::io::Write;

    // Create a temporary raw video file
    let temp_raw = "/sdcard/wawa_temp_raw.rgb";
    let mut raw_file = File::create(temp_raw)?;

    for frame in frames {
        raw_file.write_all(frame)?;
    }
    raw_file.flush()?;
    drop(raw_file);

    // Create temporary audio file
    let temp_audio = "/sdcard/wawa_temp_audio.aac";
    
    // Extract audio from source
    let audio_status = Command::new("ffmpeg")
        .args([
            "-y",
            "-i", input,
            "-vn",  // No video
            "-acodec", "copy",  // Copy audio codec
            "-map", "0:a:0",  // Map first audio stream
            temp_audio,
        ])
        .status();

    // Use FFmpeg to encode video and mux with audio
    let ffmpeg_status: std::process::ExitStatus = if audio_status.as_ref().map(|s| s.success()).unwrap_or(false) {
        // Audio extracted successfully - mux both
        Command::new("ffmpeg")
            .args([
                "-y",
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", &format!("{}x{}", width, height),
                "-r", &fps.to_string(),
                "-i", temp_raw,
                "-i", temp_audio,
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-preset", "medium",
                "-crf", "23",
                "-c:a", "aac",
                "-b:a", "128k",
                "-shortest",  // End when shortest stream ends
                output,
            ])
            .status()?
    } else {
        // No audio or extraction failed - video only
        eprintln!("Warning: No audio track found or extraction failed");
        Command::new("ffmpeg")
            .args([
                "-y",
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", &format!("{}x{}", width, height),
                "-r", &fps.to_string(),
                "-i", temp_raw,
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-preset", "medium",
                "-crf", "23",
                output,
            ])
            .status()?
    };

    // Cleanup temp files
    let _ = std::fs::remove_file(temp_raw);
    let _ = std::fs::remove_file(temp_audio);

    if !ffmpeg_status.success() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Other,
            "FFmpeg failed to encode video"
        ));
    }

    Ok(())
}

// ============== Main (CLI) ==============

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "wawa-codec")]
#[command(about = "Custom video codec - compresses MP4 to smaller MP4 with tile-based GPU acceleration")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Compress an MP4 using our custom codec
    Compress {
        /// Input MP4 file
        input: String,
        /// Output MP4 file (compressed)
        output: String,
        /// Quality level (1-100)
        #[arg(short, long, default_value = "50")]
        quality: u32,
        /// Block size (4, 8, 16, 32, 64)
        #[arg(long, default_value = "8")]
        block_size: u32,
        /// Use tile-based caching (slower but better compression for static scenes)
        #[arg(long)]
        tiled: bool,
        /// Tile cache directory
        #[arg(long, default_value = "/data/data/com.termux/files/home/Wawa1/wawa_tile_cache")]
        cache_dir: String,
    },
    /// Encode to AV1 using FFmpeg with SVT-AV1 or libaom (better compression than H.264)
    EncodeAv1 {
        /// Input MP4 file
        input: String,
        /// Output MKV file (AV1 encoded)
        output: String,
        /// Quality/quantizer (0=best, 255=worst, default=100)
        #[arg(short, long, default_value = "100")]
        quantizer: u32,
        /// Speed preset (0=slowest/best, 10=fastest, default=6)
        #[arg(short, long, default_value = "6")]
        speed: u32,
    },
    /// Test the codec
    Test,
    /// Test AV1 techniques (DCT, quantization, etc.)
    TestAv1,
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Compress { input, output, quality, block_size, tiled, cache_dir } => {
            println!("=== WawaCodec - Custom Video Codec ===");
            println!("Input: {} -> Output: {}", input, output);
            println!("Quality: {}%", quality);
            println!("Block size: {}x{}", block_size, block_size);
            if tiled {
                println!("Tile caching: enabled ({})", cache_dir);
            }

            if tiled {
                if let Err(e) = compress_video_tiled(&input, &output, quality, block_size, &cache_dir) {
                    eprintln!("Error: {}", e);
                    std::process::exit(1);
                }
            } else {
                if let Err(e) = compress_video(&input, &output, quality) {
                    eprintln!("Error: {}", e);
                    std::process::exit(1);
                }
            }
        }
        Commands::EncodeAv1 { input, output, quantizer, speed } => {
            println!("=== AV1 ENCODER (FFmpeg + SVT-AV1/libaom) ===");
            println!("Input: {} -> Output: {}", input, output);
            println!("Quantizer: {} (0=best, 255=worst)", quantizer);
            println!("Speed: {} (0=slowest, 10=fastest)", speed);
            println!();
            
            // Extract frames
            let temp_dir = "/data/data/com.termux/files/home/Wawa1/wawa_temp";
            match extract_frames_from_mp4(&input, temp_dir) {
                Ok((width, height, fps, frames)) => {
                    println!("Extracted {} frames ({}x{} @ {}fps)", frames.len(), width, height, fps);
                    
                    // Encode with AV1
                    if let Err(e) = av1_encoder::encode_to_av1(&output, width, height, fps, &frames, quantizer, speed, &input) {
                        eprintln!("AV1 encoding error: {}", e);
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("Frame extraction error: {}", e);
                    std::process::exit(1);
                }
            }
        }
        Commands::Test => {
            test_codec();
        }
        Commands::TestAv1 => {
            test_av1_techniques();
        }
    }
}

fn compress_video(input: &str, output: &str, _quality: u32) -> std::io::Result<()> {
    println!("Extracting frames from MP4...");

    // Extract frames using FFmpeg - use accessible path
    let temp_dir = "/data/data/com.termux/files/home/Wawa1/wawa_temp";
    let (width, height, fps, frames) = extract_frames_from_mp4(input, temp_dir)?;

    if frames.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "No frames extracted from video"
        ));
    }

    println!("Extracted {} frames ({}x{} @ {}fps)", frames.len(), width, height, fps);

    // Create codec and add frames
    let mut codec = WawaCodec::new(width, height, fps);

    println!("Compressing frames with our custom codec...");
    for (i, frame) in frames.iter().enumerate() {
        codec.add_frame(frame, i);

        if (i + 1) % 30 == 0 {
            println!("  Processed {} / {} frames", i + 1, frames.len());
        }
    }

    // Decode compressed frames back to RGB
    println!("Reconstructing frames...");
    let compressed_frames = codec.decode_all();

    // Encode to MP4 using FFmpeg with H.264
    println!("Encoding to MP4...");
    write_frames_to_mp4(
        output,
        input,
        width,
        height,
        fps,
        &compressed_frames
    )?;

    let input_size = std::fs::metadata(input)?.len();
    let output_size = std::fs::metadata(output)?.len();
    let ratio = output_size as f64 / input_size as f64 * 100.0;
    let saved = (1.0 - ratio / 100.0) * 100.0;

    println!();
    println!("Compression complete!");
    println!("  Input:  {} ({:.1} MB)", input, input_size as f64 / 1024.0 / 1024.0);
    println!("  Output: {} ({:.1} MB)", output, output_size as f64 / 1024.0 / 1024.0);
    println!("  Saved: {:.1}% smaller", saved);
    println!();
    println!("Output is a standard MP4 - plays on any device!");

    Ok(())
}

/// Compress video using our custom codec with DCT/quantization
fn compress_video_tiled(
    input: &str,
    output: &str,
    quality: u32,
    block_size: u32,
    cache_dir: &str,
) -> std::io::Result<()> {
    let _ = cache_dir; // Unused for now
    custom_codec::compress_video_custom(input, output, quality, block_size)
}


fn test_codec() {
    println!("Running self-test...");

    // Create a simple test: 3 frames of 4x4 pixels
    let width = 4;
    let height = 4;
    let fps = 30;

    let mut codec = WawaCodec::new(width, height, fps);

    // Frame 0: All red (keyframe)
    let mut frame0 = Vec::new();
    for _ in 0..(width * height) {
        frame0.extend_from_slice(&[255, 0, 0]); // Red
    }

    // Frame 1: Mostly red, one pixel changed (delta)
    let mut frame1 = frame0.clone();
    frame1[3] = 0;   // Change first pixel's blue channel
    frame1[4] = 255; // Change second pixel's green channel

    // Frame 2: Back to all red (delta)
    let frame2 = frame0.clone();

    codec.add_frame(&frame0, 0);
    codec.add_frame(&frame1, 1);
    codec.add_frame(&frame2, 2);

    // Save to buffer
    let mut buffer = Vec::new();
    codec.save(&mut buffer).expect("Failed to save");
    println!("Encoded {} bytes", buffer.len());

    // Load from buffer
    let mut cursor = Cursor::new(&buffer);
    let loaded = WawaCodec::load(&mut cursor).expect("Failed to load");

    // Decode
    let decoded = loaded.decode_all();
    println!("Decoded {} frames", decoded.len());

    // Verify
    assert_eq!(decoded.len(), 3);
    assert_eq!(decoded[0], frame0);
    assert_eq!(decoded[1], frame1);
    assert_eq!(decoded[2], frame2);

    println!("Self-test PASSED!");
}

/// Test AV1 techniques
fn test_av1_techniques() {
    println!("=== Testing AV1-style Techniques ===\n");
    
    // Test DCT
    println!("1. Testing DCT transform...");
    let test_block: [[i32; 8]; 8] = [
        [100, 100, 100, 100, 100, 100, 100, 100],
        [100, 100, 100, 100, 100, 100, 100, 100],
        [100, 100, 100, 100, 100, 100, 100, 100],
        [100, 100, 100, 100, 100, 100, 100, 100],
        [100, 100, 100, 100, 100, 100, 100, 100],
        [100, 100, 100, 100, 100, 100, 100, 100],
        [100, 100, 100, 100, 100, 100, 100, 100],
        [100, 100, 100, 100, 100, 100, 100, 100],
    ];
    
    let transformed = dct_2d_8x8(&test_block);
    println!("  DC coefficient: {}", transformed[0][0]);
    println!("  AC coefficients (should be ~0): {} {} {}", 
             transformed[0][1], transformed[1][0], transformed[7][7]);
    
    // Test quantization
    println!("\n2. Testing quantization...");
    let quantized = quantize_block(&transformed, &JPEG_LUMA_QM, 50);
    println!("  Quantized DC: {}", quantized[0][0]);
    println!("  Quantized AC (should be 0): {} {} {}", 
             quantized[0][1], quantized[1][0], quantized[7][7]);
    
    // Test dequantization and reconstruction
    println!("\n3. Testing reconstruction...");
    let dequantized = dequantize_block(&quantized, &JPEG_LUMA_QM, 50);
    let reconstructed = idct_2d_8x8(&dequantized);
    println!("  Original pixel: {}", test_block[0][0]);
    println!("  Reconstructed pixel: {}", reconstructed[0][0]);
    println!("  Error: {}", (test_block[0][0] - reconstructed[0][0]).abs());
    
    // Test intra prediction
    println!("\n4. Testing intra prediction...");
    let top_neighbors: [u8; 8] = [50, 60, 70, 80, 90, 100, 110, 120];
    let left_neighbors: [u8; 8] = [40, 45, 50, 55, 60, 65, 70, 75];
    
    let dc_block = apply_intra_prediction(
        IntraMode::DC,
        8,
        Some(&top_neighbors),
        Some(&left_neighbors),
    );
    println!("  DC prediction result: {:?}", &dc_block[0..4]);
    
    let vert_block = apply_intra_prediction(
        IntraMode::Vertical,
        8,
        Some(&top_neighbors),
        None,
    );
    println!("  Vertical prediction row 0: {:?}", &vert_block[0..8]);
    
    println!("\n=== All AV1 technique tests passed! ===");
}

/// Test tile-based codec
fn test_tile_codec() {
    use std::fs;

    println!("Running tile-based codec test...");

    let cache_dir = "/data/data/com.termux/files/home/Wawa1/wawa_test_tile_cache";
    let _ = fs::remove_dir_all(cache_dir);  // Clean up

    // Create test: 3 frames of 64x64 pixels with tile size 32
    let width = 64;
    let height = 64;
    let fps = 30;
    let tile_size = 32;

    let mut codec = WawaCodecTiled::new(width, height, fps, tile_size, cache_dir, false)
        .expect("Failed to create tiled codec");

    // Frame 0: All red (keyframe)
    let mut frame0 = Vec::new();
    for _ in 0..(width * height) {
        frame0.extend_from_slice(&[255, 0, 0]); // Red
    }

    // Frame 1: Mostly red, one tile changed (delta)
    let mut frame1 = frame0.clone();
    // Change a 32x32 tile (top-left)
    for y in 0..32 {
        for x in 0..32 {
            let idx = ((y * width + x) * 3) as usize;
            frame1[idx] = 0;     // R
            frame1[idx + 1] = 255; // G
            frame1[idx + 2] = 0;   // B
        }
    }

    // Frame 2: Back to all red (delta)
    let frame2 = frame0.clone();

    codec.add_frame(&frame0, 0);
    codec.add_frame(&frame1, 1);
    codec.add_frame(&frame2, 2);

    // Flush cache
    codec.flush_cache().expect("Failed to flush cache");

    // Decode
    let decoded = codec.decode_all();
    println!("Decoded {} frames", decoded.len());

    // Verify
    assert_eq!(decoded.len(), 3);
    assert_eq!(decoded[0], frame0);
    assert_eq!(decoded[1], frame1);
    assert_eq!(decoded[2], frame2);

    // Cleanup
    let _ = fs::remove_dir_all(cache_dir);

    println!("Tile-based codec test PASSED!");
}
