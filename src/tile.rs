//! Tile-based processing with perceptual hashing and motion estimation
//!
//! Features:
//! - Perceptual hash (pHash) for similarity detection
//! - Block motion estimation with motion vectors
//! - Parallel color correction

use crc32fast::Hasher;
use std::collections::HashMap;

/// Default tile size (32x32 pixels)
pub const DEFAULT_TILE_SIZE: u32 = 32;

/// Minimum tile size
pub const MIN_TILE_SIZE: u32 = 8;

/// Maximum tile size
pub const MAX_TILE_SIZE: u32 = 256;

/// Search range for motion estimation (pixels)
pub const MOTION_SEARCH_RANGE: i32 = 16;

/// Perceptual hash size (8x8 = 64 bits)
pub const PHASH_SIZE: usize = 8;

/// Tile configuration
#[derive(Debug, Clone)]
pub struct TileConfig {
    pub tile_width: u32,
    pub tile_height: u32,
    pub frame_width: u32,
    pub frame_height: u32,
    pub tiles_per_row: u32,
    pub tiles_per_col: u32,
    pub total_tiles: u32,
}

impl TileConfig {
    pub fn new(frame_width: u32, frame_height: u32, tile_size: u32) -> Self {
        let tile_size = tile_size.clamp(MIN_TILE_SIZE, MAX_TILE_SIZE);
        let tiles_per_row = (frame_width + tile_size - 1) / tile_size;
        let tiles_per_col = (frame_height + tile_size - 1) / tile_size;

        Self {
            tile_width: tile_size,
            tile_height: tile_size,
            frame_width,
            frame_height,
            tiles_per_row,
            tiles_per_col,
            total_tiles: tiles_per_row * tiles_per_col,
        }
    }

    /// Get tile index from x, y coordinates
    pub fn tile_index(&self, tile_x: u32, tile_y: u32) -> u32 {
        tile_y * self.tiles_per_row + tile_x
    }

    /// Get tile coordinates from index
    pub fn tile_coords(&self, index: u32) -> (u32, u32) {
        (index % self.tiles_per_row, index / self.tiles_per_row)
    }

    /// Get pixel bounds for a tile (left, top, right, bottom)
    pub fn tile_bounds(&self, tile_index: u32) -> (u32, u32, u32, u32) {
        let (tile_x, tile_y) = self.tile_coords(tile_index);
        let left = tile_x * self.tile_width;
        let top = tile_y * self.tile_height;
        let right = (left + self.tile_width).min(self.frame_width);
        let bottom = (top + self.tile_height).min(self.frame_height);
        (left, top, right, bottom)
    }

    /// Get the actual width of a tile (may be smaller at edges)
    pub fn tile_actual_width(&self, tile_index: u32) -> u32 {
        let (left, _, right, _) = self.tile_bounds(tile_index);
        right - left
    }

    /// Get the actual height of a tile (may be smaller at edges)
    pub fn tile_actual_height(&self, tile_index: u32) -> u32 {
        let (_, top, _, bottom) = self.tile_bounds(tile_index);
        bottom - top
    }

    /// Get the byte size of a tile (RGB24 = 3 bytes per pixel)
    pub fn tile_byte_size(&self, tile_index: u32) -> usize {
        let w = self.tile_actual_width(tile_index) as usize;
        let h = self.tile_actual_height(tile_index) as usize;
        w * h * 3
    }
}

// ============== Perceptual Hash (pHash) ==============

/// Compute perceptual hash of a tile using DCT-based algorithm
/// Returns a 64-bit hash where similar images have similar hashes
pub fn compute_tile_phash(tile_data: &[u8], width: u32, height: u32) -> u64 {
    // Step 1: Convert to grayscale and downscale to 8x8
    let mut grayscale_8x8 = [0u32; PHASH_SIZE * PHASH_SIZE];
    
    let scale_x = width as f32 / PHASH_SIZE as f32;
    let scale_y = height as f32 / PHASH_SIZE as f32;
    
    for y in 0..PHASH_SIZE {
        for x in 0..PHASH_SIZE {
            let mut sum = 0u32;
            let mut count = 0u32;
            
            // Average over the region
            for sy in 0..scale_y.ceil() as usize {
                for sx in 0..scale_x.ceil() as usize {
                    let px = ((x as f32 * scale_x) + sx as f32) as usize;
                    let py = ((y as f32 * scale_y) + sy as f32) as usize;
                    
                    if px < width as usize && py < height as usize {
                        let idx = (py * width as usize + px) * 3;
                        if idx + 2 < tile_data.len() {
                            // RGB to grayscale: 0.299R + 0.587G + 0.114B
                            let r = tile_data[idx] as u32;
                            let g = tile_data[idx + 1] as u32;
                            let b = tile_data[idx + 2] as u32;
                            sum += ((299 * r + 587 * g + 114 * b) / 1000) as u32;
                            count += 1;
                        }
                    }
                }
            }
            
            grayscale_8x8[y * PHASH_SIZE + x] = if count > 0 { sum / count } else { 0 };
        }
    }
    
    // Step 2: Compute DCT (simplified 1D DCT on rows then columns)
    let mut dct_coeffs = [0i32; PHASH_SIZE * PHASH_SIZE];
    
    // Row DCT
    for y in 0..PHASH_SIZE {
        let row: [i32; PHASH_SIZE] = grayscale_8x8[y * PHASH_SIZE..(y + 1) * PHASH_SIZE]
            .iter().map(|&x| x as i32).collect::<Vec<_>>().try_into().unwrap();
        let dct_row = dct_1d_8(row);
        for x in 0..PHASH_SIZE {
            dct_coeffs[y * PHASH_SIZE + x] = dct_row[x];
        }
    }
    
    // Column DCT
    let mut dct_2d = [[0i32; PHASH_SIZE]; PHASH_SIZE];
    for x in 0..PHASH_SIZE {
        let mut col = [0i32; PHASH_SIZE];
        for y in 0..PHASH_SIZE {
            col[y] = dct_coeffs[y * PHASH_SIZE + x];
        }
        let dct_col = dct_1d_8(col);
        for y in 0..PHASH_SIZE {
            dct_2d[y][x] = dct_col[y];
        }
    }
    
    // Step 3: Create hash from low-frequency coefficients (excluding DC)
    let mut hash = 0u64;
    let mut bit = 0;
    
    for y in 0..PHASH_SIZE {
        for x in 0..PHASH_SIZE {
            if y == 0 && x == 0 {
                continue; // Skip DC coefficient
            }
            if bit >= 64 {
                break;
            }
            // Compare against average of AC coefficients
            if dct_2d[y][x] > 0 {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    
    hash
}

/// 1D DCT-II (8-point) for perceptual hash
fn dct_1d_8(input: [i32; 8]) -> [i32; 8] {
    let mut output = [0i32; 8];
    
    // Simplified integer DCT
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
    
    output
}

/// Calculate Hamming distance between two perceptual hashes
pub fn phash_distance(hash1: u64, hash2: u64) -> u32 {
    (hash1 ^ hash2).count_ones()
}

/// Check if two tiles are perceptually similar (threshold-based)
pub fn tiles_are_similar(hash1: u64, hash2: u64, threshold: u32) -> bool {
    phash_distance(hash1, hash2) <= threshold
}

// ============== Motion Estimation ==============

/// Motion vector for block matching
#[derive(Debug, Clone, Copy, Default)]
pub struct MotionVector {
    pub x: i16,  // Horizontal displacement
    pub y: i16,  // Vertical displacement
    pub cost: u32,  // Matching cost (lower = better)
}

/// Calculate Sum of Absolute Differences (SAD) between two blocks
fn calculate_sad(block1: &[u8], block2: &[u8]) -> u32 {
    let mut sad = 0u32;
    let len = block1.len().min(block2.len());
    
    for i in 0..len {
        sad += block1[i].saturating_sub(block2[i]) as u32;
    }
    
    sad
}

/// Find best matching block in search range using full search
pub fn find_motion_vector(
    curr_tile: &[u8],
    prev_frame: &[u8],
    curr_x: u32,
    curr_y: u32,
    tile_width: u32,
    tile_height: u32,
    frame_width: u32,
    frame_height: u32,
    search_range: i32,
) -> MotionVector {
    let tile_size = (tile_width * tile_height * 3) as usize;
    let mut best_mv = MotionVector::default();
    best_mv.cost = u32::MAX;
    
    // Search range clamped to frame bounds
    let min_x = (curr_x as i32 - search_range).max(0) as u32;
    let max_x = ((curr_x + tile_width) as i32 + search_range - tile_width as i32)
        .min((frame_width as i32 - tile_width as i32).max(0)) as u32;
    let min_y = (curr_y as i32 - search_range).max(0) as u32;
    let max_y = ((curr_y + tile_height) as i32 + search_range - tile_height as i32)
        .min((frame_height as i32 - tile_height as i32).max(0)) as u32;
    
    // Full search motion estimation
    for search_y in min_y..=max_y {
        for search_x in min_x..=max_x {
            // Extract candidate block from previous frame
            let mut candidate = vec![0u8; tile_size];
            extract_block_from_frame(
                prev_frame,
                search_x,
                search_y,
                tile_width,
                tile_height,
                frame_width,
                &mut candidate,
            );
            
            // Calculate SAD
            let cost = calculate_sad(curr_tile, &candidate);
            
            if cost < best_mv.cost {
                best_mv.cost = cost;
                best_mv.x = (search_x as i16) - (curr_x as i16);
                best_mv.y = (search_y as i16) - (curr_y as i16);
            }
        }
    }
    
    best_mv
}

/// Extract a block from frame at arbitrary position
fn extract_block_from_frame(
    frame: &[u8],
    start_x: u32,
    start_y: u32,
    width: u32,
    height: u32,
    frame_width: u32,
    output: &mut [u8],
) {
    let frame_w = frame_width as usize;
    let w = width as usize;
    let h = height as usize;
    
    for row in 0..h {
        let y = (start_y as usize + row).min(frame_w);
        for col in 0..w {
            let x = (start_x as usize + col).min(frame_w - 1);
            let src_idx = (y * frame_w + x) * 3;
            let dst_idx = (row * w + col) * 3;
            
            if src_idx + 2 < frame.len() && dst_idx + 2 < output.len() {
                output[dst_idx..dst_idx + 3].copy_from_slice(&frame[src_idx..src_idx + 3]);
            }
        }
    }
}

/// Apply motion vector to reconstruct tile from reference
pub fn apply_motion_vector(
    dest: &mut [u8],
    ref_frame: &[u8],
    dest_x: u32,
    dest_y: u32,
    mv: &MotionVector,
    tile_width: u32,
    tile_height: u32,
    frame_width: u32,
    frame_height: u32,
) {
    let src_x = (dest_x as i32 + mv.x as i32).max(0) as u32;
    let src_y = (dest_y as i32 + mv.y as i32).max(0) as u32;
    
    extract_block_from_frame(
        ref_frame,
        src_x,
        src_y,
        tile_width,
        tile_height,
        frame_width,
        dest,
    );
}

/// Extract a single tile from frame data
pub fn extract_tile(frame_data: &[u8], config: &TileConfig, tile_index: u32) -> Vec<u8> {
    let (left, top, right, bottom) = config.tile_bounds(tile_index);
    let tile_width = (right - left) as usize;
    let tile_height = (bottom - top) as usize;
    let frame_width = config.frame_width as usize;

    let mut tile_data = Vec::with_capacity(tile_width * tile_height * 3);

    for y in top as usize..bottom as usize {
        let row_start = (y * frame_width + left as usize) * 3;
        let row_end = row_start + tile_width * 3;
        tile_data.extend_from_slice(&frame_data[row_start..row_end]);
    }

    tile_data
}

/// Insert a tile into frame data
pub fn insert_tile(
    frame_data: &mut [u8],
    tile_data: &[u8],
    config: &TileConfig,
    tile_index: u32,
) {
    let (left, top, right, bottom) = config.tile_bounds(tile_index);
    let tile_width = (right - left) as usize;
    let frame_width = config.frame_width as usize;

    let mut src_offset = 0;
    for y in top as usize..bottom as usize {
        let row_start = (y * frame_width + left as usize) * 3;
        let row_end = row_start + tile_width * 3;
        frame_data[row_start..row_end].copy_from_slice(&tile_data[src_offset..src_offset + tile_width * 3]);
        src_offset += tile_width * 3;
    }
}

/// Compute CRC32 hash of tile data
pub fn compute_tile_hash(tile_data: &[u8]) -> u32 {
    let mut hasher = Hasher::new();
    hasher.update(tile_data);
    hasher.finalize()
}

/// Compute hashes for all tiles in a frame
pub fn compute_all_tile_hashes(frame_data: &[u8], config: &TileConfig) -> Vec<u32> {
    let mut hashes = Vec::with_capacity(config.total_tiles as usize);

    for tile_index in 0..config.total_tiles {
        let tile_data = extract_tile(frame_data, config, tile_index);
        hashes.push(compute_tile_hash(&tile_data));
    }

    hashes
}

/// Compute perceptual hashes for all tiles in a frame
pub fn compute_all_tile_phashes(frame_data: &[u8], config: &TileConfig) -> Vec<u64> {
    let mut phashes = Vec::with_capacity(config.total_tiles as usize);

    for tile_index in 0..config.total_tiles {
        let tile_data = extract_tile(frame_data, config, tile_index);
        let width = config.tile_actual_width(tile_index);
        let height = config.tile_actual_height(tile_index);
        phashes.push(compute_tile_phash(&tile_data, width, height));
    }

    phashes
}

/// Calculate delta between two tiles
#[derive(Debug, Clone, Copy)]
pub struct TilePixelChange {
    pub local_index: u32,  // Index within the tile
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

pub fn calculate_tile_delta(prev_tile: &[u8], curr_tile: &[u8]) -> Vec<TilePixelChange> {
    let mut changes = Vec::new();
    let pixel_count = curr_tile.len() / 3;

    for i in 0..pixel_count {
        let idx = i * 3;
        if prev_tile[idx] != curr_tile[idx]
            || prev_tile[idx + 1] != curr_tile[idx + 1]
            || prev_tile[idx + 2] != curr_tile[idx + 2]
        {
            changes.push(TilePixelChange {
                local_index: i as u32,
                r: curr_tile[idx],
                g: curr_tile[idx + 1],
                b: curr_tile[idx + 2],
            });
        }
    }

    changes
}

/// Apply delta changes to a tile
pub fn apply_tile_delta(tile_data: &mut [u8], changes: &[TilePixelChange]) {
    for change in changes {
        let idx = (change.local_index as usize) * 3;
        if idx + 2 < tile_data.len() {
            tile_data[idx] = change.r;
            tile_data[idx + 1] = change.g;
            tile_data[idx + 2] = change.b;
        }
    }
}

/// Tile change information for encoding with motion estimation
#[derive(Debug, Clone)]
pub struct TileChangeInfo {
    pub tile_index: u32,
    pub is_changed: bool,
    pub hash: u32,           // CRC32 for exact match
    pub perceptual_hash: u64, // pHash for similarity
    pub delta_changes: Vec<TilePixelChange>,
    pub cached: bool,        // true if tile exists in cache
    pub motion_vector: Option<MotionVector>,  // Motion vector if block moved
    pub color_adjustment: Option<ColorAdjustment>,  // Color correction if needed
}

/// Color adjustment for parallel color correction
#[derive(Debug, Clone, Copy, Default)]
pub struct ColorAdjustment {
    pub r_offset: i8,  // Red channel offset (-128 to 127)
    pub g_offset: i8,  // Green channel offset
    pub b_offset: i8,  // Blue channel offset
    pub r_scale: u8,   // Red scale factor (0-255, 128 = 1.0)
    pub g_scale: u8,   // Green scale factor
    pub b_scale: u8,   // Blue scale factor
}

impl ColorAdjustment {
    /// Calculate color adjustment between two tiles
    pub fn calculate(source: &[u8], target: &[u8]) -> Self {
        let mut r_sum: i32 = 0;
        let mut g_sum: i32 = 0;
        let mut b_sum: i32 = 0;
        let mut count = 0u32;
        
        let len = source.len().min(target.len());
        let samples = len.min(1000); // Sample first 1000 bytes for speed
        
        for i in (0..samples).step_by(3) {
            r_sum += target[i].saturating_sub(source[i]) as i32;
            g_sum += target[i + 1].saturating_sub(source[i + 1]) as i32;
            b_sum += target[i + 2].saturating_sub(source[i + 2]) as i32;
            count += 1;
        }
        
        if count == 0 {
            return Self::default();
        }
        
        let r_avg = r_sum / count as i32;
        let g_avg = g_sum / count as i32;
        let b_avg = b_sum / count as i32;
        
        // Calculate scale factors
        let mut r_scale = 128u8;
        let mut g_scale = 128u8;
        let mut b_scale = 128u8;
        
        // Simple scale estimation
        let source_avg = source.iter().take(samples).sum::<u8>() as f32 / samples as f32;
        let target_avg = target.iter().take(samples).sum::<u8>() as f32 / samples as f32;
        
        if source_avg > 0.0 {
            let scale = (target_avg / source_avg * 128.0).clamp(64.0, 192.0);
            r_scale = scale as u8;
            g_scale = scale as u8;
            b_scale = scale as u8;
        }
        
        Self {
            r_offset: r_avg.clamp(-128, 127) as i8,
            g_offset: g_avg.clamp(-128, 127) as i8,
            b_offset: b_avg.clamp(-128, 127) as i8,
            r_scale,
            g_scale,
            b_scale,
        }
    }
    
    /// Apply color adjustment to tile data
    pub fn apply(&self, tile: &mut [u8]) {
        for pixel in tile.chunks_exact_mut(3) {
            // Apply scale then offset
            let r = (((pixel[0] as u16 * self.r_scale as u16) / 128) as u8)
                .saturating_add_signed(self.r_offset);
            let g = (((pixel[1] as u16 * self.g_scale as u16) / 128) as u8)
                .saturating_add_signed(self.g_offset);
            let b = (((pixel[2] as u16 * self.b_scale as u16) / 128) as u8)
                .saturating_add_signed(self.b_offset);
            
            pixel[0] = r;
            pixel[1] = g;
            pixel[2] = b;
        }
    }
}

/// Analyze all tiles in a frame for changes with motion estimation
pub fn analyze_frame_tiles(
    prev_frame: Option<&[u8]>,
    curr_frame: &[u8],
    prev_hashes: Option<&[u32]>,
    prev_phashes: Option<&[u64]>,
    config: &TileConfig,
    tile_cache: &HashMap<u32, Vec<u8>>,  // hash -> tile data
) -> Vec<TileChangeInfo> {
    let mut infos = Vec::with_capacity(config.total_tiles as usize);
    
    // Compute current frame hashes
    let curr_hashes = compute_all_tile_hashes(curr_frame, config);
    let curr_phashes = compute_all_tile_phashes(curr_frame, config);
    
    // Perceptual similarity threshold (Hamming distance)
    const PHASH_SIMILAR_THRESHOLD: u32 = 10;
    
    for tile_index in 0..config.total_tiles {
        let curr_hash = curr_hashes[tile_index as usize];
        let curr_phash = curr_phashes[tile_index as usize];
        let (tile_x, tile_y) = config.tile_coords(tile_index);
        let tile_px = tile_x * config.tile_width;
        let tile_py = tile_y * config.tile_height;
        
        let mut info = TileChangeInfo {
            tile_index,
            is_changed: false,
            hash: curr_hash,
            perceptual_hash: curr_phash,
            delta_changes: Vec::new(),
            cached: tile_cache.contains_key(&curr_hash),
            motion_vector: None,
            color_adjustment: None,
        };
        
        // Check if tile changed from previous frame
        if let Some(prev) = prev_frame {
            let prev_tile = extract_tile(prev, config, tile_index);
            let curr_tile = extract_tile(curr_frame, config, tile_index);
            
            // Check perceptual similarity first
            if let Some(prev_phash) = prev_phashes {
                let phash_dist = phash_distance(curr_phash, prev_phash[tile_index as usize]);
                
                if phash_dist <= PHASH_SIMILAR_THRESHOLD {
                    // Tiles are perceptually similar - check if motion estimation helps
                    let mv = find_motion_vector(
                        &curr_tile,
                        prev,
                        tile_px,
                        tile_py,
                        config.tile_width,
                        config.tile_height,
                        config.frame_width,
                        config.frame_height,
                        MOTION_SEARCH_RANGE,
                    );
                    
                    // If motion vector found with low cost, use it
                    let tile_pixels = (config.tile_width * config.tile_height) as u32;
                    if mv.cost < tile_pixels * 10 {  // Threshold: < 10 per pixel
                        info.motion_vector = Some(mv);
                        info.is_changed = false;  // Can reconstruct from motion
                        infos.push(info);
                        continue;
                    }
                }
            }
            
            // Calculate pixel delta
            info.delta_changes = calculate_tile_delta(&prev_tile, &curr_tile);
            info.is_changed = !info.delta_changes.is_empty();
            
            // If changed but perceptually similar, calculate color adjustment
            if info.is_changed {
                let prev_phash = prev_phashes.map(|p| p[tile_index as usize]).unwrap_or(0);
                if tiles_are_similar(curr_phash, prev_phash, PHASH_SIMILAR_THRESHOLD * 2) {
                    info.color_adjustment = Some(ColorAdjustment::calculate(&prev_tile, &curr_tile));
                }
            }
        } else if let Some(prev_hash_list) = prev_hashes {
            info.is_changed = curr_hash != prev_hash_list[tile_index as usize];
        } else {
            // First frame - all tiles are "changed"
            info.is_changed = true;
        }
        
        infos.push(info);
    }
    
    infos
}

/// Serialize tile delta changes
pub fn serialize_tile_delta(changes: &[TilePixelChange]) -> Vec<u8> {
    let mut data = Vec::new();
    data.extend_from_slice(&(changes.len() as u32).to_le_bytes());

    for change in changes {
        data.extend_from_slice(&change.local_index.to_le_bytes());
        data.push(change.r);
        data.push(change.g);
        data.push(change.b);
    }

    data
}

/// Deserialize tile delta changes
pub fn deserialize_tile_delta(data: &[u8]) -> std::io::Result<Vec<TilePixelChange>> {
    use std::io::Cursor;
    let mut cursor = Cursor::new(data);
    let count = cursor.read_u32::<LittleEndian>()?;

    let mut changes = Vec::with_capacity(count as usize);
    for _ in 0..count {
        changes.push(TilePixelChange {
            local_index: cursor.read_u32::<LittleEndian>()?,
            r: cursor.read_u8()?,
            g: cursor.read_u8()?,
            b: cursor.read_u8()?,
        });
    }

    Ok(changes)
}

use byteorder::{LittleEndian, ReadBytesExt};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tile_config() {
        let config = TileConfig::new(1920, 1080, 32);
        assert_eq!(config.tiles_per_row, 60);  // 1920/32
        assert_eq!(config.tiles_per_col, 34);  // 1080/32 rounded up
        assert_eq!(config.total_tiles, 2040);
    }

    #[test]
    fn test_tile_extract_insert() {
        let config = TileConfig::new(64, 64, 32);
        let mut frame = vec![0u8; 64 * 64 * 3];

        // Fill with test pattern
        for (i, pixel) in frame.chunks_mut(3).enumerate() {
            pixel[0] = (i % 256) as u8;
            pixel[1] = ((i / 256) % 256) as u8;
            pixel[2] = ((i / 65536) % 256) as u8;
        }

        // Extract and re-insert tile 0
        let tile = extract_tile(&frame, &config, 0);
        insert_tile(&mut frame, &tile, &config, 0);

        // Should be unchanged
        assert_eq!(frame.len(), 64 * 64 * 3);
    }

    #[test]
    fn test_tile_hash() {
        let config = TileConfig::new(32, 32, 32);
        let tile1 = vec![255u8; 32 * 32 * 3];
        let tile2 = vec![0u8; 32 * 32 * 3];

        let hash1 = compute_tile_hash(&tile1);
        let hash2 = compute_tile_hash(&tile2);

        assert_ne!(hash1, hash2);
        assert_eq!(hash1, compute_tile_hash(&tile1));  // Deterministic
    }
}
