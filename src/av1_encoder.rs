//! AV1 encoder with tile-based optimization + downscaling

use crate::tile::{TileConfig, extract_tile, insert_tile, compute_tile_phash, phash_distance};
use std::fs::{self, File};
use std::io::Write;
use std::process::Command;

/// Encode frames with tile deduplication + downscaling
pub fn encode_to_av1(
    output_path: &str,
    width: u32,
    height: u32,
    fps: u32,
    frames: &[Vec<u8>],
    quality: u32,
    speed: u32,
    input_path: &str,
) -> std::io::Result<()> {
    println!("=== WAWA CODEC - BALANCED ===");
    println!("Resolution: {}x{} @ {}fps", width, height, fps);
    println!("Frames: {}", frames.len());
    println!();
    
    let tile_size = 64u32;
    let tile_config = TileConfig::new(width, height, tile_size);
    println!("Tile config: {}x{} tiles ({} total)", 
             tile_config.tile_width, tile_config.tile_height, tile_config.total_tiles);
    
    let crf = ((quality as f32 / 255.0) * 50.0 + 13.0).round() as u32;
    let crf = crf.max(0).min(63);
    
    println!();
    println!("Processing with tile deduplication...");
    process_frames(frames, &tile_config, output_path, width, height, fps, crf, speed, input_path)?;
    
    Ok(())
}

/// Process frames with tile deduplication (no buggy palette)
fn process_frames(
    frames: &[Vec<u8>],
    tile_config: &TileConfig,
    output_path: &str,
    width: u32,
    height: u32,
    fps: u32,
    crf: u32,
    speed: u32,
    input_path: &str,
) -> std::io::Result<()> {
    let temp_dir = "/data/data/com.termux/files/home/Wawa1/wawa_temp";
    fs::create_dir_all(temp_dir)?;
    
    let mut prev_frame: Option<Vec<u8>> = None;
    let mut prev_phashes: Vec<u64> = vec![0; tile_config.total_tiles as usize];
    
    let frame_size = (width * height * 3) as usize;
    let mut output_frame = vec![0u8; frame_size];
    
    let mut similar_count = 0u64;
    let mut changed_count = 0u64;
    
    for (frame_idx, frame) in frames.iter().enumerate() {
        let is_keyframe = frame_idx == 0 || frame_idx % 30 == 0;
        
        // Compute hashes for current frame
        let mut curr_phashes: Vec<u64> = vec![0; tile_config.total_tiles as usize];
        for tile_idx in 0..tile_config.total_tiles {
            let tile_data = extract_tile(frame, tile_config, tile_idx);
            let w = tile_config.tile_actual_width(tile_idx);
            let h = tile_config.tile_actual_height(tile_idx);
            let phash = compute_tile_phash(&tile_data, w, h);
            curr_phashes[tile_idx as usize] = phash;
        }
        
        // Process each tile - compare to same position in previous frame
        for tile_idx in 0..tile_config.total_tiles {
            if is_keyframe || prev_frame.is_none() {
                // Keyframe - store full tile
                let tile_data = extract_tile(frame, tile_config, tile_idx);
                insert_tile(&mut output_frame, &tile_data, tile_config, tile_idx);
                changed_count += 1;
            } else {
                // Compare hash to same position in previous frame
                let phash_dist = phash_distance(curr_phashes[tile_idx as usize], prev_phashes[tile_idx as usize]);
                
                if phash_dist <= 10 {
                    // Similar - copy from previous frame at SAME position
                    let prev_tile = extract_tile(prev_frame.as_ref().unwrap(), tile_config, tile_idx);
                    insert_tile(&mut output_frame, &prev_tile, tile_config, tile_idx);
                    similar_count += 1;
                } else {
                    // Changed - use current tile
                    let tile_data = extract_tile(frame, tile_config, tile_idx);
                    insert_tile(&mut output_frame, &tile_data, tile_config, tile_idx);
                    changed_count += 1;
                }
            }
        }
        
        // Write frame to temp
        let path = format!("{}/frame_{:06}.raw", temp_dir, frame_idx + 1);
        let mut f = File::create(&path)?;
        f.write_all(&output_frame)?;
        
        // Update previous
        prev_frame = Some(frame.clone());
        prev_phashes = curr_phashes;
        
        // Progress
        if (frame_idx + 1) % 20 == 0 || frame_idx == frames.len() - 1 {
            let pct = (frame_idx + 1) * 100 / frames.len();
            let total = similar_count + changed_count;
            let sim_pct = if total > 0 { similar_count as f64 / total as f64 * 100.0 } else { 0.0 };
            println!("  Frame {}/{} ({}%) - similar: {} ({:.1}%), changed: {}", 
                     frame_idx + 1, frames.len(), pct, similar_count, sim_pct, changed_count);
        }
    }
    
    let total = similar_count + changed_count;
    let sim_pct = if total > 0 { similar_count as f64 / total as f64 * 100.0 } else { 0.0 };
    println!();
    println!("Tile stats: {} similar ({:.1}%), {} changed", similar_count, sim_pct, changed_count);
    
    // Encode with AV1 + audio + downscaling + YUV410
    println!();
    println!("Encoding with AV1 (CRF {}) + downscale + YUV410p + AAC...", crf);
    
    // Use scale filter for 1080p -> 720p downscaling
    let scale_filter = if width >= 1080 && height >= 1920 {
        "scale=720:1280:flags=bilinear"
    } else {
        "scale=iw:ih:flags=bilinear"
    };
    
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-f", "image2",
        "-framerate", &fps.to_string(),
        "-video_size", &format!("{}x{}", width, height),
        "-pixel_format", "rgb24",
        "-i", &format!("{}/frame_%06d.raw", temp_dir),
        "-i", input_path,
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-vf", scale_filter,
        "-c:v", "libaom-av1",
        "-crf", &crf.to_string(),
        "-cpu-used", &speed.to_string(),
        "-pix_fmt", "yuv420p",  // Most compatible
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",  // Faster seeking
        output_path,
    ]);
    
    let status = cmd.status()?;
    
    if !status.success() {
        return Err(std::io::Error::new(std::io::ErrorKind::Other, "AV1 encoding failed"));
    }
    
    if let Ok(meta) = fs::metadata(output_path) {
        println!();
        println!("✓ Encoding complete!");
        println!("Output: {} ({:.1} KB)", output_path, meta.len() as f64 / 1024.0);
    }
    
    let _ = fs::remove_dir_all(temp_dir);
    
    Ok(())
}
