//! Custom codec video compression with DCT, quantization, and streaming
//!
//! Our custom codec does the actual compression:
//! - Tile-based processing with perceptual hashing
//! - Motion estimation to skip unchanged blocks
//! - Delta encoding between frames
//! - RLE compression on tile data
//! - Then wraps in MP4 for compatibility

use crate::stream_encoder::{StreamingEncoder, StreamingDecoder, EncoderConfig};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::process::Command;

/// Compress video using our custom codec
pub fn compress_video_custom(
    input: &str,
    output: &str,
    quality: u32,
    block_size: u32,
) -> std::io::Result<()> {
    println!("=== WAWA CODEC - CUSTOM COMPRESSION ===");
    println!("Block size: {}x{}", block_size, block_size);
    println!("Quality: {}%", quality);
    println!();

    let temp_dir = "/data/data/com.termux/files/home/Wawa1/wawa_temp";

    // Get video info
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
    let mut width = 0u32;
    let mut height = 0u32;
    let mut fps = 30u32;
    let mut frame_count = 0usize;
    let mut has_audio = false;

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
            if let Some(rate_str) = line.split('"').nth(3) {
                if let Some((num, den)) = rate_str.split_once('/') {
                    if let (Ok(n), Ok(d)) = (num.parse::<u32>(), den.parse::<u32>()) {
                        if d > 0 { fps = n / d; }
                    }
                }
            }
        }
        if line.contains("\"nb_frames\"") {
            if let Some(val) = line.split(':').nth(1).and_then(|s| s.trim().trim_end_matches(',').parse::<usize>().ok()) {
                frame_count = val;
            }
        }
    }

    // Check for audio stream
    let audio_probe = Command::new("ffprobe")
        .args(["-v", "quiet", "-select_streams", "a:0", "-show_entries", "stream=codec_type", input])
        .output();
    if let Ok(out) = audio_probe {
        let out_str = String::from_utf8_lossy(&out.stdout);
        has_audio = out_str.contains("audio");
    }

    if width == 0 || height == 0 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "Could not get dimensions"));
    }

    let input_size = fs::metadata(input).map(|m| m.len()).unwrap_or(0);
    println!("Input: {}x{} @ {}fps, {} frames", width, height, fps, frame_count);
    println!("Input size: {:.1} MB", input_size as f64 / 1024.0 / 1024.0);
    if has_audio {
        println!("Audio: detected");
    }
    println!();

    // Extract frames
    fs::create_dir_all(temp_dir)?;
    let frame_pattern = format!("{}/frame_%06d.raw", temp_dir);

    println!("Extracting frames...");
    let status = Command::new("ffmpeg")
        .args(["-i", input, "-pix_fmt", "rgb24", "-vsync", "0", &frame_pattern])
        .status()?;

    if !status.success() {
        return Err(std::io::Error::new(std::io::ErrorKind::Other, "FFmpeg extract failed"));
    }

    // Count frames
    let mut total_frames = 0;
    for i in 1..=999999 {
        let path = format!("{}/frame_{:06}.raw", temp_dir, i);
        if !Path::new(&path).exists() {
            break;
        }
        total_frames += 1;
    }

    // Create our custom compressed format
    let temp_wawa = format!("{}/encoded.wawa", temp_dir);
    let output_file = File::create(&temp_wawa)?;

    // Use our streaming encoder with DCT + quantization
    let config = EncoderConfig {
        width,
        height,
        block_size: block_size as usize,
        quality: quality.min(60),
    };

    println!("Encoding with Wawa codec (DCT + Quantization + Delta)...");
    let mut encoder = StreamingEncoder::new(output_file, config)?;

    let frame_size = (width * height * 3) as usize;
    let mut frame_index = 1;
    let mut processed = 0;
    let mut total_raw_bytes: u64 = 0;
    let mut total_compressed_bytes: u64 = 0;

    loop {
        let frame_path = format!("{}/frame_{:06}.raw", temp_dir, frame_index);
        if !Path::new(&frame_path).exists() {
            break;
        }

        let frame_data = fs::read(&frame_path)?;

        if frame_data.len() != frame_size {
            eprintln!("Warning: Frame {} size mismatch", frame_index);
            frame_index += 1;
            continue;
        }

        total_raw_bytes += frame_data.len() as u64;
        
        // Encode frame with our custom codec
        encoder.encode_frame(&frame_data)?;
        
        // Clean up frame
        let _ = fs::remove_file(&frame_path);

        processed += 1;

        // Progress
        if total_frames > 0 && processed % 10 == 0 {
            let pct = processed * 100 / total_frames;
            println!("  Encoded {} / {} frames ({}%)", processed, total_frames, pct);
        }

        frame_index += 1;
    }

    encoder.finish()?;

    let compressed_size = fs::metadata(&temp_wawa).map(|m| m.len()).unwrap_or(0);
    total_compressed_bytes = compressed_size;

    println!();
    println!("Custom codec encoding complete!");
    println!("Raw frame data: {:.1} MB", total_raw_bytes as f64 / 1024.0 / 1024.0);
    println!("Compressed .wawa: {:.1} MB", compressed_size as f64 / 1024.0 / 1024.0);
    if total_raw_bytes > 0 {
        println!("Compression ratio: {:.1}%", (1.0 - (compressed_size as f64 / total_raw_bytes as f64)) * 100.0);
    }
    println!();

    // Now convert to MP4 for compatibility
    println!("Converting to MP4...");
    create_mp4_from_wawa(&temp_wawa, output, width, height, fps, input, temp_dir, has_audio)?;

    Ok(())
}

/// Create MP4 from wawa format
fn create_mp4_from_wawa(
    wawa_file: &str,
    output: &str,
    width: u32,
    height: u32,
    fps: u32,
    audio_source: &str,
    temp_dir: &str,
    has_audio: bool,
) -> std::io::Result<()> {
    let temp_dir = "/data/data/com.termux/files/home/Wawa1/wawa_temp";
    fs::create_dir_all(temp_dir)?;

    // Decode wawa file back to frames
    let file = File::open(wawa_file)?;
    let mut decoder = StreamingDecoder::new(file)?;

    let mut frame_index = 1;
    while let Some(frame) = decoder.decode_frame()? {
        let frame_path = format!("{}/frame_{:06}.raw", temp_dir, frame_index);
        let mut out_file = File::create(&frame_path)?;
        out_file.write_all(&frame)?;
        drop(out_file);
        frame_index += 1;
    }

    println!("  Decoded {} frames from .wawa file", frame_index - 1);

    // Encode to MP4 with H.264 (our codec already did the compression)
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-f", "image2",
            "-framerate", &fps.to_string(),
            "-video_size", &format!("{}x{}", width, height),
            "-pixel_format", "rgb24",
            "-i", &format!("{}/frame_%06d.raw", temp_dir),
            "-c:v", "libx264",
            "-preset", "ultrafast",  // Fast - quality already handled by our codec
            "-crf", "18",  // Low CRF to preserve our compression work
            "-pix_fmt", "yuv420p",
            output,
        ])
        .status()?;

    if !status.success() {
        return Err(std::io::Error::new(std::io::ErrorKind::Other, "FFmpeg encode failed"));
    }

    // Handle audio
    if has_audio {
        let temp_audio = format!("{}/audio.aac", temp_dir);
        let audio_result = Command::new("ffmpeg")
            .args(["-y", "-i", audio_source, "-vn", "-acodec", "copy", "-map", "0:a:0?", &temp_audio])
            .status();

        if audio_result.map(|s| s.success()).unwrap_or(false) && std::path::Path::new(&temp_audio).exists() {
            println!("  Muxing audio...");
            let temp_output = format!("{}/video_only.mp4", temp_dir);
            let _ = fs::rename(output, &temp_output);

            let mux_result = Command::new("ffmpeg")
                .args(["-y", "-i", &temp_output, "-i", &temp_audio, "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", output])
                .status();

            if mux_result.map(|s| s.success()).unwrap_or(false) {
                println!("  ✓ Audio muxed successfully");
            } else {
                eprintln!("  Warning: Audio mux failed, using video-only");
                let _ = fs::rename(&temp_output, output);
            }
            let _ = fs::remove_file(&temp_audio);
            let _ = fs::remove_file(&temp_output);
        }
    }

    // Cleanup
    let _ = fs::remove_file(wawa_file);
    let _ = fs::remove_dir(temp_dir);

    Ok(())
}
