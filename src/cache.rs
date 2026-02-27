//! Tile cache management for persistent storage of inactive tiles
//!
//! Stores tile data on disk indexed by their hash, allowing quick retrieval
//! of unchanged tiles without re-encoding.

use crate::tile::compute_tile_hash;
use bincode;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

/// Magic number for cache metadata file
const CACHE_MAGIC: u32 = 0x54494C45; // "TILE"

/// Cache metadata file format version
const CACHE_VERSION: u32 = 1;

/// Metadata stored in the cache directory
#[derive(Debug, Serialize, Deserialize)]
pub struct CacheMetadata {
    pub magic: u32,
    pub version: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub entries: HashMap<u32, CacheEntry>,  // hash -> entry
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CacheEntry {
    pub file_name: String,
    pub size: u32,
    pub access_count: u32,
    pub last_access: u64,  // timestamp or frame number
}

/// Tile cache for persistent storage of inactive tiles
pub struct TileCache {
    cache_dir: PathBuf,
    tiles_dir: PathBuf,
    metadata_path: PathBuf,
    metadata: CacheMetadata,
    hits: u64,
    misses: u64,
    inserts: u64,
}

impl TileCache {
    /// Create or load a tile cache at the specified directory
    pub fn new(cache_dir: &str, tile_width: u32, tile_height: u32) -> std::io::Result<Self> {
        let cache_dir = PathBuf::from(cache_dir);
        let tiles_dir = cache_dir.join("tiles");
        let metadata_path = cache_dir.join("metadata.bin");

        // Create directories if they don't exist
        fs::create_dir_all(&cache_dir)?;
        fs::create_dir_all(&tiles_dir)?;

        // Load or create metadata
        let metadata = if metadata_path.exists() {
            Self::load_metadata(&metadata_path)?
        } else {
            CacheMetadata {
                magic: CACHE_MAGIC,
                version: CACHE_VERSION,
                tile_width,
                tile_height,
                entries: HashMap::new(),
            }
        };

        // Validate metadata
        if metadata.magic != CACHE_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid cache metadata magic number",
            ));
        }

        if metadata.version != CACHE_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unsupported cache version: {}", metadata.version),
            ));
        }

        Ok(Self {
            cache_dir,
            tiles_dir,
            metadata_path,
            metadata,
            hits: 0,
            misses: 0,
            inserts: 0,
        })
    }

    /// Load metadata from file
    fn load_metadata(path: &Path) -> std::io::Result<CacheMetadata> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        bincode::deserialize_from(reader).map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Failed to deserialize metadata: {}", e),
            )
        })
    }

    /// Save metadata to file
    fn save_metadata(&self) -> std::io::Result<()> {
        let file = File::create(&self.metadata_path)?;
        let writer = BufWriter::new(file);
        bincode::serialize_into(writer, &self.metadata).map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::Other,
                format!("Failed to serialize metadata: {}", e),
            )
        })
    }

    /// Check if a tile exists in the cache
    pub fn contains(&self, tile_data: &[u8]) -> bool {
        let hash = compute_tile_hash(tile_data);
        self.contains_hash(hash)
    }

    /// Check if a hash exists in the cache
    pub fn contains_hash(&self, hash: u32) -> bool {
        self.metadata.entries.contains_key(&hash)
    }

    /// Get a tile from the cache
    pub fn get(&mut self, tile_data: &[u8]) -> Option<Vec<u8>> {
        let hash = compute_tile_hash(tile_data);
        self.get_by_hash(hash)
    }

    /// Get a tile by its hash
    pub fn get_by_hash(&mut self, hash: u32) -> Option<Vec<u8>> {
        if let Some(entry) = self.metadata.entries.get_mut(&hash) {
            let tile_path = self.tiles_dir.join(&entry.file_name);
            match fs::read(&tile_path) {
                Ok(data) => {
                    self.hits += 1;
                    entry.access_count += 1;
                    entry.last_access = self.hits;
                    Some(data)
                }
                Err(_) => {
                    self.misses += 1;
                    None
                }
            }
        } else {
            self.misses += 1;
            None
        }
    }

    /// Insert a tile into the cache
    pub fn insert(&mut self, tile_data: &[u8]) -> std::io::Result<()> {
        let hash = compute_tile_hash(tile_data);

        // Don't insert if already exists
        if self.metadata.entries.contains_key(&hash) {
            return Ok(());
        }

        // Generate file name from hash
        let file_name = format!("{:08x}.tile", hash);
        let tile_path = self.tiles_dir.join(&file_name);

        // Write tile data
        let mut file = File::create(&tile_path)?;
        file.write_all(tile_data)?;
        file.flush()?;

        // Update metadata
        self.metadata.entries.insert(
            hash,
            CacheEntry {
                file_name,
                size: tile_data.len() as u32,
                access_count: 1,
                last_access: self.inserts,
            },
        );

        self.inserts += 1;

        // Save metadata periodically (every 100 inserts)
        if self.inserts % 100 == 0 {
            self.save_metadata()?;
        }

        Ok(())
    }

    /// Get multiple tiles by their hashes
    pub fn get_multiple(&mut self, hashes: &[u32]) -> std::io::Result<HashMap<u32, Vec<u8>>> {
        let mut result = HashMap::new();

        for &hash in hashes {
            if let Some(tile_data) = self.get_by_hash(hash) {
                result.insert(hash, tile_data);
            }
        }

        Ok(result)
    }

    /// Remove tiles that haven't been accessed recently
    pub fn prune(&mut self, max_age: u64) -> std::io::Result<usize> {
        let mut removed = 0;
        let mut to_remove = HashSet::new();

        // Find old entries
        for (&hash, entry) in &self.metadata.entries {
            if self.inserts.saturating_sub(entry.last_access) > max_age {
                to_remove.insert(hash);
            }
        }

        // Remove files and entries
        for hash in &to_remove {
            if let Some(entry) = self.metadata.entries.remove(hash) {
                let tile_path = self.tiles_dir.join(&entry.file_name);
                let _ = fs::remove_file(&tile_path);
                removed += 1;
            }
        }

        // Save updated metadata
        self.save_metadata()?;

        Ok(removed)
    }

    /// Get cache statistics
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            total_tiles: self.metadata.entries.len(),
            total_size: self
                .metadata
                .entries
                .values()
                .map(|e| e.size as u64)
                .sum(),
            hits: self.hits,
            misses: self.misses,
            inserts: self.inserts,
            hit_rate: if self.hits + self.misses > 0 {
                self.hits as f64 / (self.hits + self.misses) as f64
            } else {
                0.0
            },
        }
    }

    /// Clear all cached tiles
    pub fn clear(&mut self) -> std::io::Result<()> {
        // Remove all tile files
        if self.tiles_dir.exists() {
            for entry in fs::read_dir(&self.tiles_dir)? {
                let entry = entry?;
                let _ = fs::remove_file(entry.path());
            }
        }

        // Clear metadata
        self.metadata.entries.clear();
        self.save_metadata()?;

        Ok(())
    }

    /// Get the cache directory path
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Flush metadata to disk
    pub fn flush(&mut self) -> std::io::Result<()> {
        self.save_metadata()
    }
}

impl Drop for TileCache {
    fn drop(&mut self) {
        let _ = self.save_metadata();
    }
}

/// Cache statistics
#[derive(Debug, Clone)]
pub struct CacheStats {
    pub total_tiles: usize,
    pub total_size: u64,
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub hit_rate: f64,
}

impl std::fmt::Display for CacheStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Tile Cache Statistics:")?;
        writeln!(f, "  Total tiles: {}", self.total_tiles)?;
        writeln!(f, "  Total size: {:.2} KB", self.total_size as f64 / 1024.0)?;
        writeln!(f, "  Hits: {}", self.hits)?;
        writeln!(f, "  Misses: {}", self.misses)?;
        writeln!(f, "  Inserts: {}", self.inserts)?;
        writeln!(f, "  Hit rate: {:.1}%", self.hit_rate * 100.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_cache_basic() {
        let cache_dir = "/data/data/com.termux/files/home/Wawa1/wawa_test_cache";
        let _ = fs::remove_dir_all(cache_dir);  // Clean up from previous runs

        let mut cache = TileCache::new(cache_dir, 32, 32).unwrap();

        let tile1 = vec![255u8; 32 * 32 * 3];
        let tile2 = vec![0u8; 32 * 32 * 3];

        // Insert tiles
        cache.insert(&tile1).unwrap();
        cache.insert(&tile2).unwrap();

        // Check existence
        assert!(cache.contains(&tile1));
        assert!(cache.contains(&tile2));

        // Retrieve tiles
        let retrieved1 = cache.get(&tile1).unwrap();
        let retrieved2 = cache.get(&tile2).unwrap();

        assert_eq!(tile1, retrieved1);
        assert_eq!(tile2, retrieved2);

        // Check stats
        let stats = cache.stats();
        assert_eq!(stats.total_tiles, 2);
        assert_eq!(stats.hits, 2);

        // Cleanup
        let _ = fs::remove_dir_all(cache_dir);
    }

    #[test]
    fn test_cache_persistence() {
        let cache_dir = "/data/data/com.termux/files/home/Wawa1/wawa_test_cache2";
        let _ = fs::remove_dir_all(cache_dir);

        // Create cache and insert tile
        {
            let mut cache = TileCache::new(cache_dir, 32, 32).unwrap();
            let tile = vec![128u8; 32 * 32 * 3];
            cache.insert(&tile).unwrap();
            // Cache is dropped here, should save metadata
        }

        // Load cache again
        {
            let mut cache = TileCache::new(cache_dir, 32, 32).unwrap();
            let tile = vec![128u8; 32 * 32 * 3];
            assert!(cache.contains(&tile));
            let retrieved = cache.get(&tile).unwrap();
            assert_eq!(tile, retrieved);
        }

        // Cleanup
        let _ = fs::remove_dir_all(cache_dir);
    }
}
