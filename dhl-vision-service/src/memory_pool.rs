use opencv::core::{Mat, CV_8UC3};
use slotmap::{DefaultKey, SlotMap};
use std::sync::{Arc, Mutex};
use tracing::debug;

type MatPool = SlotMap<DefaultKey, Option<Mat>>;

pub struct MatMemoryPool {
    pool: Arc<Mutex<MatPool>>,
    width: i32,
    height: i32,
    channels: i32,
}

impl MatMemoryPool {
    pub fn new(width: i32, height: i32, channels: i32, initial_size: usize) -> Self {
        let mut pool = SlotMap::with_capacity(initial_size);
        for _ in 0..initial_size {
            // Pre-allocate mats with the expected size
            let mat = Mat::new_rows_cols_with_default(
                height,
                width,
                if channels == 3 {
                    CV_8UC3
                } else {
                    opencv::core::CV_8UC1
                },
                opencv::core::Scalar::new(0.0, 0.0, 0.0, 0.0),
            )
            .ok();
            pool.insert(mat);
        }

        debug!(
            "Initialized Mat memory pool with {} buffers ({}x{}x{})",
            initial_size, width, height, channels
        );

        Self {
            pool: Arc::new(Mutex::new(pool)),
            width,
            height,
            channels,
        }
    }

    /// Get a mat from the pool (or create new if pool is empty)
    pub fn acquire(&self) -> (DefaultKey, Mat) {
        let mut pool = self.pool.lock().unwrap();

        // Try to find an available mat
        for (key, mat_opt) in pool.iter_mut() {
            if let Some(mat) = mat_opt.take() {
                return (key, mat);
            }
        }

        // Pool is empty, create new mat
        debug!("Mat pool exhausted, creating new buffer");
        let new_mat = Mat::new_rows_cols_with_default(
            self.height,
            self.width,
            if self.channels == 3 {
                CV_8UC3
            } else {
                opencv::core::CV_8UC1
            },
            opencv::core::Scalar::new(0.0, 0.0, 0.0, 0.0),
        )
        .unwrap_or_else(|_| {
            // Fallback to default mat if allocation fails
            Mat::default()
        });

        let key = pool.insert(Some(new_mat.clone()));
        (key, new_mat)
    }

    /// Return a mat to the pool
    pub fn release(&self, key: DefaultKey, mut mat: Mat) {
        // Reset mat to expected size if needed
        if mat.cols() != self.width || mat.rows() != self.height {
            let _ = mat.create(
                self.height,
                self.width,
                if self.channels == 3 {
                    CV_8UC3
                } else {
                    opencv::core::CV_8UC1
                },
            );
        }

        let mut pool = self.pool.lock().unwrap();
        if let Some(slot) = pool.get_mut(key) {
            *slot = Some(mat);
        }
    }

    /// Get current pool stats
    pub fn stats(&self) -> (usize, usize) {
        let pool = self.pool.lock().unwrap();
        let total = pool.len();
        let available = pool.values().filter(|m| m.is_some()).count();
        (total, available)
    }
}
