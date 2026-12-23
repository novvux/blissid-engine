// SPDX-License-Identifier: GPL-3.0-or-later
//! Deterministic vector math: normalization, distances, PCA and whitening.
#![allow(clippy::needless_range_loop)] // The loops mirror the Kotlin indices on purpose.

use std::cmp::Ordering;

use indexmap::IndexMap;

use crate::constants::{
    MAHALANOBIS_RIDGE, PCA_COMPONENT_COUNT, PCA_CONVERGENCE, PCA_JACOBI_SWEEPS,
};
use crate::types::FeatureEntry;

/// A feature vector with its Euclidean norm precomputed.
#[derive(Debug, Clone, PartialEq)]
pub struct RecommendationVector {
    /// Raw components.
    pub values: Vec<f32>,
    /// L2 norm, accumulated in `f64`.
    pub norm_sqrt: f64,
}

impl RecommendationVector {
    /// Computes the norm in the same order as the Kotlin implementation.
    #[must_use]
    pub fn of(values: Vec<f32>) -> Self {
        let mut squared_norm = 0.0;
        for value in &values {
            let double_value = f64::from(*value);
            squared_norm += double_value * double_value;
        }
        Self {
            values,
            norm_sqrt: squared_norm.sqrt(),
        }
    }
}

/// Per-dimension z-score normalization.
///
/// Dimensions missing from a vector are ignored for the mean/std, then filled
/// with the mean (i.e. normalized to zero). Dimensions with zero standard
/// deviation normalize to zero.
#[must_use]
pub fn normalize_vectors(entries: &[FeatureEntry]) -> IndexMap<i64, Vec<f32>> {
    let analyzed: Vec<(&FeatureEntry, &Vec<f32>)> = entries
        .iter()
        .filter_map(|entry| entry.features.as_ref().map(|features| (entry, features)))
        .collect();
    let mut result = IndexMap::new();
    if analyzed.is_empty() {
        return result;
    }
    let feature_count = analyzed
        .iter()
        .map(|(_, features)| features.len())
        .max()
        .unwrap_or(0);
    if feature_count == 0 {
        return result;
    }
    let mut means = vec![0.0f64; feature_count];
    let mut counts = vec![0usize; feature_count];
    for (_, features) in &analyzed {
        for i in 0..feature_count {
            if let Some(value) = features.get(i) {
                means[i] += f64::from(*value);
                counts[i] += 1;
            }
        }
    }
    for i in 0..feature_count {
        if counts[i] != 0 {
            means[i] /= counts[i] as f64;
        }
    }
    let mut squared_deviations = vec![0.0f64; feature_count];
    for (_, features) in &analyzed {
        for i in 0..feature_count {
            if let Some(value) = features.get(i) {
                let deviation = f64::from(*value) - means[i];
                squared_deviations[i] += deviation * deviation;
            }
        }
    }
    let stds: Vec<f64> = (0..feature_count)
        .map(|i| {
            if counts[i] == 0 {
                0.0
            } else {
                (squared_deviations[i] / counts[i] as f64).sqrt()
            }
        })
        .collect();
    for (entry, features) in analyzed {
        let normalized = (0..feature_count)
            .map(|i| {
                let value = features.get(i).map_or(0.0, |v| f64::from(*v));
                let std = stds[i];
                let normalized_value = if counts[i] == 0 || std == 0.0 {
                    0.0
                } else {
                    (value - means[i]) / std
                };
                normalized_value as f32
            })
            .collect();
        result.insert(entry.track_id, normalized);
    }
    result
}

/// Euclidean distance over the common prefix. The subtraction happens in
/// `f32` before widening, matching Kotlin's `(a[i] - b[i]).toDouble()`.
#[must_use]
pub fn euclidean_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0;
    for i in 0..a.len().min(b.len()) {
        let deviation = f64::from(a[i] - b[i]);
        sum += deviation * deviation;
    }
    sum.sqrt()
}

/// Cosine distance, including the shorter-vector fallback of the Kotlin code.
#[must_use]
pub fn cosine_distance(a: &RecommendationVector, b: &RecommendationVector) -> f64 {
    let length = a.values.len().min(b.values.len());
    let mut dot = 0.0;
    if a.values.len() == b.values.len() {
        for i in 0..length {
            dot += f64::from(a.values[i]) * f64::from(b.values[i]);
        }
        let magnitude = a.norm_sqrt * b.norm_sqrt;
        if magnitude == 0.0 {
            return f64::MAX;
        }
        let similarity = (dot / magnitude).clamp(-1.0, 1.0);
        return 1.0 - similarity;
    }
    let mut norm_a = 0.0;
    let mut norm_b = 0.0;
    for i in 0..length {
        let x = f64::from(a.values[i]);
        let y = f64::from(b.values[i]);
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let magnitude = norm_a.sqrt() * norm_b.sqrt();
    if magnitude == 0.0 {
        return f64::MAX;
    }
    let similarity = (dot / magnitude).clamp(-1.0, 1.0);
    1.0 - similarity
}

/// Squared Euclidean distance used by k-means, over the common prefix.
#[must_use]
pub fn squared_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0;
    for i in 0..a.len().min(b.len()) {
        let difference = f64::from(a[i] - b[i]);
        sum += difference * difference;
    }
    sum
}

/// Means and covariance matrix of a normalized feature map.
#[derive(Debug, Clone, PartialEq)]
pub struct CenteredCovariance {
    pub means: Vec<f64>,
    pub matrix: Vec<Vec<f64>>,
}

/// Mean-centers the vectors and returns their (population) covariance matrix.
#[must_use]
pub fn centered_covariance(normalized: &IndexMap<i64, Vec<f32>>) -> Option<CenteredCovariance> {
    let first = normalized.values().next()?;
    let dim = first.len();
    let count = normalized.len();
    let mut means = vec![0.0f64; dim];
    for vector in normalized.values() {
        for i in 0..dim {
            means[i] += vector.get(i).map_or(0.0, |v| f64::from(*v));
        }
    }
    for mean in &mut means {
        *mean /= count as f64;
    }
    let mut matrix = vec![vec![0.0f64; dim]; dim];
    for vector in normalized.values() {
        let centered: Vec<f64> = (0..dim)
            .map(|i| vector.get(i).map_or(0.0, |v| f64::from(*v)) - means[i])
            .collect();
        for i in 0..dim {
            for j in 0..dim {
                matrix[i][j] += centered[i] * centered[j];
            }
        }
    }
    for i in 0..dim {
        for j in 0..dim {
            matrix[i][j] /= count as f64;
        }
    }
    Some(CenteredCovariance { means, matrix })
}

/// Projects normalized vectors onto their top `component_count` principal
/// components with the compact Jacobi eigensolver.
#[must_use]
pub fn pca_project(
    normalized: &IndexMap<i64, Vec<f32>>,
    component_count: usize,
) -> Option<IndexMap<i64, Vec<f32>>> {
    if normalized.is_empty() {
        return None;
    }
    let CenteredCovariance { means, mut matrix } = centered_covariance(normalized)?;
    let dim = matrix.len();

    // Jacobi rotation sweeps. Afterwards the diagonal holds the eigenvalues
    // and the columns of `v` the corresponding eigenvectors.
    let mut v = vec![vec![0.0f64; dim]; dim];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _sweep in 0..PCA_JACOBI_SWEEPS {
        let mut p: isize = -1;
        let mut q: isize = -1;
        let mut max_off = 0.0;
        for i in 0..dim {
            for j in (i + 1)..dim {
                let a = matrix[i][j].abs();
                if a > max_off {
                    max_off = a;
                    p = i as isize;
                    q = j as isize;
                }
            }
        }
        if p < 0 || max_off < PCA_CONVERGENCE {
            break;
        }
        let (p, q) = (p as usize, q as usize);
        let phi = 0.5 * f64::atan2(2.0 * matrix[p][q], matrix[q][q] - matrix[p][p]);
        let c = phi.cos();
        let s = phi.sin();
        let app = matrix[p][p];
        let aqq = matrix[q][q];
        let apq = matrix[p][q];
        for k in 0..dim {
            let akp = matrix[k][p];
            let akq = matrix[k][q];
            matrix[k][p] = c * akp - s * akq;
            matrix[k][q] = s * akp + c * akq;
        }
        matrix[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        matrix[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        matrix[p][q] = 0.0;
        matrix[q][p] = 0.0;
        for k in 0..dim {
            matrix[p][k] = matrix[k][p];
            matrix[q][k] = matrix[k][q];
            let vkp = v[k][p];
            let vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }

    let mut selected: Vec<usize> = (0..dim).collect();
    // Stable sort: equal eigenvalues keep the ascending index order.
    selected.sort_by(|&a, &b| {
        matrix[b][b]
            .partial_cmp(&matrix[a][a])
            .unwrap_or(Ordering::Equal)
    });
    selected.truncate(component_count.min(dim));
    Some(
        normalized
            .iter()
            .map(|(id, vector)| {
                let projected = (0..selected.len())
                    .map(|component_index| {
                        let k = selected[component_index];
                        let mut projection = 0.0;
                        for i in 0..dim {
                            projection +=
                                (vector.get(i).map_or(0.0, |v| f64::from(*v)) - means[i]) * v[i][k];
                        }
                        projection as f32
                    })
                    .collect();
                (*id, projected)
            })
            .collect(),
    )
}

/// Whitens normalized vectors with the inverse covariance (ridge regularized).
#[must_use]
pub fn mahalanobis_whitening(
    normalized: &IndexMap<i64, Vec<f32>>,
) -> Option<IndexMap<i64, Vec<f32>>> {
    let covariance = centered_covariance(normalized)?.matrix;
    let size = covariance.len();
    let regularized: Vec<Vec<f64>> = (0..size)
        .map(|i| {
            (0..size)
                .map(|j| covariance[i][j] + if i == j { MAHALANOBIS_RIDGE } else { 0.0 })
                .collect()
        })
        .collect();
    let cholesky = cholesky(&regularized)?;
    Some(
        normalized
            .iter()
            .map(|(id, vector)| (*id, forward_solve(&cholesky, vector)))
            .collect(),
    )
}

/// Cholesky decomposition of a symmetric positive-definite matrix.
#[must_use]
pub fn cholesky(matrix: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = matrix.len();
    let mut lower = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = matrix[i][j];
            for k in 0..j {
                sum -= lower[i][k] * lower[j][k];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return None;
                }
                lower[i][j] = sum.sqrt();
            } else {
                if lower[j][j] == 0.0 {
                    return None;
                }
                lower[i][j] = sum / lower[j][j];
            }
        }
    }
    Some(lower)
}

/// Solves `lower * result = vector` for a lower-triangular matrix.
#[must_use]
pub fn forward_solve(lower: &[Vec<f64>], vector: &[f32]) -> Vec<f32> {
    let n = lower.len();
    let mut result = vec![0.0f32; n];
    for i in 0..n {
        let mut sum = vector.get(i).map_or(0.0, |v| f64::from(*v));
        for k in 0..i {
            sum -= lower[i][k] * f64::from(result[k]);
        }
        result[i] = (sum / lower[i][i]) as f32;
    }
    result
}

/// Default PCA component count.
#[must_use]
pub const fn pca_component_count() -> usize {
    PCA_COMPONENT_COUNT
}
