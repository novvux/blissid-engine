// SPDX-License-Identifier: GPL-3.0-or-later
//! The recommendation space cache: normalization, PCA and Mahalanobis
//! whitening computed once per immutable library + analysis snapshot and
//! lazily per metric.

use std::borrow::Cow;
use std::sync::OnceLock;

use indexmap::IndexMap;

use crate::constants::PCA_COMPONENT_COUNT;
use crate::math::{mahalanobis_whitening, normalize_vectors, pca_project, RecommendationVector};
use crate::types::{FeatureEntry, RecommendationMetric};

/// Snapshot-level cache shared by every query against one [`crate::Engine`].
#[derive(Debug)]
pub(crate) struct SpaceCache {
    normalized_raw: Option<IndexMap<i64, Vec<f32>>>,
    normalized: Option<IndexMap<i64, RecommendationVector>>,
    pca: OnceLock<Option<IndexMap<i64, RecommendationVector>>>,
    mahalanobis: OnceLock<Option<IndexMap<i64, RecommendationVector>>>,
}

impl SpaceCache {
    /// Builds the normalization for the snapshot. `library_ids` decides which
    /// analysis entries participate, exactly like `RecommendationSpaceCache`.
    pub fn new(
        analysis: &IndexMap<i64, FeatureEntry>,
        library_ids: &std::collections::HashSet<i64>,
        normalization_min_tracks: usize,
    ) -> Self {
        let analyzed: Vec<FeatureEntry> = analysis
            .values()
            .filter(|entry| entry.features.is_some() && library_ids.contains(&entry.track_id))
            .cloned()
            .collect();
        let normalized_raw = if analyzed.len() >= normalization_min_tracks {
            Some(normalize_vectors(&analyzed))
        } else {
            None
        };
        let normalized = normalized_raw.as_ref().map(|raw| {
            raw.iter()
                .map(|(id, v)| (*id, RecommendationVector::of(v.clone())))
                .collect()
        });
        Self {
            normalized_raw,
            normalized,
            pca: OnceLock::new(),
            mahalanobis: OnceLock::new(),
        }
    }

    /// A per-query view that resolves vectors for `metric`, computing the
    /// metric-specific projection on first use.
    pub fn for_metric(&self, metric: RecommendationMetric) -> RecommendationSpace<'_> {
        if metric == RecommendationMetric::Pca {
            let _ = self.pca.get_or_init(|| {
                self.normalized_raw
                    .as_ref()
                    .and_then(|raw| pca_project(raw, PCA_COMPONENT_COUNT))
                    .map(|projected| {
                        projected
                            .into_iter()
                            .map(|(id, values)| (id, RecommendationVector::of(values)))
                            .collect()
                    })
            });
        }
        if metric == RecommendationMetric::Mahalanobis {
            let _ = self.mahalanobis.get_or_init(|| {
                self.normalized_raw
                    .as_ref()
                    .and_then(mahalanobis_whitening)
                    .map(|whitened| {
                        whitened
                            .into_iter()
                            .map(|(id, values)| (id, RecommendationVector::of(values)))
                            .collect()
                    })
            });
        }
        RecommendationSpace {
            cache: self,
            metric,
        }
    }
}

/// Per-query view over the snapshot cache.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RecommendationSpace<'a> {
    cache: &'a SpaceCache,
    metric: RecommendationMetric,
}

impl RecommendationSpace<'_> {
    /// The vector used for distance computation: the normalized vector, its
    /// PCA projection, or its Mahalanobis-whitened form, falling back to raw
    /// features when normalization is unavailable.
    pub fn vector_for(&self, id: i64, raw_features: &[f32]) -> Cow<'_, RecommendationVector> {
        let projected = match self.metric {
            RecommendationMetric::Pca => self.cache.pca.get().and_then(|map| map.as_ref()),
            RecommendationMetric::Mahalanobis => {
                self.cache.mahalanobis.get().and_then(|map| map.as_ref())
            }
            _ => None,
        };
        if let Some(vector) = projected.and_then(|map| map.get(&id)) {
            return Cow::Borrowed(vector);
        }
        if let Some(vector) = self.cache.normalized.as_ref().and_then(|map| map.get(&id)) {
            return Cow::Borrowed(vector);
        }
        Cow::Owned(RecommendationVector::of(raw_features.to_vec()))
    }
}
