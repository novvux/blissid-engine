// SPDX-License-Identifier: GPL-3.0-or-later
//! Every tuning constant of the recommendation pipeline.
//!
//! These values are ports of the Kotlin implementation and must not be retuned
//! without a new parity corpus: the goal of this crate is behaviour preservation.

/// Minimum number of analyzed tracks before z-score normalization is used.
pub const NORMALIZATION_MIN_TRACKS: usize = 10;

/// Number of principal components kept by the PCA metric.
pub const PCA_COMPONENT_COUNT: usize = 6;
/// Maximum Jacobi sweeps for the PCA eigensolver.
pub const PCA_JACOBI_SWEEPS: usize = 40;
/// Off-diagonal magnitude at which the Jacobi eigensolver stops.
pub const PCA_CONVERGENCE: f64 = 1e-12;

/// Ridge added to the diagonal of the covariance before Cholesky whitening.
pub const MAHALANOBIS_RIDGE: f64 = 1e-3;

/// Added to the distance for every artist shared by seed and candidate.
pub const ARTIST_BLEND_SHARED_ARTIST_WEIGHT: f64 = 0.75;
/// Subtracted from the distance for every genre shared by seed and candidate.
pub const ARTIST_BLEND_SHARED_GENRE_WEIGHT: f64 = 0.25;

/// A track played within this window is penalized once.
pub const RECENT_PLAY_COOLDOWN_MILLIS: i64 = 6 * 60 * 60 * 1000;
pub const RECENT_PLAY_PENALTY: f64 = 0.8;
pub const SKIP_RATE_PENALTY: f64 = 0.5;
pub const PLAY_COUNT_BONUS: f64 = 0.04;
pub const COMPLETION_LOW_PENALTY: f64 = 0.6;
pub const COMPLETION_HIGH_BONUS: f64 = 0.8;
pub const DISLIKE_PENALTY: f64 = 5.0;
pub const TRANSITION_SCORE_WEIGHT: f64 = 0.5;
pub const EXPLORATION_SCORE_WEIGHT: f64 = 0.05;

// Learned ranker: a tiny logistic model over similarity/metadata/popularity
// features. It is trained from observed transitions (positive) and sampled
// non-transitions (negative), and only contributes a small nudge so sparse
// history can't overwhelm the content-based ranking.
pub const LEARNED_SCORE_WEIGHT: f64 = 0.1;
pub const RANKING_FEATURE_COUNT: usize = 6;
pub const RANKING_ITERATIONS: usize = 200;
pub const RANKING_LEARNING_RATE: f64 = 0.1;
pub const RANKING_L2: f64 = 1e-3;
pub const MIN_RANKING_POSITIVES: usize = 15;
pub const MAX_RANKING_POSITIVES: usize = 300;
pub const RANKING_NEGATIVES_PER_POSITIVE: usize = 2;

/// MMR trade-off between normalized relevance and metadata similarity.
pub const MMR_LAMBDA: f64 = 0.7;
pub const MMR_ARTIST_WEIGHT: f64 = 0.6;
pub const MMR_ALBUM_WEIGHT: f64 = 0.3;
pub const MMR_GENRE_WEIGHT: f64 = 0.1;

/// Bounds of the on-device listening history.
pub const LISTENING_HISTORY_MAX_ENTRIES: usize = 10_000;
pub const LISTENING_HISTORY_MAX_TRANSITION_SOURCES: usize = 2_000;
pub const LISTENING_HISTORY_MAX_TRANSITIONS_PER_SOURCE: usize = 200;

/// Version of the portable recommendation document.
pub const PORTABLE_RECOMMENDATIONS_VERSION: i32 = 1;

/// Daily mix seed selection.
pub const DAILY_MIX_SEED_COUNT: usize = 4;
pub const DAILY_MIX_RECENT_WINDOW_MILLIS: i64 = 14 * 24 * 60 * 60 * 1000;
pub const DAILY_MIX_DEBOUNCE_MILLIS: i64 = 2_000;

/// Audio analysis limits, shared by the Android bridge and the companion.
pub const SAMPLE_RATE: u32 = 22_050;
/// Window used by the legacy single-window entry points (opening moments).
pub const MAX_SECONDS: u64 = 30;
/// Hard safety cap on the total audio (milliseconds) one call may decode.
pub const MAX_WINDOW_TOTAL_MS: u64 = 5 * 60 * 1000;
/// Sequential fallback decode cap for non-seekable containers.
pub const MAX_SEQUENTIAL_FALLBACK_MS: u64 = 3 * 60 * 1000;
/// Single-file containers can be hours long; cap duration arithmetic here.
pub const MAX_TRACK_DURATION_MS: u64 = 48 * 60 * 60 * 1000;
/// Number of bliss features.
pub const FEATURE_DIMENSIONS: usize = 23;
