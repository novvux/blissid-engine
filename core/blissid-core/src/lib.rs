// SPDX-License-Identifier: GPL-3.0-or-later
//! # blissid-core
//!
//! Host-agnostic recommendation engine extracted from the Blissid/Phocid
//! Android player. It consumes only track metadata, feature vectors and
//! listening history; it never touches Android, MediaStore, Compose, Flutter,
//! JNI or the clock.
//!
//! ```
//! use blissid_core::{Engine, EngineConfig, FeatureEntry, RecommendRequest, TrackMeta};
//!
//! let library = vec![TrackMeta::new(1), TrackMeta::new(2)];
//! let analysis = vec![
//!     FeatureEntry::analyzed(1, vec![1.0, 0.0]),
//!     FeatureEntry::analyzed(2, vec![0.9, 0.1]),
//! ];
//! let engine = Engine::new(library, analysis, EngineConfig::default());
//! let result = engine.recommend(RecommendRequest::new(1));
//! assert_eq!(result[0].track_id, 1);
//! ```

pub mod clustering;
pub mod constants;
pub mod engine;
pub mod error;
pub mod math;
pub mod portable;
pub mod ranking;
pub mod rng;
pub mod sampling;
pub mod types;

mod space;

pub mod analysis_sampling;

#[cfg(feature = "analysis")]
pub mod analysis;

pub use clustering::cluster_tracks_by_mood;
pub use engine::Engine;
pub use error::{CoreError, CoreResult};
pub use math::{
    centered_covariance, cholesky, cosine_distance, euclidean_distance, forward_solve,
    mahalanobis_whitening, normalize_vectors, pca_project, squared_distance, RecommendationVector,
};
pub use portable::{
    build_portable_recommendations, integrate_portable_recommendations, PortableIntegrationResult,
    PortableRecommendations, PortableTrackRecommendation,
};
pub use ranking::{
    artist_blended_distance, is_recommendable, personalization_penalty, rank_score,
    ranking_features, train_logistic_weights, transition_affinity_scores, ucb_exploration_bonus,
};
pub use rng::XorWowRandom;
pub use sampling::{daily_mix_seed, select_daily_mix_seeds, weighted_sample, SeedCandidate};
pub use types::{
    AlbumKey, DailyMixSeedRequest, EngineConfig, FeatureEntry, ListeningHistory,
    MoodClusterRequest, RecommendRequest, RecommendationItem, RecommendationMetric,
    RecommendationOptions, SeedsRequest, TrackListeningStats, TrackMeta,
};

#[cfg(feature = "analysis")]
pub use analysis::{
    analyze_audio_file, analyze_audio_file_windows, analyze_samples, decode_opus,
    decode_opus_windows, decode_symphonia, decode_symphonia_windows,
};
pub use analysis_sampling::{
    compute_analysis_sampling_policy, plan_analysis_windows, AnalysisSamplingPolicy, AnalysisWindow,
};
