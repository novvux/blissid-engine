// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `PortableRecommendationsTest`.

use blissid_core::{
    build_portable_recommendations, integrate_portable_recommendations, FeatureEntry,
    PortableRecommendations, PortableTrackRecommendation, TrackMeta,
};
use indexmap::IndexMap;

fn track(id: i64, title: &str, artists: &[&str], duration_ms: i64) -> TrackMeta {
    TrackMeta {
        id,
        title: Some(title.to_owned()),
        artists: artists.iter().map(|s| (*s).to_owned()).collect(),
        album: Some("Album".to_owned()),
        duration_ms,
        version: 1,
        ..TrackMeta::new(id)
    }
}

#[test]
fn export_only_includes_analyzed_tracks_with_names() {
    let tracks = [
        track(1, "First", &["Artist"], 1_000),
        track(2, "Second", &["Artist"], 1_000),
    ];
    let mut index = IndexMap::new();
    index.insert(1, FeatureEntry::analyzed(1, vec![0.1, 0.2]));
    index.insert(
        2,
        FeatureEntry {
            track_id: 2,
            version: 1,
            features: None,
            failed: false,
        },
    );

    let portable = build_portable_recommendations(&index, &tracks);

    assert_eq!(portable.tracks.len(), 1);
    assert_eq!(portable.tracks[0].title, "First");
    assert_eq!(portable.tracks[0].features, vec![0.1, 0.2]);
}

#[test]
fn integration_matches_by_name_and_omits_missing_tracks() {
    let tracks = [track(7, "Existing", &["Artist"], 1_000)];
    let portable = PortableRecommendations {
        version: 1,
        tracks: vec![
            PortableTrackRecommendation {
                title: "Existing".to_owned(),
                artists: vec!["Artist".to_owned()],
                album: Some("Album".to_owned()),
                duration_ms: 1_000,
                features: vec![1.0, 2.0],
            },
            PortableTrackRecommendation {
                title: "Missing".to_owned(),
                artists: vec!["Artist".to_owned()],
                album: None,
                duration_ms: 1_000,
                features: vec![3.0, 4.0],
            },
        ],
    };

    let result = integrate_portable_recommendations(&portable, &IndexMap::new(), &tracks);

    assert_eq!(result.integrated, 1);
    assert_eq!(result.skipped, 1);
    assert_eq!(
        result.analysis.get(&7).and_then(|e| e.features.clone()),
        Some(vec![1.0, 2.0])
    );
}

#[test]
fn integration_uses_artist_and_duration_to_disambiguate() {
    let tracks = [
        track(1, "Intro", &["First"], 10_000),
        track(2, "Intro", &["Second"], 60_000),
    ];
    let portable = PortableRecommendations {
        version: 1,
        tracks: vec![PortableTrackRecommendation {
            title: "Intro".to_owned(),
            artists: vec!["Second".to_owned()],
            album: None,
            duration_ms: 60_000,
            features: vec![5.0],
        }],
    };

    let result = integrate_portable_recommendations(&portable, &IndexMap::new(), &tracks);

    assert_eq!(result.integrated, 1);
    assert_eq!(result.analysis.keys().copied().collect::<Vec<_>>(), vec![2]);
}

#[test]
fn integration_rejects_ambiguous_metadata() {
    let tracks = [
        track(1, "Intro", &["Same"], 10_000),
        track(2, "Intro", &["Same"], 10_000),
    ];
    let portable = PortableRecommendations {
        version: 1,
        tracks: vec![PortableTrackRecommendation {
            title: "Intro".to_owned(),
            artists: vec!["Same".to_owned()],
            album: None,
            duration_ms: 10_000,
            features: vec![5.0],
        }],
    };
    let result = integrate_portable_recommendations(&portable, &IndexMap::new(), &tracks);
    assert_eq!(result.integrated, 0);
    assert_eq!(result.skipped, 1);
}

#[test]
fn portable_json_round_trip() {
    let portable = PortableRecommendations {
        version: 1,
        tracks: vec![PortableTrackRecommendation {
            title: "Title".to_owned(),
            artists: vec!["A".to_owned(), "B".to_owned()],
            album: Some("Album".to_owned()),
            duration_ms: 1234,
            features: vec![0.5, -1.0],
        }],
    };
    let json = portable.to_json().unwrap();
    let decoded = PortableRecommendations::from_json(&json).unwrap();
    assert_eq!(decoded, portable);
    decoded.ensure_supported_version().unwrap();
}

#[test]
fn engine_integration_refreshes_the_space_cache() {
    use blissid_core::{Engine, EngineConfig};
    let library = vec![
        track(1, "One", &["A"], 1_000),
        track(2, "Two", &["B"], 1_000),
    ];
    let mut engine = Engine::new(library.clone(), Vec::new(), EngineConfig::default());
    let portable = PortableRecommendations {
        version: 1,
        tracks: vec![PortableTrackRecommendation {
            title: "Two".to_owned(),
            artists: vec!["B".to_owned()],
            album: Some("Album".to_owned()),
            duration_ms: 1_000,
            features: vec![9.0, 8.0],
        }],
    };
    let result = engine.integrate_portable(&portable, &library);
    assert_eq!(result.integrated, 1);
    assert!(engine
        .analysis()
        .get(&2)
        .is_some_and(|entry| entry.features.is_some()));
    assert_eq!(engine.export_portable().tracks.len(), 1);
}
