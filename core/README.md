<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# blissid-core

Host-agnostic Rust recommendation engine extracted from the Blissid/Phocid
Android player. The crate consumes track metadata, bliss feature vectors and
listening history only. It never reads the clock, touches Android/MediaStore,
Compose, Flutter, JNI or a database.

- License: GPL-3.0-or-later
- MSRV: 1.82
- Default features: none (pure math)
- Optional `analysis` feature: audio decoding + bliss feature extraction

## Workspace

```
core/
  blissid-core/    pure Rust core (default build has no audio/JNI deps)
  blissid-uniffi/  Kotlin/Android binding surface (minimal JNI shim)
  .cargo/          Android 16 KB page-size linker flags
```

`blissid-uniffi` is named after the planned UniFFI path, but ships a minimal
JNI shim instead: UniFFI's proc-macro crate was unavailable in the offline
build environment, and JNA adds a large runtime dependency plus reflection on
every call. The shim is one small `.so` per ABI with no Java runtime
dependency. Kotlin sources live in `../bindings/kotlin`.

## Architecture

| Module | Responsibility |
| --- | --- |
| `types` | Plain serializable domain types: `TrackMeta`, `FeatureEntry`, `ListeningHistory`, requests, options. |
| `constants` | Every tuning constant, with the original Kotlin names and meaning. Nothing is retuned. |
| `math` | z-score normalization, Euclidean/cosine distance, Jacobi PCA, covariance, Cholesky whitening. |
| `space` | Per-snapshot normalization/PCA/Mahalanobis cache (`OnceLock`, lazy per metric). |
| `ranking` | Learned logistic ranker, UCB, personalization penalties, relevance-only reranking and MMR. |
| `clustering` | k-means++ (15 Lloyd iterations) for mood playlists. |
| `sampling` | Weighted sampling without replacement and Daily mix seed selection. |
| `rng` | Bit-exact port of Kotlin `XorWowRandom` (including its 64 warm-up outputs). |
| `portable` | PortableRecommendations v1 export/import with metadata matching and ambiguity rejection. |
| `engine` | Immutable snapshot engine tying the modules together. |
| `analysis_sampling` | Pure window planning (shared with Android and the companion). |
| `analysis` (feature) | Symphonia/opus decoding, 22050 Hz resampling and bliss feature extraction. |

`Engine` is `Send + Sync`, has no global mutable state, and caches the
metric-specific space lazily. A new snapshot is a new `Engine`; the old one
stays usable.

## Public API

```rust
use blissid_core::{
    Engine, EngineConfig, FeatureEntry, RecommendRequest, TrackMeta,
};

let library = vec![TrackMeta::new(1), TrackMeta::new(2)];
let analysis = vec![
    FeatureEntry::analyzed(1, vec![1.0, 0.0]),
    FeatureEntry::analyzed(2, vec![0.9, 0.1]),
];
let engine = Engine::new(library, analysis, EngineConfig::default());
let items = engine.recommend(RecommendRequest::new(1));
```

Main entry points:

```rust
impl Engine {
    pub fn new(library: Vec<TrackMeta>, analysis: Vec<FeatureEntry>, config: EngineConfig) -> Self;
    pub fn replace_snapshot(&self, library: Vec<TrackMeta>, analysis: Vec<FeatureEntry>, config: EngineConfig) -> Self;
    pub fn recommend(&self, request: RecommendRequest) -> Vec<RecommendationItem>;
    pub fn recommend_from_seeds(&self, request: SeedsRequest) -> Vec<RecommendationItem>;
    pub fn cluster_tracks_by_mood(&self, request: MoodClusterRequest) -> Vec<Vec<i64>>;
    pub fn select_daily_mix_seeds(&self, request: DailyMixSeedRequest) -> Vec<i64>;
    pub fn export_portable(&self) -> PortableRecommendations;
    pub fn integrate_portable(&mut self, portable: &PortableRecommendations, library: &[TrackMeta]) -> PortableIntegrationResult;
}
```

Track ids are `i64` (Kotlin `Long`). Wall-clock time is always a request field
(`now_ms`); the core never calls `SystemTime::now`. Randomness is an explicit
`random_seed` (`i32`, matching Kotlin `Random(Int)`), and the PRNG is ported
bit-for-bit.

### Behaviour notes

- `normalize_vectors` uses per-dimension means/counts, so missing dimensions do
  not skew other dimensions. Population standard deviation is used; zero
  standard deviation normalizes to `0`.
- Below `NORMALIZATION_MIN_TRACKS` (10) the engine falls back to raw feature
  vectors, exactly like the Kotlin `RecommendationSpaceCache`.
- PCA keeps 6 components, runs at most 40 Jacobi sweeps and stops at `1e-12`
  largest off-diagonal magnitude.
- Mahalanobis adds a `1e-3` ridge before Cholesky whitening; a singular
  covariance falls back to the normalized vector.
- `RecommendationItem` carries `track_id`, `distance`, `relevance` and
  `is_seed`. The seed item (when returned) has distance 0 and
  `relevance = f64::MAX` (a finite sentinel, because JSON has no infinity).
- Malformed inputs never panic: unknown ids are skipped, duplicate ids follow
  Kotlin's `associateBy` (first position, last value), and singular matrices fall
  back. JSON parsing returns `CoreError`.

## Parity

`tests/fixtures/*.json` is generated from the existing Kotlin implementation by
`app/src/test/java/org/sunsetware/phocid/RecommendationFixtureGeneratorTest.kt`.
The corpus covers every metric, MMR/UCB/learned-ranker/negative-feedback flag
combination, single-seed and multi-seed ranking, mood clustering, portable
export and portable integration. `tests/parity.rs` deserializes the fixtures and
asserts exact track order (ties keep Kotlin's stable candidate order).

`tests/ported.rs`, `tests/portable.rs` and `tests/history_sampling.rs` port the
existing Android unit tests. The XorWow test vectors were printed from the
Kotlin stdlib.

Regenerate fixtures (requires the Android toolchain):

```sh
BLISSID_GENERATE_FIXTURES=1 ./gradlew :app:testDebugUnitTest --offline \
  --tests org.sunsetware.phocid.RecommendationFixtureGeneratorTest
```

## Building and testing

```sh
cd core
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test -p blissid-core --features analysis
cargo doc -p blissid-core --no-deps
```

Offline builds work when the crates are in the local cargo cache:
`cargo test --offline --workspace`.

## Android

```sh
rustup target add aarch64-linux-android armv7-linux-androideabi i686-linux-android x86_64-linux-android
export ANDROID_NDK_HOME=$ANDROID_HOME/ndk/28.2.13676358
cd core
cargo ndk -t arm64-v8a -t armeabi-v7a -t x86 -t x86_64 \
  build --release -p blissid-uniffi

# optional, for the audio analyzer:
cd ../deps/BlissAnalyzer
cargo ndk -t arm64-v8a -t armeabi-v7a -t x86 -t x86_64 \
  build --release
```

`core/.cargo/config.toml` adds `-Wl,-z,max-page-size=16384` for every Android
target, which is required for 16 KB page-size devices (Android 15+). The output
is `target/<triple>/release/libblissid_uniffi.so`; package it under
`app/src/main/jniLibs/<abi>/`. See `docs/integration-muzza.md`.

## Analysis feature

`analysis` is off by default. Enabled, it exposes the code previously split
between `deps/BlissAnalyzer` and `companion/rust`:

```rust
use blissid_core::analysis::{analyze_audio_file_windows, analyze_samples};

let features = analyze_audio_file_windows("/music/song.flac", false, &[(0, 30_000)])?;
```

Window planning is always available (also without the feature) through
`plan_analysis_windows` / `AnalysisSamplingPolicy`.

## Notices and upstream projects

This crate is a behaviour-preserving port. See `NOTICE` for the full list:
Phocid/Blissid (GPL-3.0), bliss-rs (GPL-3.0), Muzza (GPL-3.0), Symphonia
(MPL-2.0), rubato (MIT), opus (BSD-3-Clause), flutter_rust_bridge (MIT) and
kotlinx.serialization (Apache-2.0).
