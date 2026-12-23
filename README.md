<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# blissid-engine

Standalone, host-agnostic recommendation engine extracted from the
Blissid/Phocid Android music player. It consumes track metadata, bliss feature
vectors and listening history; it never touches Android, MediaStore, Compose,
Flutter, JNI or the clock.

## Layout

```
core/
  blissid-core/       pure Rust engine (default build: no audio/JNI deps)
  blissid-uniffi/     minimal JNI shim for Kotlin
bindings/
  kotlin/             typed Kotlin wrapper (JNI + kotlinx.serialization)
  dart/               flutter_rust_bridge surface + generated Dart
docs/
  integration-muzza.md
  integration-flutter.md
```

## Rust

```toml
[dependencies]
blissid-core = { path = "../blissid-engine/core/blissid-core" }
```

```rust
use blissid_core::{Engine, EngineConfig, FeatureEntry, RecommendRequest, TrackMeta};

let library = vec![TrackMeta::new(1), TrackMeta::new(2)];
let analysis = vec![
    FeatureEntry::analyzed(1, vec![1.0, 0.0]),
    FeatureEntry::analyzed(2, vec![0.9, 0.1]),
];
let engine = Engine::new(library, analysis, EngineConfig::default());
let items = engine.recommend(RecommendRequest::new(1));
```

The optional `analysis` feature adds audio decoding and bliss feature
extraction. It is off by default.

## Kotlin

Typed bindings live in `bindings/kotlin`; build the JNI `.so` for each Android
ABI from `core/blissid-uniffi`. See `docs/integration-muzza.md`.

## Dart

Bindings live in `bindings/dart` (FRB 2.13). See
`docs/integration-flutter.md`.

## Verification

```sh
cd core
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test -p blissid-core --features analysis
cargo doc -p blissid-core --no-deps
```

The parity corpus in `core/blissid-core/tests/fixtures` was generated from the
original Kotlin implementation and covers every metric and ranking flag.

## Licensing

GPL-3.0-or-later. See `LICENSE` and `NOTICE` for upstream attribution
(Phocid/Blissid, bliss-rs, Muzza, Symphonia, rubato, Opus, flutter_rust_bridge,
kotlinx.serialization, Kotlin).
