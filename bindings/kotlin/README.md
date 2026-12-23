<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Kotlin bindings

Typed Kotlin wrapper over the JNI shim in `core/blissid-uniffi`.

```
org/blissid/core/Models.kt              # serializable DTOs (JSON boundary)
org/blissid/core/RecommendationEngine.kt # typed engine + native declarations
```

Add these sources to an Android library module together with
`libblissid_uniffi.so` for each ABI under `src/main/jniLibs/<abi>/`, and depend
on `kotlinx-serialization-json`. Build the native libraries with:

```sh
cd ../../core
export ANDROID_NDK_HOME=$ANDROID_HOME/ndk/28.2.13676358
cargo ndk -t arm64-v8a -t armeabi-v7a -t x86 -t x86_64 \
  build --release -p blissid-uniffi
```

See `docs/integration-muzza.md` for Gradle setup, ABI packaging, persistence and
an adapter example.
