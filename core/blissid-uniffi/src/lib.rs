// SPDX-License-Identifier: GPL-3.0-or-later
//! Minimal JNI shim for [`blissid_core`].
//!
//! ## Why not UniFFI / JNA?
//!
//! UniFFI's proc-macro crate was not available in the offline build
//! environment, and JNA adds a large Java runtime dependency plus reflection
//! overhead to every call. A hand-written JNI shim is tiny (one `.so` per ABI,
//! no Java runtime dependency) and keeps the core free of binding types. The
//! Kotlin side lives in `bindings/kotlin`.
//!
//! Handles are boxed `Mutex<Engine>` pointers. The engine is `Send + Sync`, and
//! the mutex makes the mutable `integrate_portable` call safe across threads.

#![allow(unsafe_code)]

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, MutexGuard};

use blissid_core::{
    DailyMixSeedRequest, Engine, EngineConfig, FeatureEntry, MoodClusterRequest,
    PortableRecommendations, RecommendRequest, SeedsRequest, TrackMeta,
};
use jni::errors::Error;
use jni::objects::{JClass, JString};
use jni::sys::{jlong, jstring};
use jni::{EnvUnowned, Outcome};

struct EngineHandle {
    engine: Mutex<Engine>,
}

fn lock(handle: &EngineHandle) -> MutexGuard<'_, Engine> {
    handle
        .engine
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn with_handle<T>(handle: jlong, f: impl FnOnce(&EngineHandle) -> T) -> Option<T> {
    if handle == 0 {
        return None;
    }
    let pointer = handle as *const EngineHandle;
    // SAFETY: the pointer was created by `nativeCreate` and is only freed by
    // `nativeDestroy`; the Kotlin wrapper guarantees that lifetime.
    let handle = unsafe { pointer.as_ref() }?;
    catch_unwind(AssertUnwindSafe(|| f(handle))).ok()
}

fn json_string<'local, T: serde::Serialize>(
    env: &mut jni::Env<'local>,
    value: &T,
) -> Result<jstring, Error> {
    let text = serde_json::to_string(value).map_err(|_| Error::JavaException)?;
    Ok(env.new_string(text)?.into_raw())
}

fn read_string(input: &JString<'_>) -> String {
    input.to_string()
}

fn parse<T: serde::de::DeserializeOwned>(text: &str) -> Option<T> {
    serde_json::from_str(text).ok()
}

/// Creates an engine handle, or 0 when the JSON payload is invalid.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_blissid_core_NativeEngine_nativeCreate<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    library_json: JString<'local>,
    analysis_json: JString<'local>,
    config_json: JString<'local>,
) -> jlong {
    let result = env
        .with_env(|_env| -> Result<jlong, Error> {
            let library: Vec<TrackMeta> =
                parse(&read_string(&library_json)).ok_or(Error::JavaException)?;
            let analysis: Vec<FeatureEntry> =
                parse(&read_string(&analysis_json)).ok_or(Error::JavaException)?;
            let config: EngineConfig =
                parse(&read_string(&config_json)).ok_or(Error::JavaException)?;
            let handle = Box::new(EngineHandle {
                engine: Mutex::new(Engine::new(library, analysis, config)),
            });
            Ok(Box::into_raw(handle) as jlong)
        })
        .into_outcome();
    match result {
        Outcome::Ok(handle) => handle,
        _ => 0,
    }
}

/// Frees an engine handle. Idempotent for 0.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_blissid_core_NativeEngine_nativeDestroy<'local>(
    _env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: owns the pointer created by `nativeCreate`.
    let _ = unsafe { Box::from_raw(handle as *mut EngineHandle) };
}

/// Returns a JSON array of recommendation items, or null on error.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_blissid_core_NativeEngine_nativeRecommend<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    request_json: JString<'local>,
) -> jstring {
    let result = env
        .with_env(|env| -> Result<jstring, Error> {
            let request: RecommendRequest =
                parse(&read_string(&request_json)).ok_or(Error::JavaException)?;
            let items = with_handle(handle, |handle| {
                let engine = lock(handle);
                engine.recommend(request)
            })
            .ok_or(Error::JavaException)?;
            json_string(env, &items)
        })
        .into_outcome();
    match result {
        Outcome::Ok(value) => value,
        _ => std::ptr::null_mut(),
    }
}

/// Returns a JSON array of recommendation items, or null on error.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_blissid_core_NativeEngine_nativeRecommendFromSeeds<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    request_json: JString<'local>,
) -> jstring {
    let result = env
        .with_env(|env| -> Result<jstring, Error> {
            let request: SeedsRequest =
                parse(&read_string(&request_json)).ok_or(Error::JavaException)?;
            let items = with_handle(handle, |handle| {
                let engine = lock(handle);
                engine.recommend_from_seeds(request)
            })
            .ok_or(Error::JavaException)?;
            json_string(env, &items)
        })
        .into_outcome();
    match result {
        Outcome::Ok(value) => value,
        _ => std::ptr::null_mut(),
    }
}

/// Returns a JSON array of clusters, or null on error.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_blissid_core_NativeEngine_nativeClusterTracksByMood<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    request_json: JString<'local>,
) -> jstring {
    let result = env
        .with_env(|env| -> Result<jstring, Error> {
            let request: MoodClusterRequest =
                parse(&read_string(&request_json)).ok_or(Error::JavaException)?;
            let clusters = with_handle(handle, |handle| {
                let engine = lock(handle);
                engine.cluster_tracks_by_mood(request)
            })
            .ok_or(Error::JavaException)?;
            json_string(env, &clusters)
        })
        .into_outcome();
    match result {
        Outcome::Ok(value) => value,
        _ => std::ptr::null_mut(),
    }
}

/// Returns a JSON array of seed ids, or null on error.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_blissid_core_NativeEngine_nativeSelectDailyMixSeeds<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    request_json: JString<'local>,
) -> jstring {
    let result = env
        .with_env(|env| -> Result<jstring, Error> {
            let request: DailyMixSeedRequest =
                parse(&read_string(&request_json)).ok_or(Error::JavaException)?;
            let seeds = with_handle(handle, |handle| {
                let engine = lock(handle);
                engine.select_daily_mix_seeds(request)
            })
            .ok_or(Error::JavaException)?;
            json_string(env, &seeds)
        })
        .into_outcome();
    match result {
        Outcome::Ok(value) => value,
        _ => std::ptr::null_mut(),
    }
}

/// Returns a JSON portable document, or null on error.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_blissid_core_NativeEngine_nativeExportPortable<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jstring {
    let result = env
        .with_env(|env| -> Result<jstring, Error> {
            let portable = with_handle(handle, |handle| {
                let engine = lock(handle);
                engine.export_portable()
            })
            .ok_or(Error::JavaException)?;
            json_string(env, &portable)
        })
        .into_outcome();
    match result {
        Outcome::Ok(value) => value,
        _ => std::ptr::null_mut(),
    }
}

/// Returns a JSON integration result, or null on error.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_blissid_core_NativeEngine_nativeIntegratePortable<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    portable_json: JString<'local>,
    library_json: JString<'local>,
) -> jstring {
    let result = env
        .with_env(|env| -> Result<jstring, Error> {
            let portable: PortableRecommendations =
                parse(&read_string(&portable_json)).ok_or(Error::JavaException)?;
            let library: Vec<TrackMeta> =
                parse(&read_string(&library_json)).ok_or(Error::JavaException)?;
            let integration = with_handle(handle, |handle| {
                let mut engine = lock(handle);
                engine.integrate_portable(&portable, &library)
            })
            .ok_or(Error::JavaException)?;
            let dto = IntegrationDto {
                analysis: integration.analysis.values().cloned().collect(),
                integrated: integration.integrated,
                skipped: integration.skipped,
            };
            json_string(env, &dto)
        })
        .into_outcome();
    match result {
        Outcome::Ok(value) => value,
        _ => std::ptr::null_mut(),
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct IntegrationDto {
    analysis: Vec<FeatureEntry>,
    integrated: usize,
    skipped: usize,
}
