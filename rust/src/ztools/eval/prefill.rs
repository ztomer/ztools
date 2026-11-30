//! Measure how fast a model ingests a prompt, per model, on this host.
//!
//! Ported from `references/eval/prefill.py`. Used to size request TIMEOUTS so a
//! large prompt is not killed mid-flight; explicitly NOT used to decide how much
//! context to send.
//!
//! Measuring this honestly took four attempts in the Python original, three of
//! which produced a confident wrong number. The guards below each encode one:
//! warm the model FIRST (an unwarmed probe times 27GB of weights loading as
//! throughput), lead the timed prompt with a NONCE (identical filler rides the
//! server's prefix cache and measured 130x too fast), use `max_tokens=1` for the
//! timed call only (whole-call timing blames prefill for decode), and discard
//! any rate above [`MAX_PLAUSIBLE_PREFILL_RATE`] (a mock or cache hit returning
//! in microseconds is not a measurement).

use std::time::Instant;

use crate::units::count;
use crate::ztools::eval::signals::{SignalStore, default_eval_timeout, record_capability_sample};
use crate::ztools::eval::task_loader::ChatMessage;
use crate::ztools::eval::transport::{RequestSpec, call};

pub const PREFILL_PROBE_CHARS: usize = 20_000;
/// Sits above every genuine reading measured on the host (fastest real model
/// was 23,063 chars/sec) and below the slowest known prefix-cache hit
/// (65,000+).
///
/// It only ever DISCARDS a measurement -- it never invents one.
pub const MAX_PLAUSIBLE_PREFILL_RATE: f64 = 40_000.0;
const WARMUP_TOKENS: u32 = 64;
const WARMUP_PROMPT: &str = "Count from one to twenty in words, one per line.";
const PROBE_LINE: &str =
    "[@SomeHandle | 08:15]: A reasonably typical sentence about a launch today.\n";

fn spec<'a>(
    model: &'a str,
    messages: &'a [ChatMessage],
    host: &'a str,
    port: u16,
    max_tokens: u32,
) -> RequestSpec<'a> {
    RequestSpec {
        model,
        messages,
        host,
        port,
        temperature: 0.0,
        max_tokens,
        timeout_secs: default_eval_timeout(),
        allow_substitution: true,
        thinking: false,
        stream_guard: false,
    }
}

/// Characters per second this model ingests, measured with `max_tokens=1`.
///
/// THREE calls, one quantity each -- sharing a call between two measurements is
/// how every previous version got a wrong number:
/// 1. LOAD: the residency seam's one-token load (`residency::Held::load_seconds`),
///    passed in as `cold_start_seconds`. Timing a load HERE would time a model
///    the seam has already made resident: a warm load filed as a cold start.
/// 2. DECODE (`max_tokens=WARMUP_TOKENS)`: weights resident, tiny prompt, so
///    elapsed time is generation -> `decode_tokens_per_sec`.
/// 3. PREFILL (nonce-led filler, `max_tokens=1)`: isolated ingestion rate.
///
/// Returns None when the probe cannot run, so "not measured" stays distinct
/// from a measurement.
pub fn measure_prefill_rate(
    signals: &mut SignalStore,
    model: &str,
    host: &str,
    port: u16,
    cold_start_seconds: f64,
) -> Option<f64> {
    // 1. LOAD, done by the seam.
    let load_msgs = vec![ChatMessage::user(WARMUP_PROMPT)];
    record_capability_sample(signals, model, "cold_start_seconds", cold_start_seconds);

    // 2. DECODE.
    let decode_started = Instant::now();
    let generated = call(&spec(model, &load_msgs, host, port, WARMUP_TOKENS), false);
    let decode_elapsed = decode_started.elapsed().as_secs_f64();
    if generated.error.is_none() && decode_elapsed > 0.0 {
        record_capability_sample(
            signals,
            model,
            "decode_tokens_per_sec",
            f64::from(WARMUP_TOKENS) / decode_elapsed,
        );
    }

    // 3. PREFILL. Nonce goes FIRST: a prefix cache matches from the start of
    // the prompt, so a leading unique token makes every byte after it new work.
    let nonce = format!("[run {}]\n", uuid_hex());
    let filler_len = PREFILL_PROBE_CHARS.saturating_sub(nonce.len());
    // PROBE_LINE is ASCII, so truncating at a byte boundary cannot split a char.
    let body = PROBE_LINE.repeat(filler_len / PROBE_LINE.len() + 1);
    let filler = format!("{}{}", nonce, &body[..filler_len]);
    let probe_msgs = vec![ChatMessage::user(filler)];
    let started = Instant::now();
    let result = call(&spec(model, &probe_msgs, host, port, 1), false);
    let elapsed = started.elapsed().as_secs_f64();
    if result.error.is_some() || elapsed <= 0.0 {
        return None;
    }
    let rate = count(PREFILL_PROBE_CHARS) / elapsed;
    if rate > MAX_PLAUSIBLE_PREFILL_RATE {
        // An instant answer is not a measurement.
        return None;
    }
    Some((rate * 10.0).round() / 10.0)
}

/// Store a measured prefill rate as a per-model capability. Kept at the model
/// level, not per task: it is a property of the model and the host.
///
/// # Panics
///
/// If the model has no entry in the signal store. `record_capability_sample`
/// creates it, and every caller records a capability sample first.
pub fn record_prefill_rate(signals: &mut SignalStore, model: &str, rate: Option<f64>) {
    let Some(rate) = rate else { return };
    if rate <= 0.0 {
        return;
    }
    record_capability_sample(signals, model, "prefill_chars_per_sec", rate);
    let caps = signals
        .get_mut(model)
        .and_then(|m| m.as_object_mut())
        .expect("model entry exists from record_capability_sample");
    let caps_obj = caps
        .entry("_capabilities")
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::default()));
    if let Some(obj) = caps_obj.as_object_mut() {
        let n = obj
            .get("prefill_samples")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        obj.insert("prefill_samples".to_string(), serde_json::json!(n + 1));
    }
}

/// Random-enough hex tag so no two probes share a prefix. Not cryptographic --
/// it only needs to defeat a prefix cache within one machine's lifetime.
fn uuid_hex() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let pid = std::process::id();
    format!("{nanos:032x}{pid:08x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(signals: &SignalStore) -> &serde_json::Value {
        &signals["m"]["_capabilities"]
    }

    #[test]
    fn a_measured_rate_is_recorded_and_counted_per_sample() {
        // Recording a sample reads the GPU lock's owner.
        let _env = crate::test_env::TestEnv::new();
        let mut signals = SignalStore::new();
        record_prefill_rate(&mut signals, "m", Some(1200.0));
        assert_eq!(caps(&signals)["prefill_samples"], 1);
        assert!(caps(&signals)["prefill_chars_per_sec"].as_f64().is_some());
        record_prefill_rate(&mut signals, "m", Some(1400.0));
        assert_eq!(caps(&signals)["prefill_samples"], 2);
    }

    #[test]
    fn no_rate_or_a_non_positive_one_records_nothing() {
        let mut signals = SignalStore::new();
        record_prefill_rate(&mut signals, "m", None);
        record_prefill_rate(&mut signals, "m", Some(0.0));
        record_prefill_rate(&mut signals, "m", Some(-3.0));
        assert_empty!(signals);
    }

    #[test]
    fn a_probe_tag_is_the_clock_then_the_pid_in_hex() {
        let tag = uuid_hex();
        assert_eq!(tag.len(), 40);
        assert!(tag.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(tag.ends_with(&format!("{:08x}", std::process::id())));
    }
}
