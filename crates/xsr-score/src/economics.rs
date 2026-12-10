//! The modelled power and cost columns.
//!
//! These numbers are an extrapolation from one measured speed and an assumed
//! platform wattage; nothing here is a measurement. They are labelled
//! `modelled_assumed_platform_tdp_w` in every output. Measured energy lives in
//! a receipt's `measurements` block, produced by `xsr-bench`.

use crate::json::Value;
use crate::pyfmt::{fmt_fixed, round_ndigits};

/// Label carried by every modelled economics block.
pub const ECONOMICS_METHOD: &str = "modelled_assumed_platform_tdp_w";
/// Speaking rate assumed when converting characters to audio time.
pub const CHARS_PER_MIN: i64 = 950;
/// Hours of audio in one million characters at [`CHARS_PER_MIN`].
pub const AUDIO_HRS_PER_1M_CHARS: f64 = 1_000_000.0 / (950.0 * 60.0);
/// Below this speed a "continuous real-time duty" extrapolation is meaningless (RT-6).
pub const MIN_CREDIBLE_RTFX: f64 = 0.1;

fn obj(members: Vec<(&str, Value)>) -> Value {
    Value::Object(
        members
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect(),
    )
}

/// Economics block for one receipt, or `null` for ground truth and for rows without a positive speed.
#[must_use]
pub fn derive_economics(entry: &Value) -> Value {
    let perf = entry.at("performance");
    let hw = perf.at("hardware_class").as_str().unwrap_or("");
    let rtfx = match perf.at("rtfx_med").as_f64() {
        Some(r) if hw != "ground_truth" && r > 0.0 => r,
        _ => return Value::Null,
    };
    let host = perf
        .get("host_device")
        .map_or_else(String::new, Value::py_str)
        .to_lowercase();

    let (watts, instance, hourly_usd, mobile) = match hw {
        "gpu_cuda" => (
            if host.contains("4090") { 190.0 } else { 210.0 },
            "AWS g5.xlarge (1 GPU)",
            1.006,
            false,
        ),
        "gpu_metal" => (28.0, "Apple Silicon Metal GPU", 0.650, true),
        _ if host.contains("m3") => (5.5, "AWS c7g.large (1 ARM vCPU)", 0.0363, true),
        _ if host.contains("m4") || host.contains("apple") => {
            (4.5, "AWS c7g.large (1 ARM vCPU)", 0.0363, true)
        }
        _ => (10.0, "AWS c7i.large (1 x86 vCPU)", 0.0445, true),
    };

    if rtfx < MIN_CREDIBLE_RTFX {
        let note = format!(
            "Excluded (RT-6): rtfx_med={} < 0.1 (non-real-time; 1x RT duty extrapolation invalid)",
            fmt_fixed(rtfx, 3)
        );
        return obj(vec![
            ("economics_method", Value::Str(ECONOMICS_METHOD.into())),
            ("active_duty_pct", Value::Null),
            ("active_power_profile_w", Value::Float(watts)),
            ("continuous_1x_rt_power_mw", Value::Null),
            ("energy_mj_per_audio_sec", Value::Null),
            ("est_70wh_battery_hours", Value::Null),
            ("cloud_instance_type", Value::Str(instance.into())),
            ("cloud_hourly_usd", Value::Float(hourly_usd)),
            ("cost_usd_per_1m_chars", Value::Null),
            ("cost_usd_per_1000_audio_hrs", Value::Null),
            ("economics_note", Value::Str(note)),
        ]);
    }

    let duty_pct = 100.0 / rtfx;
    let power_mw = (watts * 1000.0) / rtfx;
    let battery_hours = if mobile && power_mw > 0.0 {
        Value::Float(round_ndigits(70_000.0 / power_mw, 1))
    } else {
        Value::Null
    };
    let cost_1m = (AUDIO_HRS_PER_1M_CHARS / rtfx) * hourly_usd;
    let cost_1k_hours = (1000.0 / rtfx) * hourly_usd;
    obj(vec![
        ("economics_method", Value::Str(ECONOMICS_METHOD.into())),
        ("active_duty_pct", Value::Float(round_ndigits(duty_pct, 3))),
        ("active_power_profile_w", Value::Float(watts)),
        (
            "continuous_1x_rt_power_mw",
            Value::Float(round_ndigits(power_mw, 2)),
        ),
        (
            "energy_mj_per_audio_sec",
            Value::Float(round_ndigits(power_mw, 2)),
        ),
        ("est_70wh_battery_hours", battery_hours),
        ("cloud_instance_type", Value::Str(instance.into())),
        ("cloud_hourly_usd", Value::Float(hourly_usd)),
        (
            "cost_usd_per_1m_chars",
            Value::Float(round_ndigits(cost_1m, 4)),
        ),
        (
            "cost_usd_per_1000_audio_hrs",
            Value::Float(round_ndigits(cost_1k_hours, 2)),
        ),
        ("economics_note", Value::Null),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse;

    fn entry(hw: &str, host: &str, rtfx: &str) -> Value {
        parse(&format!(
            r#"{{"performance": {{"hardware_class": "{hw}", "host_device": "{host}", "rtfx_med": {rtfx}}}}}"#
        ))
        .expect("parse")
    }

    #[test]
    fn ground_truth_and_unmeasured_speed_have_no_economics() {
        assert!(derive_economics(&entry("ground_truth", "studio", "1.0")).is_null());
        assert!(derive_economics(&entry("cpu_1core", "Apple M3 Ultra", "null")).is_null());
        assert!(derive_economics(&entry("cpu_1core", "Apple M3 Ultra", "0")).is_null());
    }

    #[test]
    fn matches_the_python_model() {
        // derive_economics({"performance": {"hardware_class": "cpu_1core", "host_device": "Apple M3 Ultra", "rtfx_med": 72.4}})
        let e = derive_economics(&entry("cpu_1core", "Apple M3 Ultra", "72.4"));
        assert_eq!(
            e.dumps_canonical(),
            r#"{"active_duty_pct":1.381,"active_power_profile_w":5.5,"cloud_hourly_usd":0.0363,"cloud_instance_type":"AWS c7g.large (1 ARM vCPU)","continuous_1x_rt_power_mw":75.97,"cost_usd_per_1000_audio_hrs":0.5,"cost_usd_per_1m_chars":0.0088,"economics_method":"modelled_assumed_platform_tdp_w","economics_note":null,"energy_mj_per_audio_sec":75.97,"est_70wh_battery_hours":921.5}"#
        );
        // ... "gpu_cuda", "RTX 4090", 0.05
        let slow = derive_economics(&entry("gpu_cuda", "RTX 4090", "0.05"));
        assert_eq!(slow.at("active_power_profile_w"), &Value::Float(190.0));
        assert!(slow.at("continuous_1x_rt_power_mw").is_null());
        assert_eq!(
            slow.at("economics_note").as_str(),
            Some("Excluded (RT-6): rtfx_med=0.050 < 0.1 (non-real-time; 1x RT duty extrapolation invalid)")
        );
        // A GPU row has no battery estimate.
        assert!(derive_economics(&entry("gpu_cuda", "A10G", "12"))
            .at("est_70wh_battery_hours")
            .is_null());
    }
}
