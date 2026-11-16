use crate::error::AppError;
use crate::types::GpuInfo;

// Cache NVML handle to avoid re-initialization on every poll
#[cfg(any(target_os = "linux", target_os = "windows"))]
static NVML_HANDLE: std::sync::OnceLock<nvml_wrapper::Nvml> = std::sync::OnceLock::new();

#[tauri::command]
pub fn get_gpu_metrics() -> Result<Vec<GpuInfo>, AppError> {
    let mut gpus = vec![];
    collect_gpus(&mut gpus);
    Ok(gpus)
}

/// Gather GPU metrics from platform-specific sources.
///
/// Never fails: every failure mode (NVML missing, no devices, parse errors)
/// degrades to an empty vec or best-effort entries, so the UI can always
/// render an honest state ("no NVIDIA GPUs detected") instead of crashing.
fn collect_gpus(gpus: &mut Vec<GpuInfo>) {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        use nvml_wrapper::enum_wrappers::device::TemperatureSensor;
        // `OnceLock::get_or_try_init` is still unstable, so resolve manually:
        // reuse a cached handle, otherwise initialise once and store it.
        let nvml_result: Result<&nvml_wrapper::Nvml, nvml_wrapper::error::NvmlError> =
            match NVML_HANDLE.get() {
                Some(nvml) => Ok(nvml),
                None => match nvml_wrapper::Nvml::init() {
                    Ok(nvml) => Ok(NVML_HANDLE.get_or_init(|| nvml)),
                    Err(e) => Err(e),
                },
            };
        match nvml_result {
            Ok(nvml) => {
                let count = nvml.device_count().unwrap_or(0);
                for i in 0..count {
                    if let Ok(device) = nvml.device_by_index(i) {
                        let name = device.name().unwrap_or_else(|_| "Unknown".into());
                        let temp = device
                            .temperature(TemperatureSensor::Gpu)
                            .unwrap_or(0);
                        let util = device.utilization_rates().ok();
                        let mem = device.memory_info().ok();
                        let mem_total = mem.as_ref().map(|m| m.total).unwrap_or(0);
                        let mem_used = mem.as_ref().map(|m| m.used).unwrap_or(0);
                        let mem_free = mem.as_ref().map(|m| m.free).unwrap_or(0);
                        gpus.push(GpuInfo {
                            // Physical NVML device index, so a device whose
                            // handle failed to open is skipped without
                            // renumbering the others.
                            index: i,
                            name: name.trim().to_string(),
                            temperature: temp as f64,
                            utilization: util.map(|u| u.gpu as f64).unwrap_or(0.0),
                            memory_total: mem_total,
                            memory_used: mem_used,
                            memory_free: mem_free,
                        });
                    }
                }
            }
            Err(_) => {
                // NVML not available — try lspci fallback on Linux
                #[cfg(target_os = "linux")]
                {
                    if let Ok(output) = std::process::Command::new("lspci")
                        .args(["-v", "-s", "VGA"])
                        .output()
                    {
                        if let Ok(text) = String::from_utf8(output.stdout) {
                            parse_lspci(&text, gpus);
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        // macOS: use system_profiler to detect GPU hardware
        if let Ok(output) = std::process::Command::new("system_profiler")
            .arg("SPDisplaysDataType")
            .arg("-json")
            .output()
        {
            if let Ok(json_str) = String::from_utf8(output.stdout) {
                parse_system_profiler(&json_str, gpus);
            }
        }
        // Fallback if system_profiler fails: report the GPU we know exists.
        if gpus.is_empty() {
            gpus.push(GpuInfo {
                index: 0,
                name: "Apple GPU".to_string(),
                temperature: 0.0,
                utilization: 0.0,
                memory_total: 0,
                memory_used: 0,
                memory_free: 0,
            });
        }
    }
}

/// Parse `lspci -v -s VGA` output into GPU entries (Linux fallback when NVML
/// is unavailable). Real lines look like:
///   `01:00.0 VGA compatible controller: NVIDIA Corporation GA102 [...] (rev a1)`
/// so the device name is the text after the *second* colon (the PCI address
/// contributes the first one). Lines without that second colon still produce
/// an entry named "Unknown GPU" rather than panicking or inventing text.
///
/// Compiled on every platform so the parser can be unit-tested anywhere; only
/// the invocation is Linux-gated.
#[allow(dead_code)]
fn parse_lspci(text: &str, gpus: &mut Vec<GpuInfo>) {
    for line in text.lines() {
        if line.contains("VGA") || line.contains("3D") {
            let name = line.splitn(3, ':').nth(2).unwrap_or("").trim();
            let name = if name.is_empty() {
                "Unknown GPU".to_string()
            } else {
                name.to_string()
            };
            gpus.push(GpuInfo {
                index: gpus.len() as u32,
                name,
                temperature: 0.0,
                utilization: 0.0,
                memory_total: 0,
                memory_used: 0,
                memory_free: 0,
            });
        }
    }
}

/// Parse a `spdisplays_vram` string ("8 GB", "1536 MB", "16384") into bytes.
/// The unit suffix is honored — treating every value as MB under-reported
/// Apple GPUs by 1024x and skewed the onboarding model recommendation.
/// Missing/unknown suffixes keep the historical MB interpretation.
fn parse_vram_bytes(raw: &str) -> u64 {
    let mut parts = raw.split_whitespace();
    let Some(num) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
        return 0;
    };
    let unit = parts.next().unwrap_or("MB").to_ascii_uppercase();
    let multiplier: u64 = match unit.as_str() {
        "GB" => 1024 * 1024 * 1024,
        "KB" => 1024,
        "B" => 1,
        // "MB" and anything unrecognised: historical default.
        _ => 1024 * 1024,
    };
    num.saturating_mul(multiplier)
}

/// Parse `system_profiler SPDisplaysDataType -json` output into GPU entries.
/// Safe against malformed JSON, missing arrays, missing names and VRAM
/// strings that do not parse as numbers.
///
/// Compiled on every platform so the parser can be unit-tested anywhere; only
/// the invocation is macOS-gated.
#[allow(dead_code)]
fn parse_system_profiler(json_str: &str, gpus: &mut Vec<GpuInfo>) {
    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(json_str) {
        if let Some(displays) = parsed["SPDisplaysDataType"].as_array() {
            for (i, display) in displays.iter().enumerate() {
                let name = display["_name"]
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Apple GPU")
                    .to_string();
                let mem_total: u64 = display["spdisplays_vram"]
                    .as_str()
                    .map(parse_vram_bytes)
                    .unwrap_or(0);
                gpus.push(GpuInfo {
                    index: i as u32,
                    name,
                    temperature: 0.0,
                    utilization: 0.0,
                    memory_total: mem_total,
                    memory_used: 0,
                    memory_free: mem_total,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_finite(gpu: &GpuInfo) {
        assert!(gpu.temperature.is_finite(), "temperature NaN/inf: {:?}", gpu);
        assert!(gpu.utilization.is_finite(), "utilization NaN/inf: {:?}", gpu);
    }

    // ---- lspci fallback parsing (Linux) ----

    #[test]
    fn lspci_parser_reports_device_name_not_pci_address() {
        let mut gpus = vec![];
        parse_lspci(
            "00:02.0 VGA compatible controller: Intel Corporation UHD Graphics 620\n\
             01:00.0 3D controller: NVIDIA Corporation TU117M [GeForce GTX 1650 Mobile]\n\
             02:00.0 Ethernet controller: Realtek Semiconductor Co., Ltd.",
            &mut gpus,
        );
        // Only the VGA/3D lines become entries.
        assert_eq!(gpus.len(), 2);
        // The name must be the vendor/device text after the class colon, not
        // the "02.0 VGA compatible controller" PCI-address fragment.
        assert_eq!(gpus[0].name, "Intel Corporation UHD Graphics 620");
        assert_eq!(
            gpus[1].name,
            "NVIDIA Corporation TU117M [GeForce GTX 1650 Mobile]"
        );
        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[1].index, 1);
        for gpu in &gpus {
            assert_finite(gpu);
            assert_eq!(gpu.memory_total, 0);
            assert_eq!(gpu.temperature, 0.0);
        }
    }

    #[test]
    fn lspci_parser_skips_unrelated_lines_and_empty_input() {
        let mut gpus = vec![];
        parse_lspci(
            "00:00.0 Host bridge: Intel Corporation\n\
             01:00.0 Audio device: NVIDIA Corporation GP107GL High Definition Audio Controller\n\
             total memory 0 bytes",
            &mut gpus,
        );
        assert_eq!(gpus.len(), 0);

        parse_lspci("", &mut gpus);
        assert_eq!(gpus.len(), 0);
    }

    #[test]
    fn lspci_parser_handles_crlf_and_missing_name_without_panicking() {
        let mut gpus = vec![];
        // Windows-style line endings and a line with no class colon at all.
        parse_lspci(
            "01:00.0 VGA compatible controller: NVIDIA Corporation Device 2504\r\n\
             02:00.0 3D controller\r\n",
            &mut gpus,
        );
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "NVIDIA Corporation Device 2504");
        assert_eq!(gpus[1].name, "Unknown GPU");
        assert_finite(&gpus[1]);
    }

    #[test]
    fn lspci_parser_handles_whitespace_only_names() {
        let mut gpus = vec![];
        parse_lspci("00:02.0 VGA compatible controller:   \n", &mut gpus);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "Unknown GPU");
    }

    // ---- macOS system_profiler parsing ----

    #[test]
    fn system_profiler_parser_extracts_displays() {
        let mut gpus = vec![];
        parse_system_profiler(
            r#"{"SPDisplaysDataType":[
                {"_name":"Apple M2 Max","spdisplays_vram":"32 GB"},
                {"_name":"Apple M2 Max"}
            ]}"#,
            &mut gpus,
        );
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "Apple M2 Max");
        // "32 GB" is honest: 32 GiB, not 32 MiB.
        assert_eq!(gpus[0].memory_total, 32 * 1024 * 1024 * 1024);
        assert_eq!(gpus[0].memory_free, gpus[0].memory_total);
        assert_eq!(gpus[0].memory_used, 0);
        assert_eq!(gpus[1].index, 1);
        assert_eq!(gpus[1].memory_total, 0);
        for gpu in &gpus {
            assert_finite(gpu);
        }
    }

    #[test]
    fn system_profiler_parser_tolerates_garbage() {
        let mut gpus = vec![];
        // Not JSON at all
        parse_system_profiler("not json {{", &mut gpus);
        assert_eq!(gpus.len(), 0);

        // Missing SPDisplaysDataType array
        parse_system_profiler(r#"{"other": [1, 2]}"#, &mut gpus);
        assert_eq!(gpus.len(), 0);

        // Empty/blank name falls back to "Apple GPU"; no VRAM -> 0.
        parse_system_profiler(
            r#"{"SPDisplaysDataType":[{"_name":"  "},{"_name":"Apple GPU"}]}"#,
            &mut gpus,
        );
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "Apple GPU");
        assert_eq!(gpus[0].memory_total, 0);
    }

    // ---- VRAM unit parsing ----

    #[test]
    fn vram_parser_honors_unit_suffix() {
        assert_eq!(parse_vram_bytes("32 GB"), 32 * 1024 * 1024 * 1024);
        assert_eq!(parse_vram_bytes("8 gb"), 8 * 1024 * 1024 * 1024);
        assert_eq!(parse_vram_bytes("1536 MB"), 1536 * 1024 * 1024);
        assert_eq!(parse_vram_bytes("2048 KB"), 2048 * 1024);
        assert_eq!(parse_vram_bytes("512 B"), 512);
        // Historical default when no/unknown unit is given: MB.
        assert_eq!(parse_vram_bytes("16384"), 16384 * 1024 * 1024);
        assert_eq!(parse_vram_bytes("4096 MB (shared)"), 4096 * 1024 * 1024);
    }

    #[test]
    fn vram_parser_never_panics_or_overflows() {
        assert_eq!(parse_vram_bytes(""), 0);
        assert_eq!(parse_vram_bytes("GB"), 0);
        assert_eq!(parse_vram_bytes("not a number"), 0);
        // u64::MAX MB would overflow a naive multiply; saturating keeps it total.
        assert_eq!(
            parse_vram_bytes(&format!("{} GB", u64::MAX)),
            u64::MAX
        );
    }

    // ---- command-level shape guarantees ----

    #[test]
    fn get_gpu_metrics_never_panics_and_returns_finite_values() {
        // Runs against whatever the host has (possibly nothing). The contract
        // under test is: Ok(_) — never a panic — and every numeric field
        // finite (no NaN/inf reaches the frontend).
        let result = get_gpu_metrics();
        let gpus = result.expect("get_gpu_metrics must degrade to Ok, not Err");
        for gpu in &gpus {
            assert_finite(gpu);
        }
        // Indices are unique so the Svelte keyed each-block cannot collide.
        let mut seen = std::collections::HashSet::new();
        for gpu in &gpus {
            assert!(seen.insert(gpu.index), "duplicate GPU index {}", gpu.index);
        }
    }
}