import pytest
from hardware_eval.models import MODEL_REGISTRY
from hardware_eval.simulator import (
    estimate_model_weight_size,
    estimate_kv_cache_size,
    check_memory_fit,
    run_simulation
)

def test_model_weight_estimation():
    # Llama 3.2 1B has 1.23 Billion parameters
    model = MODEL_REGISTRY["llama-3.2-1b"]
    # fp16: 1.23 * 16 / 8 = 2.46 GB
    size_fp16 = estimate_model_weight_size(model, "fp16")
    assert pytest.approx(size_fp16, 0.01) == 2.46
    
    # q4_k_m uses 4.5 bits: 1.23 * 4.5 / 8 = 0.691875 GB
    size_q4 = estimate_model_weight_size(model, "q4_k_m")
    assert pytest.approx(size_q4, 0.01) == 0.69

def test_kv_cache_size():
    # Llama 3.2 1B: layers=16, kv_heads=8, head_dim=64
    model = MODEL_REGISTRY["llama-3.2-1b"]
    # For context 2048 and fp16 KV cache (2 bytes):
    # size = 2 * 16 * 8 * 64 * 2048 * 2 / (1024**3) = 0.0625 GB
    size = estimate_kv_cache_size(model, 2048, "fp16")
    assert pytest.approx(size, 0.001) == 0.0625

def test_memory_fit():
    # Safe condition
    fit = check_memory_fit(weight_gb=1.0, kv_gb=0.5, system_total_ram=8.0, system_free_ram=4.0)
    assert fit["status"] == "Safe"
    
    # Tight condition (fits total RAM but not free RAM)
    fit_tight = check_memory_fit(weight_gb=3.0, kv_gb=1.0, system_total_ram=8.0, system_free_ram=2.0)
    assert fit_tight["status"] == "Tight (Likely Swap)"
    
    # OOM condition
    fit_oom = check_memory_fit(weight_gb=8.0, kv_gb=2.0, system_total_ram=8.0, system_free_ram=2.0)
    assert fit_oom["status"] == "OOM (Out of Memory)"

def test_simulation_run():
    model = MODEL_REGISTRY["llama-3.2-1b"]
    hardware = {
        "cpu_arch": "arm64",
        "cpu_cores_physical": 4,
        "cpu_cores_logical": 4,
        "vector_extensions": ["neon", "asimd"],
        "total_ram_gb": 8.0,
        "free_ram_gb": 4.0,
        "measured_bandwidth_gb_s": 25.0
    }
    
    sim = run_simulation(model, "q4_k_m", 2048, hardware)
    assert sim["model_name"] == "Llama 3.2 1B Instruct"
    assert sim["memory_status"] == "Safe"
    # Bandwidth 25.0 GB/s, total size ~ 0.69 + 0.06 = 0.75 GB
    # Decode speed should be roughly 25.0 / 0.75 = 33 tokens/sec (capped by compute if compute is lower)
    assert sim["estimated_decode_speed_tps"] > 0
    assert "gpu_prefill_latencies_seconds" in sim
    
    # Verify Arithmetic Intensity calculations
    assert pytest.approx(sim["decode_intensity"], 0.01) == 3.26
    assert pytest.approx(sim["prefill_intensity"], 0.1) == 3483.5

def test_resolve_model_no_crash():
    from hardware_eval.cli import resolve_model, get_all_models_to_simulate
    
    # Test resolving a pre-registered model
    model, quant = resolve_model("gemma-4-26b", "q4_k_m")
    assert model is not None
    assert model.name == "gemma-4-26b"
    
    # Test resolving a non-existent model (returns None)
    model, quant = resolve_model("non-existent-model-name", "q4_k_m")
    assert model is None
    
    # Test that get_all_models_to_simulate doesn't crash
    all_models = get_all_models_to_simulate("q4_k_m")
    assert len(all_models) > 0


def test_insufficient_storage():
    model = MODEL_REGISTRY["llama-3.2-1b"]
    hardware = {
        "cpu_arch": "arm64",
        "cpu_cores_physical": 4,
        "cpu_cores_logical": 4,
        "vector_extensions": ["neon", "asimd"],
        "total_ram_gb": 8.0,
        "free_ram_gb": 4.0,
        "free_disk_gb": 0.1,  # extremely low disk space
        "measured_bandwidth_gb_s": 25.0
    }
    
    sim = run_simulation(model, "q4_k_m", 2048, hardware)
    assert sim["insufficient_storage"] is True
    assert sim["free_disk_gb"] == 0.1
    
    # Check with plenty of disk space
    hardware["free_disk_gb"] = 100.0
    sim_plenty = run_simulation(model, "q4_k_m", 2048, hardware)
    assert sim_plenty["insufficient_storage"] is False

def test_cli_default_run():
    from typer.testing import CliRunner
    from hardware_eval.cli import app
    
    runner = CliRunner()
    result = runner.invoke(app)
    assert result.exit_code == 0
    assert "Recommended Models for Your Hardware" in result.stdout
    # In concise mode, it shouldn't print "Tier 1: Fast & Lightweight (Real-Time Chat & Agents)" as a table header
    assert "Tier 1: Fast & Lightweight (Real-Time Chat & Agents)" not in result.stdout

def test_cli_all_run():
    from typer.testing import CliRunner
    from hardware_eval.cli import app
    
    runner = CliRunner()
    result = runner.invoke(app, ["--all"])
    assert result.exit_code == 0
    # In detailed mode, it should print the individual tier table headers
    assert "Tier 1: Fast & Lightweight (Real-Time Chat & Agents)" in result.stdout
