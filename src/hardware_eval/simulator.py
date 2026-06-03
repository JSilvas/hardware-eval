from typing import Dict, Any, Tuple
from .models import ModelConfig

# Quantization formats and their average bits per parameter
QUANT_BITS: dict[str, float] = {
    "fp16": 16.0,
    "bf16": 16.0,
    "q8_0": 8.5,    # weights plus small scale factors
    "q6_k": 6.6,
    "q5_k_m": 5.5,
    "q4_k_m": 4.5,
    "q3_k_m": 3.5,
    "q2_k": 2.6,
}

# Average runner memory overhead (in GB) for runtime engine (like llama.cpp)
RUNNER_OVERHEAD_GB = 0.35

def estimate_model_weight_size(model: ModelConfig, quant: str) -> float:
    """
    Returns estimated model weight size in GB.
    For MoE models, we still return the total size needed in memory,
    but we will use active parameters to calculate bandwidth footprint.
    """
    bits = QUANT_BITS.get(quant.lower(), 4.5) # default to Q4_K_M (4.5 bits)
    # Total GB = parameters (billions) * bits / 8
    size_gb = (model.parameters_billions * bits) / 8.0
    return size_gb

def estimate_kv_cache_size(model: ModelConfig, context: int, kv_cache_quant: str = "fp16") -> float:
    """
    Calculates KV Cache memory footprint in GB.
    If model layer/head details are missing, uses a GQA-based heuristic proportional to parameters.
    """
    if model.is_ssm:
        # State Space Models like Mamba do not have a growing KV cache.
        # They have a small, fixed recurrent state.
        return 0.05 # constant 50MB overhead
        
    # Get bytes per KV cache element
    kv_bits = 8.0 if kv_cache_quant.lower() in ("q8_0", "int8") else 16.0
    bytes_per_element = kv_bits / 8.0
    
    # If detailed layer/head counts are missing (e.g. pulled dynamically from Hugging Face/whichllm),
    # we use a safe GQA heuristic of 0.025 GB per Billion parameters per 1024 tokens.
    if model.num_layers == 0 or model.num_kv_heads == 0:
        return model.parameters_billions * (context / 1024.0) * 0.025 * (bytes_per_element / 2.0)
        
    # KV head size
    # If head_dim is not standard, we calculate from hidden_size and num_heads
    head_dim = model.head_dim if model.head_dim > 0 else (model.hidden_size // model.num_heads)
    
    # Formula: 2 (Key + Value) * layers * kv_heads * head_dim * context * bytes
    total_bytes = 2 * model.num_layers * model.num_kv_heads * head_dim * context * bytes_per_element
    
    return total_bytes / (1024**3)

def check_memory_fit(weight_gb: float, kv_gb: float, system_total_ram: float, system_free_ram: float) -> Dict[str, Any]:
    """
    Checks if the model fits in system memory and returns status details.
    """
    total_needed = weight_gb + kv_gb + RUNNER_OVERHEAD_GB
    
    if total_needed > system_total_ram:
        status = "OOM (Out of Memory)"
        color = "red"
        explanation = f"Model + cache ({total_needed:.2f} GB) exceeds total system RAM ({system_total_ram:.2f} GB). Execution is impossible."
    elif total_needed > system_free_ram:
        status = "Tight (Likely Swap)"
        color = "yellow"
        explanation = f"Model fits in total RAM, but exceeds current free RAM ({system_free_ram:.2f} GB). Execution will trigger OS paging/swap, causing severe slowdowns."
    else:
        status = "Safe"
        color = "green"
        explanation = f"Model fits comfortably in current free RAM ({system_free_ram:.2f} GB)."
        
    return {
        "total_needed_gb": total_needed,
        "status": status,
        "color": color,
        "explanation": explanation
    }

def estimate_cpu_gflops(cores_physical: int, vector_extensions: list[str]) -> float:
    """
    Estimates CPU GFLOPS capacity based on cores and instruction flags.
    Based on rough architectural calculations for ARM and x86 edge processors.
    """
    # Base capability per core (assuming 2.0 GHz clock rate)
    # 4 FLOPs/cycle base * 2.0 GHz = 8 GFLOPS
    base_gflops_per_core = 8.0
    
    # Extension multiplier
    multiplier = 1.0
    
    # Check flags in hierarchy of performance
    flags = [ext.lower() for ext in vector_extensions]
    
    if "avx512f" in flags or "avx512bw" in flags or "avx512vnni" in flags:
        multiplier = 8.0
    elif "avx2" in flags or "fma" in flags or "i8mm" in flags:
        multiplier = 4.0
    elif "avx" in flags or "dotprod" in flags or "sve" in flags:
        multiplier = 3.0
    elif "neon" in flags or "asimd" in flags:
        multiplier = 2.0
        
    return cores_physical * base_gflops_per_core * multiplier

def estimate_gpu_gflops(cpu_brand: str) -> float:
    """Estimates the GPU FP16 compute capacity in GFLOPS if applicable."""
    brand_lower = cpu_brand.lower()
    
    # Check for Apple Silicon Unified GPU
    if "apple" in brand_lower:
        if "ultra" in brand_lower:
            return 36000.0  # M-Ultra FP16
        elif "max" in brand_lower:
            return 18000.0  # M-Max FP16
        elif "pro" in brand_lower:
            return 9000.0   # M-Pro FP16
        else: # base
            return 4500.0   # M-base FP16
            
    # Check for Nvidia GPU via nvidia-smi
    try:
        import subprocess
        out = subprocess.check_output([
            "nvidia-smi", 
            "--query-gpu=name", 
            "--format=csv,noheader,nounits"
        ], stderr=subprocess.DEVNULL).decode().strip().lower()
        if out:
            if "4090" in out: return 83000.0
            if "4080" in out: return 49000.0
            if "4070" in out: return 29000.0
            if "3090" in out: return 36000.0
            if "3080" in out: return 30000.0
            if "a100" in out: return 312000.0
            if "h100" in out: return 1000000.0
            if "t4" in out: return 65000.0
            return 20000.0
    except Exception:
        pass
        
    return 0.0

def run_simulation(model: ModelConfig, quant: str, context: int, hardware: Dict[str, Any], kv_cache_quant: str = "fp16") -> Dict[str, Any]:
    """
    Simulates performance projections for a model on the profiled hardware.
    """
    weight_gb = estimate_model_weight_size(model, quant)
    kv_gb = estimate_kv_cache_size(model, context, kv_cache_quant)
    
    mem_check = check_memory_fit(weight_gb, kv_gb, hardware["total_ram_gb"], hardware["free_ram_gb"])
    
    free_disk_gb = hardware.get("free_disk_gb", 100.0)
    insufficient_storage = weight_gb > free_disk_gb
    
    # --- Token Generation Speed (Decode Phase) ---
    # Memory bandwidth is the primary bottleneck.
    # We load weight_gb + kv_gb for every single token.
    measured_bandwidth = hardware["measured_bandwidth_gb_s"]
    
    # Adjust weights loaded for MoE models (only active parameters + routing are fetched)
    # For now, we assume standard dense transformer. MoE models aren't yet in the default registry
    # but we support it in the model config.
    effective_weight_gb = weight_gb
    if model.is_moe and model.num_experts > 0:
        # rough approximation: non-expert + active expert fraction
        expert_fraction = model.num_active_experts / model.num_experts
        # assume 80% of params are expert weights, 20% are shared
        effective_weight_gb = weight_gb * (0.2 + 0.8 * expert_fraction)
        
    decode_tokens_per_sec = measured_bandwidth / (effective_weight_gb + kv_gb)
    
    # Cap token generation if compute becomes the bottleneck (e.g. extremely weak CPU vs high bandwidth)
    # Single-core/multi-core compute limits decode phase math:
    cpu_gflops = estimate_cpu_gflops(hardware["cpu_cores_physical"], hardware["vector_extensions"])
    # 2 FLOPs per parameter per token
    # Parameters are in Billions (1e9) and GFLOPS are in GigaFLOPs (1e9), so the units cancel out.
    compute_limited_tokens_sec = cpu_gflops / (2 * model.parameters_billions)
    
    final_decode_tokens_sec = min(decode_tokens_per_sec, compute_limited_tokens_sec)
    
    # Calculate Arithmetic Intensity (FLOPs/Byte)
    # Decode: intensity = 2 * params / (weight_gb + kv_gb)
    total_model_bytes_gb = effective_weight_gb + kv_gb
    decode_intensity = (2 * model.parameters_billions) / total_model_bytes_gb if total_model_bytes_gb > 0 else 0.0
    
    # Prefill: intensity at a standard prompt length of 1024 tokens
    prefill_kv_gb = estimate_kv_cache_size(model, 1024, kv_cache_quant)
    total_prefill_bytes_gb = effective_weight_gb + prefill_kv_gb
    prefill_intensity = (2 * model.parameters_billions * 1024) / total_prefill_bytes_gb if total_prefill_bytes_gb > 0 else 0.0
    
    # Swap penalty if memory fit is "Tight"
    if mem_check["status"].startswith("Tight"):
        # Reduce speed by 10x-20x due to storage swap latency
        final_decode_tokens_sec *= 0.08
    elif mem_check["status"].startswith("OOM"):
        final_decode_tokens_sec = 0.0
 
    # --- GPU/Unified Acceleration Speed ---
    gpu_bandwidth = hardware.get("estimated_gpu_bandwidth_gb_s", 0.0)
    gpu_decode_tokens_sec = 0.0
    if gpu_bandwidth > 0.0:
        # Assuming ~80% memory bus saturation on GPU/Metal/CUDA
        gpu_decode_tokens_sec = (gpu_bandwidth * 0.8) / (effective_weight_gb + kv_gb)
        if mem_check["status"].startswith("Tight"):
            gpu_decode_tokens_sec *= 0.08
        elif mem_check["status"].startswith("OOM"):
            gpu_decode_tokens_sec = 0.0
 
    # --- Prompt Processing Speed (Prefill Phase) ---
    # Prefill phase processes all tokens in the prompt at once.
    # It is compute-bound.
    # FLOPs = 2 * params_count * prompt_tokens
    prefill_tokens_per_sec = compute_limited_tokens_sec
    
    # Swap penalty for prefill as well
    if mem_check["status"].startswith("Tight"):
        prefill_tokens_per_sec *= 0.05
    elif mem_check["status"].startswith("OOM"):
        prefill_tokens_per_sec = 0.0
        
    # Estimate time for typical prompt lengths
    prompt_lengths = [256, 1024, 2048]
    prefill_latencies = {}
    for length in prompt_lengths:
        if prefill_tokens_per_sec > 0:
            prefill_latencies[f"prompt_{length}"] = length / prefill_tokens_per_sec
        else:
            prefill_latencies[f"prompt_{length}"] = 999.9
            
    # Calculate GPU prefill latency if applicable
    gpu_prefill_latencies = {}
    gpu_gflops = estimate_gpu_gflops(hardware.get("cpu_brand", ""))
    if gpu_gflops > 0.0 and gpu_bandwidth > 0.0:
        gpu_prefill_tokens_per_sec = gpu_gflops / (2 * model.parameters_billions)
        if mem_check["status"].startswith("Tight"):
            gpu_prefill_tokens_per_sec *= 0.05
        elif mem_check["status"].startswith("OOM"):
            gpu_prefill_tokens_per_sec = 0.0
            
        for length in prompt_lengths:
            if gpu_prefill_tokens_per_sec > 0:
                gpu_prefill_latencies[f"prompt_{length}"] = length / gpu_prefill_tokens_per_sec
            else:
                gpu_prefill_latencies[f"prompt_{length}"] = 999.9
    else:
        gpu_prefill_latencies = prefill_latencies
            
    # Reasoning delay for thinking models
    reasoning_multiplier = 1.0
    if model.is_reasoning:
        # A reasoning model outputs extra thinking tokens (e.g. 4x more thinking tokens than actual answer)
        # Therefore, to get a 100-token answer, it must generate ~500 tokens total.
        # This increases the effective response latency by 5x.
        reasoning_multiplier = 5.0
        
    return {
        "model_name": model.display_name,
        "parameters_b": model.parameters_billions,
        "quantization": quant,
        "context_window": context,
        "weight_size_gb": weight_gb,
        "kv_cache_size_gb": kv_gb,
        "total_memory_required_gb": mem_check["total_needed_gb"],
        "memory_status": mem_check["status"],
        "memory_color": mem_check["color"],
        "memory_explanation": mem_check["explanation"],
        "insufficient_storage": insufficient_storage,
        "free_disk_gb": free_disk_gb,
        "estimated_decode_speed_tps": final_decode_tokens_sec,
        "effective_decode_speed_tps": final_decode_tokens_sec / reasoning_multiplier,
        "estimated_gpu_decode_speed_tps": gpu_decode_tokens_sec,
        "effective_gpu_decode_speed_tps": gpu_decode_tokens_sec / reasoning_multiplier,
        "is_reasoning": model.is_reasoning,
        "prefill_speed_tps": prefill_tokens_per_sec,
        "prefill_latencies_seconds": prefill_latencies,
        "gpu_prefill_latencies_seconds": gpu_prefill_latencies,
        "cpu_gflops_estimated": cpu_gflops,
        "decode_intensity": decode_intensity,
        "prefill_intensity": prefill_intensity
    }
