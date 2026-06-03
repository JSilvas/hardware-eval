import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.status import Status
from typing import Optional

from .profiler import get_hardware_profile
from .models import MODEL_REGISTRY, ModelConfig
from .simulator import run_simulation, QUANT_BITS, estimate_gpu_gflops

app = typer.Typer(
    name="edge-llm-eval",
    help="Hardware-aware performance profiler and execution simulator for edge LLMs.",
)

console = Console()

def fetch_whichllm_models() -> list[dict]:
    """Fetches the top recommended models from whichllm programmatically, bypassing disk filters."""
    import sys
    import io
    import json
    import shutil
    
    # 1. Monkey patch psutil and shutil to return 1 TB free space
    # (So whichllm does not filter out large models due to low disk space)
    try:
        import psutil
        from collections import namedtuple
        sdiskusage = namedtuple('sdiskusage', ['total', 'used', 'free', 'percent'])
        psutil.disk_usage = lambda path: sdiskusage(1000*1024*1024*1024, 0, 1000*1024*1024*1024, 0.0)
    except Exception:
        pass
        
    try:
        shutil.disk_usage = lambda path: shutil._ntuple_diskusage(1000*1024*1024*1024, 0, 1000*1024*1024*1024)
    except Exception:
        pass
        
    # 2. Redirect stdout and call the CLI app
    try:
        from whichllm.cli import app
        
        old_stdout = sys.stdout
        new_stdout = io.StringIO()
        sys.stdout = new_stdout
        
        # Override sys.argv to request JSON output and top 50 models
        old_argv = sys.argv
        sys.argv = ["whichllm", "--json", "-n", "50"]
        
        try:
            app()
        except SystemExit:
            pass
        finally:
            sys.stdout = old_stdout
            sys.argv = old_argv
            
        data = json.loads(new_stdout.getvalue())
        return data.get("models", [])
    except Exception:
        return []

def make_dynamic_model_config(item: dict) -> ModelConfig:
    """Wraps a whichllm model item into a ModelConfig instance."""
    model_id = item["model_id"]
    param_count = item.get("parameter_count", 0)
    params_b = param_count / 1e9 if param_count > 0 else 7.0
    
    name_lower = model_id.lower()
    is_reasoning = "thinking" in name_lower or "r1" in name_lower or "reasoning" in name_lower
    is_ssm = "mamba" in name_lower or "rwkv" in name_lower
    is_moe = "moe" in name_lower or "mixtral" in name_lower
    
    # Clean display name (e.g. Qwen/Qwen3-8B -> Qwen3-8B)
    display_name = model_id.split("/")[-1]
    
    return ModelConfig(
        name=model_id,
        display_name=display_name,
        parameters_billions=params_b,
        num_layers=0,
        num_heads=0,
        num_kv_heads=0,
        hidden_size=0,
        is_moe=is_moe,
        num_experts=8 if is_moe else 0,
        num_active_experts=2 if is_moe else 0,
        is_ssm=is_ssm,
        is_reasoning=is_reasoning
    )

def resolve_model(model_name: str, quant: str) -> tuple[Optional[ModelConfig], str]:
    """Resolves a model config by name/id, checking local registry first, then dynamic."""
    # Check local registry (exact case-insensitive)
    for key, model in MODEL_REGISTRY.items():
        if key == model_name.lower():
            return model, quant
            
    # Try fetching from dynamic models (exact)
    dynamic_items = fetch_whichllm_models()
    for item in dynamic_items:
        model_id = item["model_id"]
        if model_id.lower() == model_name.lower() or model_id.split("/")[-1].lower() == model_name.lower():
            model_quant = item.get("quant_type", quant)
            return make_dynamic_model_config(item), model_quant
            
    # Substring match in local registry
    for key, model in MODEL_REGISTRY.items():
        if model_name.lower() in key:
            return model, quant
            
    # Substring match in dynamic models
    for item in dynamic_items:
        model_id = item["model_id"]
        if model_name.lower() in model_id.lower():
            model_quant = item.get("quant_type", quant)
            return make_dynamic_model_config(item), model_quant
            
    return None, quant

def get_model_family(model_name: str) -> str:
    """Normalizes a model name to group quants/variants of the same model family."""
    name = model_name.lower()
    # Strip quant strings
    for q in ["q2_k", "q3_k_m", "q4_k_m", "q5_k_m", "q6_k", "q8_0", "fp16", "bf16", "iq4_xs", "q3_k_l"]:
        name = name.replace(f"({q.upper()})", "")
        name = name.replace(f"({q.lower()})", "")
        name = name.replace(f"-{q.upper()}", "")
        name = name.replace(f"-{q.lower()}", "")
        name = name.replace(f"_{q.upper()}", "")
        name = name.replace(f"_{q.lower()}", "")
        name = name.replace(q.lower(), "")
        name = name.replace(q.upper(), "")
    # Strip common suffixes
    for suffix in ["-gguf", "_gguf", "gguf", "instruct", "it", "-it", "-instruct", "assistant", "-assistant"]:
        name = name.replace(suffix, "")
    # Clean up whitespace and hyphens
    name = name.replace("-", " ").strip()
    # Clean up double spaces
    while "  " in name:
        name = name.replace("  ", " ")
    return name

def get_all_models_to_simulate(quant: str) -> list[tuple[ModelConfig, str]]:
    """
    Fetches dynamic models from whichllm, merges them with local registry models,
    and de-duplicates by name. Returns a list of tuples: (ModelConfig, quant_type).
    """
    dynamic_items = fetch_whichllm_models()
    
    simulated_models = []
    seen_names = set()
    
    # 1. Process dynamic recommended models
    for item in dynamic_items:
        model_id = item["model_id"]
        model_quant = item.get("quant_type", quant)
        
        # Check if we have a local registry model that matches (case-insensitive)
        matched_local = None
        for key, local_model in MODEL_REGISTRY.items():
            if key in model_id.lower() or model_id.lower() in key:
                matched_local = local_model
                break
                
        if matched_local:
            simulated_models.append((matched_local, model_quant))
            seen_names.add(matched_local.name.lower())
            seen_names.add(model_id.lower())
        else:
            model_cfg = make_dynamic_model_config(item)
            simulated_models.append((model_cfg, model_quant))
            seen_names.add(model_id.lower())
            
    # 2. Add remaining local models
    for key, local_model in MODEL_REGISTRY.items():
        if local_model.name.lower() not in seen_names:
            simulated_models.append((local_model, quant))
            seen_names.add(local_model.name.lower())
            
    return simulated_models


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    quant: str = typer.Option(
        "q4_k_m",
        "--quant", "-q",
        help="Quantization format to use if running local fallback: fp16, q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m, q2_k"
    ),
    context: int = typer.Option(
        2048,
        "--context", "-c",
        help="Context window length in tokens."
    ),
    kv_quant: str = typer.Option(
        "fp16",
        "--kv-quant",
        help="KV Cache quantization: fp16, q8_0"
    ),
    show_all: bool = typer.Option(
        False,
        "--all", "-a",
        help="Show all simulated models. By default, only shows the top curated recommendations."
    )
):
    """
    Hardware-aware performance profiler and execution simulator for edge LLMs.
    If run without subcommands, profiles local hardware and simulates all models.
    """
    if ctx.invoked_subcommand is not None:
        return
        
    console.print(Panel.fit(
        "[bold violet]Hardware-Aware LLM Evaluator[/bold violet] - Live Hardware Scan",
        border_style="violet"
    ))
    

    # 1. Profile Hardware
    with console.status("[bold plum3]Benchmarking system memory and parsing architecture...[/bold plum3]", spinner="dots"):
        profile = get_hardware_profile()
        
    # 2. Display Hardware Profile (Concise Panel)
    gpu_bw = profile.get("estimated_gpu_bandwidth_gb_s", 0.0)
    gpu_bw_str = f" / {gpu_bw:.1f} GB/s Est. GPU" if gpu_bw > 0 else ""
    npu_str = f" ({', '.join(profile['npu_devices'])})" if profile.get("npu_devices") else ""
    exts = profile["vector_extensions"]
    exts_str = f" (Extensions: {', '.join(exts)})" if exts else ""
    
    hw_info = (
        f"[bold]Platform:[/bold] {profile['os']} {profile['os_release']} ({profile['cpu_arch']})\n"
        f"[bold]Processor:[/bold] {profile['cpu_brand']} ({profile['cpu_cores_physical']} Cores){exts_str}\n"
        f"[bold]Memory:[/bold] {profile['total_ram_gb']:.1f} GB ({profile['free_ram_gb']:.1f} GB Free)\n"
        f"[bold]Storage:[/bold] {profile['free_disk_gb']:.1f} GB Free Disk\n"
        f"[bold]Bandwidth:[/bold] {profile['measured_bandwidth_gb_s']:.1f} GB/s Measured{gpu_bw_str}\n"
        f"[bold]Accelerators:[/bold] {profile['npu_devices'][0] if profile.get('npu_devices') else 'None Detected'}"
    )
    console.print(Panel.fit(
        hw_info,
        title="[bold violet]Local Hardware Scan[/bold violet]",
        border_style="violet"
    ))
    
    # 3. Fetch recommended models and merge
    with console.status("[bold plum3]Pulling Hugging Face recommendations and merging registries...[/bold plum3]", spinner="dots"):
        models_to_sim = get_all_models_to_simulate(quant)
        
    title_panel = f"[bold violet]LLM Projections by Usage Tier[/bold violet] (Context: {context} tokens, KV: {kv_quant.upper()})"
        
    console.print()
    console.print(Panel.fit(
        title_panel,
        border_style="violet"
    ))
    
    family_best = {}
    simulated_results = []
    
    for model, model_quant in models_to_sim:
        sim = run_simulation(model, model_quant, context, profile, kv_quant)
        
        if not show_all:
            family = get_model_family(model.display_name)
            status = sim["memory_status"]
            if status.startswith("Safe"):
                fit_val = 0
            elif status.startswith("Tight"):
                fit_val = 1
            else:
                fit_val = 2
            speed_val = sim["estimated_gpu_decode_speed_tps"] if sim["estimated_gpu_decode_speed_tps"] > 0.0 else sim["estimated_decode_speed_tps"]
            quant_bits = QUANT_BITS.get(model_quant.lower(), 4.5)
            score = (fit_val, -model.parameters_billions, -quant_bits, -speed_val)
            
            if family not in family_best or score < family_best[family][2]:
                family_best[family] = (model, model_quant, score, sim)
        else:
            simulated_results.append((model, model_quant, sim))
            
    if not show_all:
        for model, model_quant, _, sim in family_best.values():
            simulated_results.append((model, model_quant, sim))
            
    tier1_rows = []
    tier2_rows = []
    tier3_rows = []
    oom_rows = []
    
    for model, model_quant, sim in simulated_results:
        status = sim["memory_status"]
        color = sim["memory_color"]
        fit_str = f"[{color}]{status}[/{color}]"
        if sim["insufficient_storage"]:
            fit_str += "\n[yellow]💾 Low Disk[/yellow]"
        
        cpu_speed = sim["estimated_decode_speed_tps"]
        gpu_speed = sim["estimated_gpu_decode_speed_tps"]
        
        speed_val = gpu_speed if gpu_speed > 0.0 else cpu_speed
        
        if gpu_speed > 0.0:
            if gpu_speed < 5.0:
                gpu_style = "red"
            elif gpu_speed < 15.0:
                gpu_style = "yellow"
            else:
                gpu_style = "bold green"
            
            speed_str = f"[{gpu_style}]{gpu_speed:.1f} (GPU)[/{gpu_style}]"
            speed_str += f"\n[grey50]{cpu_speed:.1f} (CPU)[/grey50]"
            
            if sim["is_reasoning"]:
                eff_gpu_speed = sim["effective_gpu_decode_speed_tps"]
                speed_str += f"\n[grey50]({eff_gpu_speed:.1f} eff)[/grey50]"
        else:
            if cpu_speed == 0.0:
                speed_str = "[red]0.0[/red]"
            elif cpu_speed < 5.0:
                speed_str = f"[red]{cpu_speed:.1f}[/red]"
            elif cpu_speed < 15.0:
                speed_str = f"[yellow]{cpu_speed:.1f}[/yellow]"
            else:
                speed_str = f"[bold green]{cpu_speed:.1f}[/bold green]"
                
            if sim["is_reasoning"] and cpu_speed > 0.0:
                eff_speed = sim["effective_decode_speed_tps"]
                speed_str += f"\n[grey50]({eff_speed:.1f} eff)[/grey50]"
        
        row_data = {
            "display_name": f"{model.display_name} ({model_quant.upper()})",
            "raw_name": model.display_name,
            "params": f"{model.parameters_billions:.1f}B",
            "size": f"{sim['weight_size_gb']:.2f} GB",
            "fit": fit_str,
            "speed": speed_str,
            "params_num": model.parameters_billions,
            "speed_num": speed_val,
            "status": status,
            "insufficient_storage": sim["insufficient_storage"],
            "free_disk_gb": sim["free_disk_gb"],
            "weight_size_gb": sim["weight_size_gb"]
        }
        
        if status.startswith("OOM"):
            row_data["primary_use"] = "Exceeds Capacity"
            oom_rows.append(row_data)
        elif model.is_reasoning or model.parameters_billions >= 15.0 or speed_val < 10.0 or status.startswith("Tight"):
            row_data["primary_use"] = "Tier 3: Intelligence / Reasoning"
            tier3_rows.append(row_data)
        elif speed_val >= 30.0:
            row_data["primary_use"] = "Tier 1: Fast & Lightweight"
            tier1_rows.append(row_data)
        else:
            row_data["primary_use"] = "Tier 2: Balanced / Standard"
            tier2_rows.append(row_data)
            
    # Sort
    def rec_sort_key(row):
        status = row["status"]
        if status.startswith("Safe"):
            fit_val = 0
        elif status.startswith("Tight"):
            fit_val = 1
        else:
            fit_val = 2
        return (fit_val, -row["params_num"], -row["speed_num"])
        
    tier1_rows.sort(key=rec_sort_key)
    tier2_rows.sort(key=rec_sort_key)
    tier3_rows.sort(key=rec_sort_key)
    oom_rows.sort(key=rec_sort_key)
    
    total_t1 = len(tier1_rows)
    total_t2 = len(tier2_rows)
    total_t3 = len(tier3_rows)
    total_oom = len(oom_rows)
    
    if not show_all:
        recommended_rows = tier1_rows[:2] + tier2_rows[:2] + tier3_rows[:2]
        displayed_rows = recommended_rows
        
        # Render Concise Recommendation Table
        if recommended_rows:
            table = Table(title="[bold medium_purple3]Recommended Models for Your Hardware[/bold medium_purple3]", border_style="plum4")
            table.add_column("Model (Quantization)", style="bold cyan")
            table.add_column("Params", justify="right", style="magenta")
            table.add_column("Model Size", justify="right", style="magenta")
            table.add_column("Primary Use Case", style="dodger_blue1")
            table.add_column("Memory Fit", style="white")
            table.add_column("Proj. Speed (t/s)", justify="right", style="spring_green3")
            
            for row in recommended_rows:
                table.add_row(row["display_name"], row["params"], row["size"], row["primary_use"], row["fit"], row["speed"])
            console.print(table)
            
            total_simulated = total_t1 + total_t2 + total_t3 + total_oom
            console.print(f"   [grey50]➕ Simulated {total_simulated} models. Use --all (-a) to view all, or 'simulate' for details.[/grey50]")
    else:
        # Detailed mode: print all 4 tables separately
        displayed_rows = tier1_rows + tier2_rows + tier3_rows + oom_rows
        
        # Render Tier 1
        if tier1_rows:
            console.print("\n[bold spring_green3]🚀 Tier 1: Fast & Lightweight (Real-Time Chat & Agents)[/bold spring_green3]")
            console.print("[grey50]Ideal for: Voice assistants, real-time agent loops, UI autocomplete, and extremely fast responses.[/grey50]")
            table = Table(border_style="spring_green4")
            table.add_column("Model (Quantization)", style="bold cyan")
            table.add_column("Params", justify="right", style="magenta")
            table.add_column("Model Size", justify="right", style="magenta")
            table.add_column("Memory Fit", style="white")
            table.add_column("Proj. Speed (t/s)", justify="right", style="spring_green3")
            for row in tier1_rows:
                table.add_row(row["display_name"], row["params"], row["size"], row["fit"], row["speed"])
            console.print(table)
            
        # Render Tier 2
        if tier2_rows:
            console.print("\n[bold gold1]⚖️ Tier 2: Balanced / Standard (General Assistant & Coding)[/bold gold1]")
            console.print("[grey50]Ideal for: General purpose instruction following, coding helper duties, and complex assistant tasks.[/grey50]")
            table = Table(border_style="gold3")
            table.add_column("Model (Quantization)", style="bold cyan")
            table.add_column("Params", justify="right", style="magenta")
            table.add_column("Model Size", justify="right", style="magenta")
            table.add_column("Memory Fit", style="white")
            table.add_column("Proj. Speed (t/s)", justify="right", style="spring_green3")
            for row in tier2_rows:
                table.add_row(row["display_name"], row["params"], row["size"], row["fit"], row["speed"])
            console.print(table)
            
        # Render Tier 3
        if tier3_rows:
            console.print("\n[bold light_coral]🧠 Tier 3: Intelligence Max / Reasoning (Deep Analysis & Heavy Workloads)[/bold light_coral]")
            console.print("[grey50]Ideal for: Hard logical puzzles, multi-step agent planning, deep reasoning, and high-accuracy tasks.[/grey50]")
            table = Table(border_style="light_coral")
            table.add_column("Model (Quantization)", style="bold cyan")
            table.add_column("Params", justify="right", style="magenta")
            table.add_column("Model Size", justify="right", style="magenta")
            table.add_column("Memory Fit", style="white")
            table.add_column("Proj. Speed (t/s)", justify="right", style="spring_green3")
            for row in tier3_rows:
                table.add_row(row["display_name"], row["params"], row["size"], row["fit"], row["speed"])
            console.print(table)
            
        # Render OOM / Exceeds capacity
        if oom_rows:
            console.print("\n[bold red]🚫 Exceeds System Capacity (Insufficient RAM)[/bold red]")
            console.print("[grey50]Warning: These models exceed your physical RAM and cannot run reliably without severe swap or crash.[/grey50]")
            table = Table(border_style="red")
            table.add_column("Model (Quantization)", style="bold red")
            table.add_column("Params", justify="right", style="grey50")
            table.add_column("Model Size", justify="right", style="grey50")
            table.add_column("Memory Fit", style="white")
            table.add_column("Proj. Speed (t/s)", justify="right", style="grey50")
            for row in oom_rows:
                table.add_row(row["display_name"], row["params"], row["size"], row["fit"], row["speed"])
            console.print(table)
            
    # Group capacity warnings
    warnings_oom = []
    warnings_swap = []
    warnings_storage = []
    
    for row in displayed_rows:
        status = row["status"]
        if status.startswith("OOM"):
            warnings_oom.append(row["raw_name"])
        elif status.startswith("Tight"):
            warnings_swap.append(row["raw_name"])
        
        if row["insufficient_storage"]:
            warnings_storage.append((row["raw_name"], row["weight_size_gb"], row["free_disk_gb"]))
            
    # Print warnings if any
    if warnings_oom or warnings_swap or warnings_storage:
        console.print("\n[bold orange3]System Capacity Warnings:[/bold orange3]")
        if warnings_oom:
            names_str = ", ".join(f"[bold red]{name}[/bold red]" for name in warnings_oom)
            console.print(f" • [bold red]OOM Warning[/bold red]: {names_str} exceed your physical RAM and will crash your system.")
        if warnings_swap:
            names_str = ", ".join(f"[bold yellow]{name}[/bold yellow]" for name in warnings_swap)
            console.print(f" • [bold yellow]Swap Warning[/bold yellow]: {names_str} exceed free memory and will trigger OS swap (expect severe ~10x slowdown).")
        if warnings_storage:
            free_disk = warnings_storage[0][2]
            names_str = ", ".join(f"{name} ({size:.1f} GB)" for name, size, _ in warnings_storage)
            console.print(f" • [bold yellow]Storage Warning[/bold yellow]: The following models require more storage than the available {free_disk:.2f} GB free: {names_str}.")
    console.print("")

@app.command(name="profile")
def profile_cmd():
    """
    Profiles the host hardware, runs a memory bandwidth benchmark,
    and displays detected hardware acceleration features.
    """
    console.print(Panel.fit(
        "[bold violet]Hardware Profiler[/bold violet] - Running live benchmarks...",
        border_style="violet"
    ))
    
    with console.status("[bold plum3]Benchmarking system memory and parsing architecture...[/bold plum3]", spinner="dots"):
        profile = get_hardware_profile()
        
    table = Table(title="[bold medium_purple3]Local Hardware Profile[/bold medium_purple3]", border_style="plum4")
    table.add_column("Property", style="bold cyan", justify="right")
    table.add_column("Value", style="white")
    
    table.add_row("OS / Platform", f"{profile['os']} ({profile['os_release']})")
    table.add_row("Processor Model", profile["cpu_brand"])
    table.add_row("CPU Architecture", profile["cpu_arch"])
    table.add_row("Physical CPU Cores", str(profile["cpu_cores_physical"]))
    table.add_row("Logical CPU Cores", str(profile["cpu_cores_logical"]))
    
    # Format Vector Extensions
    exts = profile["vector_extensions"]
    exts_str = ", ".join(f"[bold spring_green3]{e}[/bold spring_green3]" for e in exts) if exts else "[red]None[/red]"
    table.add_row("Vector Extensions", exts_str)
    
    # Format NPUs
    npus = profile["npu_devices"]
    npus_str = ", ".join(f"[bold dodger_blue2]{n}[/bold dodger_blue2]" for n in npus) if npus else "[grey50]None Detected[/grey50]"
    table.add_row("NPU / Accelerators", npus_str)
    
    table.add_row("Total RAM", f"{profile['total_ram_gb']:.2f} GB")
    table.add_row("Available Free RAM", f"{profile['free_ram_gb']:.2f} GB")
    table.add_row("Available Free Disk", f"{profile['free_disk_gb']:.2f} GB")
    
    gpu_bw = profile.get("estimated_gpu_bandwidth_gb_s", 0.0)
    if gpu_bw > 0.0:
        table.add_row("Est. GPU/Unified Bandwidth", f"[bold gold1]{gpu_bw:.2f} GB/s[/bold gold1]")
    
    # Bandwidth color-coding
    bw = profile["measured_bandwidth_gb_s"]
    if bw > 100:
        bw_style = "bold gold1" # High performance (Apple M-series or discrete GPU bus)
    elif bw > 40:
        bw_style = "bold spring_green3" # Mid-high PC RAM
    elif bw > 15:
        bw_style = "bold dark_orange" # Standard DDR4/DDR5 dual channel
    else:
        bw_style = "bold red" # Single-channel / low-end SBC
        
    table.add_row("Measured Memory Bandwidth", f"[{bw_style}]{bw:.2f} GB/s[/{bw_style}]")
    
    console.print(table)
    
    # Quick suggestion
    if bw < 15:
        console.print("\n[bold orange3]Note:[/bold orange3] Memory bandwidth is low (< 15 GB/s). Larger models will run slowly. Prefer highly quantized sub-3B models.")
    elif "neon" in exts and "dotprod" not in exts:
        console.print("\n[bold yellow]Note:[/bold yellow] NEON detected, but dotprod features are missing. 8-bit/4-bit quantization math will be handled via standard NEON vectorization.")

@app.command(name="models")
def list_models_cmd():
    """
    Lists all pre-registered models in the registry with their configurations.
    """
    table = Table(title="[bold medium_purple3]Pre-registered Edge Models[/bold medium_purple3]", border_style="plum4")
    table.add_column("Model Key", style="bold cyan")
    table.add_column("Display Name", style="white")
    table.add_column("Params", justify="right", style="magenta")
    table.add_column("Layers", justify="right", style="plum3")
    table.add_column("KV Heads", justify="right", style="dodger_blue1")
    table.add_column("GQA Ratio", justify="right", style="spring_green3")
    table.add_column("SSM / RNN?", style="yellow")
    table.add_column("Reasoning?", style="light_coral")
    
    for key, model in MODEL_REGISTRY.items():
        gqa_text = f"{model.gqa_ratio:.1f}x" if model.num_kv_heads > 0 else "N/A"
        table.add_row(
            key,
            model.display_name,
            f"{model.parameters_billions:.2f}B",
            str(model.num_layers),
            str(model.num_kv_heads),
            gqa_text,
            "Yes" if model.is_ssm else "No",
            "Yes" if model.is_reasoning else "No"
        )
        
    console.print(table)

@app.command(name="simulate")
def simulate_cmd(
    model_name: Optional[str] = typer.Option(
        None,
        "--model", "-m",
        help="Specify the model to simulate. If omitted, compares all models."
    ),
    quant: str = typer.Option(
        "q4_k_m",
        "--quant", "-q",
        help="Quantization format: fp16, q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m, q2_k"
    ),
    context: int = typer.Option(
        2048,
        "--context", "-c",
        help="Context window length in tokens."
    ),
    kv_quant: str = typer.Option(
        "fp16",
        "--kv-quant",
        help="KV Cache quantization: fp16, q8_0"
    ),
    show_all: bool = typer.Option(
        False,
        "--all", "-a",
        help="Show all simulated models. By default, only shows the top curated recommendations."
    )
):
    """
    Simulates performance projections for models on the local hardware.
    """
    # Profile hardware
    with console.status("[bold plum3]Profiling hardware capabilities...[/bold plum3]", spinner="dots"):
        hardware = get_hardware_profile()
        
    if quant.lower() not in QUANT_BITS:
        console.print(f"[bold red]Error:[/bold red] Invalid quantization format '{quant}'. Choose from: {', '.join(QUANT_BITS.keys())}")
        raise typer.Exit(1)
        
    models_to_sim = []
    if model_name:
        resolved_model, model_quant = resolve_model(model_name, quant)
        if not resolved_model:
            console.print(f"[bold red]Error:[/bold red] Model '{model_name}' not found.")
            raise typer.Exit(1)
        models_to_sim.append((resolved_model, model_quant))
    else:
        with console.status("[bold plum3]Pulling Hugging Face recommendations and merging registries...[/bold plum3]", spinner="dots"):
            models_to_sim = get_all_models_to_simulate(quant)
        
    title = f"LLM Simulation Profile (Context: {context}, KV: {kv_quant.upper()})"
    console.print(Panel.fit(
        f"[bold violet]{title}[/bold violet]",
        border_style="violet"
    ))
    
    family_best = {}
    simulated_results = []
    
    for model, model_quant in models_to_sim:
        sim = run_simulation(model, model_quant, context, hardware, kv_quant)
        
        if not show_all:
            family = get_model_family(model.display_name)
            status = sim["memory_status"]
            if status.startswith("Safe"):
                fit_val = 0
            elif status.startswith("Tight"):
                fit_val = 1
            else:
                fit_val = 2
            speed_val = sim["estimated_gpu_decode_speed_tps"] if sim["estimated_gpu_decode_speed_tps"] > 0.0 else sim["estimated_decode_speed_tps"]
            quant_bits = QUANT_BITS.get(model_quant.lower(), 4.5)
            score = (fit_val, -model.parameters_billions, -quant_bits, -speed_val)
            
            if family not in family_best or score < family_best[family][2]:
                family_best[family] = (model, model_quant, score, sim)
        else:
            simulated_results.append((model, model_quant, sim))
            
    if not show_all:
        for model, model_quant, _, sim in family_best.values():
            simulated_results.append((model, model_quant, sim))
            
    tier1_rows = []
    tier2_rows = []
    tier3_rows = []
    oom_rows = []
    
    for model, model_quant, sim in simulated_results:
        status = sim["memory_status"]
        color = sim["memory_color"]
        fit_str = f"[{color}]{status}[/{color}]"
        if sim["insufficient_storage"]:
            fit_str += "\n[yellow]💾 Low Disk[/yellow]"
        
        cpu_speed = sim["estimated_decode_speed_tps"]
        gpu_speed = sim["estimated_gpu_decode_speed_tps"]
        
        speed_val = gpu_speed if gpu_speed > 0.0 else cpu_speed
        
        if gpu_speed > 0.0:
            if gpu_speed < 5.0:
                gpu_style = "red"
            elif gpu_speed < 15.0:
                gpu_style = "yellow"
            else:
                gpu_style = "bold green"
            
            speed_str = f"[{gpu_style}]{gpu_speed:.1f} (GPU)[/{gpu_style}]"
            speed_str += f"\n[grey50]{cpu_speed:.1f} (CPU)[/grey50]"
            
            if sim["is_reasoning"]:
                eff_gpu_speed = sim["effective_gpu_decode_speed_tps"]
                speed_str += f"\n[grey50]({eff_gpu_speed:.1f} eff)[/grey50]"
        else:
            if cpu_speed == 0.0:
                speed_str = "[red]0.0[/red]"
            elif cpu_speed < 5.0:
                speed_str = f"[red]{cpu_speed:.1f}[/red]"
            elif cpu_speed < 15.0:
                speed_str = f"[yellow]{cpu_speed:.1f}[/yellow]"
            else:
                speed_str = f"[bold green]{cpu_speed:.1f}[/bold green]"
                
            if sim["is_reasoning"] and cpu_speed > 0.0:
                eff_speed = sim["effective_decode_speed_tps"]
                speed_str += f"\n[grey50]({eff_speed:.1f} eff)[/grey50]"
            
        # Prefill 1024 token latency
        if gpu_speed > 0.0:
            prefill_sec = sim["gpu_prefill_latencies_seconds"]["prompt_1024"]
        else:
            prefill_sec = sim["prefill_latencies_seconds"]["prompt_1024"]
            
        if prefill_sec > 100:
            prefill_str = "[red]Timeout / Too Slow[/red]"
        else:
            prefill_str = f"{prefill_sec:.2f}s"
            
        row_data = {
            "display_name": f"{model.display_name} ({model_quant.upper()})",
            "raw_name": model.display_name,
            "size": f"{sim['weight_size_gb']:.2f} GB",
            "kv_size": f"{sim['kv_cache_size_gb']:.2f} GB",
            "fit": fit_str,
            "speed": speed_str,
            "prefill_str": prefill_str,
            "params_num": model.parameters_billions,
            "speed_num": speed_val,
            "status": status,
            "insufficient_storage": sim["insufficient_storage"],
            "free_disk_gb": sim["free_disk_gb"],
            "weight_size_gb": sim["weight_size_gb"]
        }
        
        if status.startswith("OOM"):
            oom_rows.append(row_data)
        elif model.is_reasoning or model.parameters_billions >= 15.0 or speed_val < 10.0 or status.startswith("Tight"):
            tier3_rows.append(row_data)
        elif speed_val >= 30.0:
            tier1_rows.append(row_data)
        else:
            tier2_rows.append(row_data)
            
    # Sort
    def rec_sort_key(row):
        status = row["status"]
        if status.startswith("Safe"):
            fit_val = 0
        elif status.startswith("Tight"):
            fit_val = 1
        else:
            fit_val = 2
        return (fit_val, -row["params_num"], -row["speed_num"])
        
    tier1_rows.sort(key=rec_sort_key)
    tier2_rows.sort(key=rec_sort_key)
    tier3_rows.sort(key=rec_sort_key)
    oom_rows.sort(key=rec_sort_key)
    
    total_t1 = len(tier1_rows)
    total_t2 = len(tier2_rows)
    total_t3 = len(tier3_rows)
    total_oom = len(oom_rows)
    
    if not show_all:
        tier1_rows = tier1_rows[:5]
        tier2_rows = tier2_rows[:5]
        tier3_rows = tier3_rows[:5]
        oom_rows = oom_rows[:3]
        
    # Group capacity warnings
    warnings_oom = []
    warnings_swap = []
    warnings_storage = []
    
    displayed_rows = tier1_rows + tier2_rows + tier3_rows + oom_rows
    for row in displayed_rows:
        status = row["status"]
        if status.startswith("OOM"):
            warnings_oom.append(row["raw_name"])
        elif status.startswith("Tight"):
            warnings_swap.append(row["raw_name"])
        
        if row["insufficient_storage"]:
            warnings_storage.append((row["raw_name"], row["weight_size_gb"], row["free_disk_gb"]))
            
    # Render Tier 1
    if tier1_rows:
        console.print("\n[bold spring_green3]🚀 Tier 1: Fast & Lightweight (Real-Time Chat & Agents)[/bold spring_green3]")
        table = Table(border_style="spring_green4")
        table.add_column("Model (Quantization)", style="bold cyan")
        table.add_column("Model Size (GB)", justify="right", style="magenta")
        table.add_column("KV Cache (GB)", justify="right", style="dodger_blue1")
        table.add_column("Memory Fit", style="white")
        table.add_column("Proj. Speed (t/s)", justify="right", style="spring_green3")
        table.add_column("Prefill 1k (sec)", justify="right", style="gold1")
        for row in tier1_rows:
            table.add_row(row["display_name"], row["size"], row["kv_size"], row["fit"], row["speed"], row["prefill_str"])
        console.print(table)
        if not show_all and total_t1 > 5:
            console.print(f"   [grey50]➕ Showing top 5 of {total_t1} fast models. Use --all to view all.[/grey50]")
            
    # Render Tier 2
    if tier2_rows:
        console.print("\n[bold gold1]⚖️ Tier 2: Balanced / Standard (General Assistant & Coding)[/bold gold1]")
        table = Table(border_style="gold3")
        table.add_column("Model (Quantization)", style="bold cyan")
        table.add_column("Model Size (GB)", justify="right", style="magenta")
        table.add_column("KV Cache (GB)", justify="right", style="dodger_blue1")
        table.add_column("Memory Fit", style="white")
        table.add_column("Proj. Speed (t/s)", justify="right", style="spring_green3")
        table.add_column("Prefill 1k (sec)", justify="right", style="gold1")
        for row in tier2_rows:
            table.add_row(row["display_name"], row["size"], row["kv_size"], row["fit"], row["speed"], row["prefill_str"])
        console.print(table)
        if not show_all and total_t2 > 5:
            console.print(f"   [grey50]➕ Showing top 5 of {total_t2} balanced models. Use --all to view all.[/grey50]")
            
    # Render Tier 3
    if tier3_rows:
        console.print("\n[bold light_coral]🧠 Tier 3: Intelligence Max / Reasoning (Deep Analysis & Heavy Workloads)[/bold light_coral]")
        table = Table(border_style="light_coral")
        table.add_column("Model (Quantization)", style="bold cyan")
        table.add_column("Model Size (GB)", justify="right", style="magenta")
        table.add_column("KV Cache (GB)", justify="right", style="dodger_blue1")
        table.add_column("Memory Fit", style="white")
        table.add_column("Proj. Speed (t/s)", justify="right", style="spring_green3")
        table.add_column("Prefill 1k (sec)", justify="right", style="gold1")
        for row in tier3_rows:
            table.add_row(row["display_name"], row["size"], row["kv_size"], row["fit"], row["speed"], row["prefill_str"])
        console.print(table)
        if not show_all and total_t3 > 5:
            console.print(f"   [grey50]➕ Showing top 5 of {total_t3} reasoning models. Use --all to view all.[/grey50]")
            
    # Render OOM
    if oom_rows:
        console.print("\n[bold red]🚫 Exceeds System Capacity (Insufficient RAM)[/bold red]")
        table = Table(border_style="red")
        table.add_column("Model (Quantization)", style="bold red")
        table.add_column("Model Size (GB)", justify="right", style="grey50")
        table.add_column("KV Cache (GB)", justify="right", style="grey50")
        table.add_column("Memory Fit", style="white")
        table.add_column("Proj. Speed (t/s)", justify="right", style="grey50")
        table.add_column("Prefill 1k (sec)", justify="right", style="grey50")
        for row in oom_rows:
            table.add_row(row["display_name"], row["size"], row["kv_size"], row["fit"], row["speed"], row["prefill_str"])
        console.print(table)
        if not show_all and total_oom > 3:
            console.print(f"   [grey50]➕ And {total_oom - 3} other models that exceed your system memory capacity. Use --all to view all.[/grey50]")
            
    # Legend
    console.print("\n[bold white]Legend & Notes:[/bold white]")
    console.print(" • [bold green]Safe[/bold green]: Fits in available free memory. No swapping.")
    console.print(" • [bold yellow]Tight[/bold yellow]: Exceeds free memory but fits total RAM. Performance suffers from swapping (~10x slowdown).")
    console.print(" • [bold red]OOM[/bold red]: Exceeds total system RAM. Running this model will crash.")
    console.print(" • [grey50]eff[/grey50]: Effective throughput for thinking models, factoring in generated thinking steps.")
    
    if warnings_oom or warnings_swap or warnings_storage:
        console.print("\n[bold orange3]System Capacity Warnings:[/bold orange3]")
        if warnings_oom:
            names_str = ", ".join(f"[bold red]{name}[/bold red]" for name in warnings_oom)
            console.print(f" • [bold red]OOM Warning[/bold red]: {names_str} exceed your physical RAM and will crash your system.")
        if warnings_swap:
            names_str = ", ".join(f"[bold yellow]{name}[/bold yellow]" for name in warnings_swap)
            console.print(f" • [bold yellow]Swap Warning[/bold yellow]: {names_str} exceed free memory and will trigger OS swap (expect severe ~10x slowdown).")
        if warnings_storage:
            free_disk = warnings_storage[0][2]
            names_str = ", ".join(f"{name} ({size:.1f} GB)" for name, size, _ in warnings_storage)
            console.print(f" • [bold yellow]Storage Warning[/bold yellow]: The following models require more storage than the available {free_disk:.2f} GB free: {names_str}.")
    console.print("")

@app.command(name="roofline")
def roofline_cmd(
    model_name: str = typer.Option(
        "llama-3.2-3b",
        "--model", "-m",
        help="Specify the model key (e.g. llama-3.2-3b)."
    ),
    quant: str = typer.Option(
        "q4_k_m",
        "--quant", "-q",
        help="Quantization format: fp16, q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m, q2_k"
    ),
    context: int = typer.Option(
        2048,
        "--context", "-c",
        help="Context window length in tokens."
    ),
    kv_quant: str = typer.Option(
        "fp16",
        "--kv-quant",
        help="KV Cache quantization: fp16, q8_0"
    ),
    use_gpu: bool = typer.Option(
        True,
        "--gpu/--cpu",
        help="Use GPU specifications for unified memory architectures if available."
    )
):
    """
    Renders an ASCII Roofline Model plot for a specific model on the local hardware.
    """
    # Profile hardware
    with console.status("[bold plum3]Profiling hardware capabilities...[/bold plum3]", spinner="dots"):
        hardware = get_hardware_profile()
        
    resolved_model, model_quant = resolve_model(model_name, quant)
    if not resolved_model:
        console.print(f"[bold red]Error:[/bold red] Model '{model_name}' not found.")
        raise typer.Exit(1)
        
    if quant.lower() not in QUANT_BITS:
        console.print(f"[bold red]Error:[/bold red] Invalid quantization format '{quant}'. Choose from: {', '.join(QUANT_BITS.keys())}")
        raise typer.Exit(1)
        
    model = resolved_model
    sim = run_simulation(model, model_quant, context, hardware, kv_quant)
    
    # Determine the target hardware parameters (CPU vs GPU)
    cpu_brand = hardware.get("cpu_brand", "Unknown CPU")
    gpu_bw = hardware.get("estimated_gpu_bandwidth_gb_s", 0.0)
    has_gpu = gpu_bw > 0.0 and use_gpu
    
    if has_gpu:
        device_name = "GPU (Unified Memory)"
        bandwidth = gpu_bw
        peak_gflops = estimate_gpu_gflops(cpu_brand)
        if peak_gflops == 0.0:
            # fallback if GPU GFLOPS couldn't be estimated
            peak_gflops = sim["cpu_gflops_estimated"] * 10.0
        # Calculate actual operating points in GFLOPS
        decode_gflops = sim["estimated_gpu_decode_speed_tps"] * 2.0 * model.parameters_billions
        prefill_gflops = peak_gflops # prefill on GPU runs at or near peak tensor capability
        decode_tps = sim["estimated_gpu_decode_speed_tps"]
    else:
        device_name = "CPU"
        bandwidth = hardware["measured_bandwidth_gb_s"]
        peak_gflops = sim["cpu_gflops_estimated"]
        decode_gflops = sim["estimated_decode_speed_tps"] * 2.0 * model.parameters_billions
        prefill_gflops = sim["prefill_speed_tps"] * 2.0 * model.parameters_billions
        decode_tps = sim["estimated_decode_speed_tps"]
        
    # Operational Intensities from simulator
    decode_intensity = sim["decode_intensity"]
    prefill_intensity = sim["prefill_intensity"]
    
    elbow_intensity = peak_gflops / bandwidth if bandwidth > 0 else 0.0
    
    # Construct the ASCII grid (12 rows, 50 columns)
    grid = [[" " for _ in range(50)] for _ in range(12)]
    
    # Draw the Roofline curve
    # x ranges from log10(0.1) = -1.0 to log10(10000) = 4.0
    for col in range(50):
        x_val = -1.0 + col * 5.0 / 49
        intensity = 10 ** x_val
        perf = min(peak_gflops, bandwidth * intensity)
        row = int(round(perf / (1.2 * peak_gflops) * 11)) if peak_gflops > 0 else 0
        if 0 <= row < 12:
            char = "═" if perf >= peak_gflops else "/"
            grid[row][col] = char
            
    # Plot Operating Points
    import math
    
    # Decode Point
    col_dec = -1
    row_dec = -1
    if decode_intensity > 0 and peak_gflops > 0:
        log_dec = math.log10(decode_intensity)
        col_dec = int(round(49 * (log_dec - (-1.0)) / 5.0))
        row_dec = int(round(decode_gflops / (1.2 * peak_gflops) * 11))
        col_dec = max(0, min(49, col_dec))
        row_dec = max(0, min(11, row_dec))
        grid[row_dec][col_dec] = "[bold green]D[/bold green]"
        
    # Prefill Point
    col_pref = -1
    row_pref = -1
    if prefill_intensity > 0 and peak_gflops > 0:
        log_pref = math.log10(prefill_intensity)
        col_pref = int(round(49 * (log_pref - (-1.0)) / 5.0))
        row_pref = int(round(prefill_gflops / (1.2 * peak_gflops) * 11))
        col_pref = max(0, min(49, col_pref))
        row_pref = max(0, min(11, row_pref))
        grid[row_pref][col_pref] = "[bold gold1]P[/bold gold1]"
        
    # Print Title Panel
    console.print(Panel(
        f"[bold plum3]Roofline Performance Analysis[/bold plum3]\n"
        f"Model: [cyan]{model.display_name}[/cyan] ({model_quant.upper()})\n"
        f"Hardware: [bold spring_green3]{cpu_brand}[/bold spring_green3] running on [bold magenta]{device_name}[/bold magenta]",
        border_style="plum4"
    ))
    
    # Print the graph
    console.print(f"[bold white]Performance Ceiling: {peak_gflops:.1f} GFLOPS | Bandwidth Limit: {bandwidth:.1f} GB/s | Elbow: {elbow_intensity:.2f} FLOPs/Byte[/bold white]\n")
    
    for r in range(11, -1, -1):
        y_val = r * (1.2 * peak_gflops) / 11
        label = f"{y_val:6.1f} GFLOPS"
        row_chars = "".join(grid[r])
        # Add ticks to label
        console.print(f"{label:12s} │ {row_chars}")
        
    # X-Axis Ticks
    ticks = [" " for _ in range(50)]
    ticks[0] = "┴"
    ticks[10] = "┴"
    ticks[20] = "┴"
    ticks[29] = "┴"
    ticks[39] = "┴"
    ticks[49] = "┴"
    console.print("             " + "─" * 50)
    console.print("             " + "".join(ticks))
    
    # X-Axis Labels
    labels = [" " for _ in range(60)]
    def write_label(text, index):
        for i, c in enumerate(text):
            if index + i < len(labels):
                labels[index + i] = c
                
    write_label("0.1", 0)
    write_label("1.0", 10)
    write_label("10", 20)
    write_label("100", 29)
    write_label("1000", 39)
    write_label("10000", 49)
    console.print("             " + "".join(labels).rstrip())
    console.print("                             [bold]Arithmetic Intensity (FLOPs/Byte)[/bold]\n")
    
    # Legend
    console.print("[bold white]Graph Key:[/bold white]")
    console.print(" • [bold green]D (Decode Point)[/bold green]: Operational point during single-token generation.")
    console.print(f"   - Intensity: [cyan]{decode_intensity:.2f} FLOPs/Byte[/cyan] | Projected Performance: [cyan]{decode_gflops:.1f} GFLOPS[/cyan]")
    console.print(f"   - Bottleneck: {'[bold red]Memory Bandwidth Limited[/bold red]' if decode_intensity < elbow_intensity else '[bold yellow]Compute Limited[/bold yellow]'}")
    console.print(f"   - Generation Speed: [bold spring_green3]{decode_tps:.1f} tokens/second[/bold spring_green3]")
    console.print(" • [bold gold1]P (Prefill Point)[/bold gold1]: Operational point during prompt ingestion (1024 tokens).")
    console.print(f"   - Intensity: [cyan]{prefill_intensity:.2f} FLOPs/Byte[/cyan] | Projected Performance: [cyan]{prefill_gflops:.1f} GFLOPS[/cyan]")
    console.print(f"   - Bottleneck: {'[bold red]Memory Bandwidth Limited[/bold red]' if prefill_intensity < elbow_intensity else '[bold yellow]Compute Limited[/bold yellow]'}\n")

if __name__ == "__main__":
    app()
