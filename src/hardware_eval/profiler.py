import os
import sys
import time
import platform
import subprocess
import shutil
from typing import Dict, List, Any, Tuple
import numpy as np

try:
    REAL_DISK_FREE_GB = shutil.disk_usage("/").free / (1024**3)
except Exception:
    REAL_DISK_FREE_GB = 100.0


def get_system_ram() -> Tuple[float, float]:
    """
    Returns (total_ram_gb, free_ram_gb).
    Uses /proc/meminfo on Linux and sysctl/vm_stat on macOS.
    """
    total_gb = 0.0
    free_gb = 0.0
    system = platform.system()
    
    if system == "Linux":
        try:
            with open("/proc/meminfo", "r") as f:
                meminfo = {}
                for line in f:
                    parts = line.split(":")
                    if len(parts) == 2:
                        meminfo[parts[0].strip()] = parts[1].strip()
            
            # MemTotal and MemAvailable are in kB
            if "MemTotal" in meminfo:
                total_gb = float(meminfo["MemTotal"].split()[0]) / (1024 * 1024)
            if "MemAvailable" in meminfo:
                free_gb = float(meminfo["MemAvailable"].split()[0]) / (1024 * 1024)
            elif "MemFree" in meminfo:
                free_gb = float(meminfo["MemFree"].split()[0]) / (1024 * 1024)
        except Exception:
            pass
            
    elif system == "Darwin":
        try:
            # Get total memory via sysctl
            total_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).decode().strip())
            total_gb = total_bytes / (1024**3)
            
            # Get page size
            page_size = int(subprocess.check_output(["sysctl", "-n", "hw.pagesize"]).decode().strip())
            
            # Get VM statistics
            vm_stat = subprocess.check_output(["vm_stat"]).decode()
            vm_lines = vm_stat.split("\n")
            stats = {}
            for line in vm_lines:
                if ":" in line:
                    parts = line.split(":")
                    key = parts[0].strip()
                    val = parts[1].strip().replace(".", "")
                    try:
                        stats[key] = int(val)
                    except ValueError:
                        pass
            
            # On macOS, available memory (that can be allocated without swap pressure)
            # is free memory + inactive memory + speculative memory + purgeable memory.
            free_pages = stats.get("Pages free", 0)
            inactive_pages = stats.get("Pages inactive", 0)
            speculative_pages = stats.get("Pages speculative", 0)
            purgeable_pages = stats.get("Pages purgeable", 0)
            
            free_bytes = (free_pages + inactive_pages + speculative_pages + purgeable_pages) * page_size
            free_gb = free_bytes / (1024**3)
        except Exception:
            pass
            
    # Fallback to os.sysconf if others fail
    if total_gb == 0.0:
        try:
            pagesize = os.sysconf("SC_PAGE_SIZE")
            num_pages = os.sysconf("SC_PHYS_PAGES")
            total_gb = (num_pages * pagesize) / (1024**3)
            # Cannot easily get free RAM via sysconf, set it to total * 0.5 as fallback
            free_gb = total_gb * 0.5
        except Exception:
            # Hard fallback
            total_gb = 8.0
            free_gb = 4.0
            
    return total_gb, free_gb

def get_cpu_info() -> Dict[str, Any]:
    """
    Detects CPU model, core counts, architecture, and instruction extensions
    useful for LLM execution (NEON, ASIMD, dotprod, AVX2, AVX512, etc.).
    """
    info = {
        "arch": platform.machine(),
        "processor": platform.processor(),
        "cores_physical": 0,
        "cores_logical": os.cpu_count() or 1,
        "vector_extensions": [],
        "npu_devices": []
    }
    
    system = platform.system()
    
    # Try physical core detection
    if system == "Darwin":
        try:
            info["cores_physical"] = int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"]).decode().strip())
        except Exception:
            info["cores_physical"] = info["cores_logical"]
    elif system == "Linux":
        try:
            # Read unique core ids from cpuinfo
            cores = set()
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if "core id" in line:
                        cores.add(line.split(":")[1].strip())
            info["cores_physical"] = len(cores) if cores else info["cores_logical"]
        except Exception:
            info["cores_physical"] = info["cores_logical"]
            
    if info["cores_physical"] == 0:
        info["cores_physical"] = info["cores_logical"]

    # Detect Vector Extensions
    if system == "Linux":
        # Check ARM flags in /proc/cpuinfo
        try:
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if line.startswith("Features") or line.startswith("flags"):
                        flags = line.split(":")[1].strip().lower().split()
                        # ARM extensions
                        for flag in ["neon", "asimd", "dotprod", "i8mm", "sve", "sve2"]:
                            if flag in flags:
                                info["vector_extensions"].append(flag)
                        # x86 extensions
                        for flag in ["avx", "avx2", "avx512f", "avx512bw", "avx512vnni", "fma", "f16c"]:
                            if flag in flags:
                                info["vector_extensions"].append(flag)
                        break
        except Exception:
            pass
    elif system == "Darwin":
        # Check Apple Silicon features
        try:
            # In macOS, neon is standard on arm64
            if info["arch"] == "arm64":
                info["vector_extensions"].append("neon")
                info["vector_extensions"].append("asimd")
                
                # Check for other hardware optionals
                options = [
                    ("hw.optional.armv8_2_fphp", "fp16"),
                    ("hw.optional.arm.FEAT_DotProd", "dotprod"),
                    ("hw.optional.arm.FEAT_I8MM", "i8mm")
                ]
                for sysctl_name, short_name in options:
                    try:
                        val = subprocess.check_output(
                            ["sysctl", "-n", sysctl_name],
                            stderr=subprocess.DEVNULL
                        ).decode().strip()
                        if val == "1":
                            info["vector_extensions"].append(short_name)
                    except Exception:
                        pass
            else:
                # Intel Mac flags
                flags_str = subprocess.check_output(["sysctl", "-n", "machdep.cpu.features"]).decode().lower()
                flags = flags_str.split()
                ext_str = subprocess.check_output(["sysctl", "-n", "machdep.cpu.leaf7_features"]).decode().lower()
                flags.extend(ext_str.split())
                for flag in ["avx", "avx2", "avx512f", "fma"]:
                    if flag in flags:
                        info["vector_extensions"].append(flag)
        except Exception:
            pass

    # Detect NPUs / specialized edge accelerators
    if system == "Linux":
        # Check for Rockchip NPU
        if os.path.exists("/dev/rknpu") or os.path.exists("/dev/rknpu_service"):
            info["npu_devices"].append("Rockchip NPU")
        # Check for Hailo-8
        if os.path.exists("/dev/hailo0"):
            info["npu_devices"].append("Hailo-8 NPU")
        # Check for Coral TPU
        if os.path.exists("/dev/apex_0"):
            info["npu_devices"].append("Google Coral Edge TPU")
    elif system == "Darwin":
        if info["arch"] == "arm64":
            info["npu_devices"].append("Apple Neural Engine (ANE)")
            
    return info

def benchmark_memory_bandwidth(size_mb: int = 64, iterations: int = 15) -> float:
    """
    Measures local RAM bandwidth in GB/s using an array copy test.
    Allocates arrays of `size_mb` MB to bypass CPU cache levels (L1/L2/L3),
    performs a copy, and measures execution time.
    """
    # 1 element in float64 is 8 bytes.
    num_elements = (size_mb * 1024 * 1024) // 8
    
    # Pre-allocate to isolate timing to memory transfer
    try:
        a = np.ones(num_elements, dtype=np.float64)
        b = np.empty(num_elements, dtype=np.float64)
    except MemoryError:
        # If memory is extremely low, scale down sizes to prevent crashing
        num_elements = (16 * 1024 * 1024) // 8
        size_mb = 16
        a = np.ones(num_elements, dtype=np.float64)
        b = np.empty(num_elements, dtype=np.float64)

    # Warmup
    np.copyto(b, a)
    
    start_time = time.perf_counter()
    for _ in range(iterations):
        np.copyto(b, a)
    end_time = time.perf_counter()
    
    elapsed = end_time - start_time
    
    # Total GB transferred (1 read of size_mb + 1 write of size_mb = 2 * size_mb)
    total_gb = (2.0 * size_mb * iterations) / 1024.0
    bandwidth_gb_s = total_gb / elapsed
    
    return bandwidth_gb_s

def get_cpu_brand() -> str:
    """Returns the processor brand string or model name."""
    system = platform.system()
    if system == "Darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
        except Exception:
            return platform.processor()
    elif system == "Linux":
        try:
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if "model name" in line or "Processor" in line:
                        return line.split(":")[1].strip()
        except Exception:
            pass
    return platform.processor()

def estimate_gpu_bandwidth(cpu_brand: str) -> float:
    """Estimates the available GPU unified memory bandwidth in GB/s if applicable."""
    brand_lower = cpu_brand.lower()
    
    # Check for Apple Silicon Unified Memory
    if "apple" in brand_lower:
        if "ultra" in brand_lower:
            return 800.0
        elif "max" in brand_lower:
            return 400.0
        elif "pro" in brand_lower:
            if "m4" in brand_lower:
                return 273.0
            return 200.0
        else: # base M1/M2/M3/M4
            if "m4" in brand_lower:
                return 120.0
            elif "m2" in brand_lower or "m3" in brand_lower:
                return 100.0
            return 68.0
            
    # Check for Nvidia GPU via nvidia-smi
    try:
        out = subprocess.check_output([
            "nvidia-smi", 
            "--query-gpu=name", 
            "--format=csv,noheader,nounits"
        ]).decode().strip().lower()
        if out:
            if "4090" in out: return 1008.0
            if "4080" in out: return 716.0
            if "4070" in out: return 504.0
            if "3090" in out: return 936.0
            if "3080" in out: return 760.0
            if "a100" in out: return 1555.0
            if "h100" in out: return 3350.0
            if "t4" in out: return 320.0
            return 250.0
    except Exception:
        pass
        
    return 0.0

def get_hardware_profile() -> Dict[str, Any]:
    """
    Runs full profile of local system hardware, including memory bandwidth benchmark.
    """
    total_ram, free_ram = get_system_ram()
    cpu_info = get_cpu_info()
    cpu_brand = get_cpu_brand()
    
    # Run the bandwidth test (approx 0.2 - 0.5s execution time)
    bandwidth = benchmark_memory_bandwidth()
    
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "cpu_arch": cpu_info["arch"],
        "cpu_brand": cpu_brand,
        "cpu_cores_physical": cpu_info["cores_physical"],
        "cpu_cores_logical": cpu_info["cores_logical"],
        "vector_extensions": cpu_info["vector_extensions"],
        "npu_devices": cpu_info["npu_devices"],
        "total_ram_gb": total_ram,
        "free_ram_gb": free_ram,
        "free_disk_gb": REAL_DISK_FREE_GB,
        "measured_bandwidth_gb_s": bandwidth,
        "estimated_gpu_bandwidth_gb_s": estimate_gpu_bandwidth(cpu_brand)
    }
