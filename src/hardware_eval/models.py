from dataclasses import dataclass
from typing import Optional

@dataclass
class ModelConfig:
    name: str
    display_name: str
    parameters_billions: float
    num_layers: int
    num_heads: int          # Query heads (H_q)
    num_kv_heads: int       # Key-Value heads (H_kv)
    hidden_size: int        # Hidden dimension (d_model)
    head_dim: int = 128     # Dimension per head (usually hidden_size / num_heads)
    is_moe: bool = False
    num_experts: int = 0
    num_active_experts: int = 0
    is_ssm: bool = False    # State Space Model (like Mamba) with O(1) state size instead of O(N) KV cache
    is_reasoning: bool = False  # Thinking model (DeepSeek-R1 etc.)

    @property
    def gqa_ratio(self) -> float:
        """Returns H_q / H_kv. If 1, it is Multi-Head Attention (MHA). If > 1, Grouped-Query Attention (GQA)."""
        return self.num_heads / self.num_kv_heads

# A curated registry of models optimized for edge devices and SBCs (Raspberry Pi, Orange Pi, Jetson, etc.)
MODEL_REGISTRY: dict[str, ModelConfig] = {
    # Llama 3.2
    "llama-3.2-1b": ModelConfig(
        name="llama-3.2-1b",
        display_name="Llama 3.2 1B Instruct",
        parameters_billions=1.23,
        num_layers=16,
        num_heads=32,
        num_kv_heads=8,
        hidden_size=2048,
        head_dim=64, # 2048 / 32 = 64
    ),
    "llama-3.2-3b": ModelConfig(
        name="llama-3.2-3b",
        display_name="Llama 3.2 3B Instruct",
        parameters_billions=3.21,
        num_layers=28,
        num_heads=32,
        num_kv_heads=8,
        hidden_size=3072,
        head_dim=96, # 3072 / 32 = 96
    ),
    # Qwen 2.5
    "qwen-2.5-0.5b": ModelConfig(
        name="qwen-2.5-0.5b",
        display_name="Qwen 2.5 0.5B Instruct",
        parameters_billions=0.49,
        num_layers=24,
        num_heads=14,
        num_kv_heads=2,
        hidden_size=896,
        head_dim=64,
    ),
    "qwen-2.5-1.5b": ModelConfig(
        name="qwen-2.5-1.5b",
        display_name="Qwen 2.5 1.5B Instruct",
        parameters_billions=1.54,
        num_layers=28,
        num_heads=12,
        num_kv_heads=2,
        hidden_size=1536,
        head_dim=128,
    ),
    "qwen-2.5-3b": ModelConfig(
        name="qwen-2.5-3b",
        display_name="Qwen 2.5 3B Instruct",
        parameters_billions=3.09,
        num_layers=36,
        num_heads=16,
        num_kv_heads=2,
        hidden_size=2048,
        head_dim=128,
    ),
    "qwen-2.5-7b": ModelConfig(
        name="qwen-2.5-7b",
        display_name="Qwen 2.5 7B Instruct",
        parameters_billions=7.61,
        num_layers=28,
        num_heads=28,
        num_kv_heads=4,
        hidden_size=3584,
        head_dim=128,
    ),
    # DeepSeek R1 Distills
    "deepseek-r1-1.5b": ModelConfig(
        name="deepseek-r1-1.5b",
        display_name="DeepSeek R1 Distill Qwen 1.5B",
        parameters_billions=1.54,
        num_layers=28,
        num_heads=12,
        num_kv_heads=2,
        hidden_size=1536,
        head_dim=128,
        is_reasoning=True,
    ),
    "deepseek-r1-7b": ModelConfig(
        name="deepseek-r1-7b",
        display_name="DeepSeek R1 Distill Qwen 7B",
        parameters_billions=7.61,
        num_layers=28,
        num_heads=28,
        num_kv_heads=4,
        hidden_size=3584,
        head_dim=128,
        is_reasoning=True,
    ),
    # Phi-3.5
    "phi-3.5-mini": ModelConfig(
        name="phi-3.5-mini",
        display_name="Phi 3.5 Mini Instruct",
        parameters_billions=3.82,
        num_layers=32,
        num_heads=32,
        num_kv_heads=32, # Multi-Head Attention! No GQA.
        hidden_size=3072,
        head_dim=96,
    ),
    # State Space Models (Linear Attention)
    "mamba-2-2.7b": ModelConfig(
        name="mamba-2-2.7b",
        display_name="Mamba-2 2.7B",
        parameters_billions=2.7,
        num_layers=64,
        num_heads=0,       # No standard multi-head attention KV cache
        num_kv_heads=0,
        hidden_size=2560,
        is_ssm=True,
    ),
    # Gemma 2 27B
    "gemma-2-27b": ModelConfig(
        name="gemma-2-27b",
        display_name="Gemma 2 27B",
        parameters_billions=27.2,
        num_layers=46,
        num_heads=32,
        num_kv_heads=16,
        hidden_size=4608,
        head_dim=128,
    ),
    # Qwen 3
    "qwen-3-4b": ModelConfig(
        name="qwen-3-4b",
        display_name="Qwen 3 4B Instruct",
        parameters_billions=4.01,
        num_layers=36,
        num_heads=32,
        num_kv_heads=8,
        hidden_size=2560,
        head_dim=80,
    ),
    "qwen-3-4b-thinking": ModelConfig(
        name="qwen-3-4b-thinking",
        display_name="Qwen 3 4B Thinking",
        parameters_billions=4.01,
        num_layers=36,
        num_heads=32,
        num_kv_heads=8,
        hidden_size=2560,
        head_dim=80,
        is_reasoning=True,
    ),
    "qwen-3-8b": ModelConfig(
        name="qwen-3-8b",
        display_name="Qwen 3 8B Instruct",
        parameters_billions=8.2,
        num_layers=36,
        num_heads=32,
        num_kv_heads=8,
        hidden_size=4096,
        head_dim=128,
    ),
    # DeepSeek R1 Llama Distill
    "deepseek-r1-llama-8b": ModelConfig(
        name="deepseek-r1-llama-8b",
        display_name="DeepSeek R1 Distill Llama 8B",
        parameters_billions=8.03,
        num_layers=32,
        num_heads=32,
        num_kv_heads=8,
        hidden_size=4096,
        head_dim=128,
        is_reasoning=True,
    ),
    # Phi 4
    "phi-4-mini": ModelConfig(
        name="phi-4-mini",
        display_name="Phi 4 Mini Instruct",
        parameters_billions=3.82,
        num_layers=32,
        num_heads=24,
        num_kv_heads=8,
        hidden_size=3072,
        head_dim=128,
    ),
    # Gemma 4 26B
    "gemma-4-26b": ModelConfig(
        name="gemma-4-26b",
        display_name="Gemma 4 26B Instruct",
        parameters_billions=26.0,
        num_layers=48,
        num_heads=32,
        num_kv_heads=16,
        hidden_size=4096,
        head_dim=128,
    ),
}

