from dataclasses import dataclass
import json
import os


@dataclass
class ModelConfig:
    """精简模型配置，直接从 HuggingFace config.json 加载。"""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 40960
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    bos_token_id: int = 151643
    eos_token_id: int = 151645

    @classmethod
    def from_pretrained(cls, model_dir: str) -> "ModelConfig":
        cfg_path = os.path.join(model_dir, "config.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        head_dim = raw.get("head_dim") or (raw["hidden_size"] // raw["num_attention_heads"])
        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            head_dim=head_dim,
            rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
            rope_theta=float(raw.get("rope_theta", 1_000_000.0)),
            max_position_embeddings=raw.get("max_position_embeddings", 40960),
            tie_word_embeddings=raw.get("tie_word_embeddings", True),
            attention_bias=raw.get("attention_bias", False),
            bos_token_id=raw.get("bos_token_id", 151643),
            eos_token_id=raw.get("eos_token_id", 151645),
        )
