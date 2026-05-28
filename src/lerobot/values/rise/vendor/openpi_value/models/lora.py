from dataclasses import dataclass


@dataclass
class LoRAConfig:
    rank: int
    alpha: float = 1.0
    rslora: bool = False
