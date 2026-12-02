from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class LoopConfig:
    core_start: int
    core_end: int
    T: int = 2
    coda_lora_layers: int = 0
    entry_rank: int = 128
    mixer_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.0
    slots: int = 7
    per_pass_conditioning: bool = True
    activation_checkpointing: bool = False
    train_passes: tuple[int, ...] = ()

    @property
    def t_max(self) -> int:
        return max(self.train_passes, default=self.T)

    def __post_init__(self):
        if not 0 <= self.core_start < self.core_end or self.coda_lora_layers < 0:
            raise ValueError("Invalid core or coda interval")
        if min(self.entry_rank, self.mixer_rank, self.lora_rank) < 1:
            raise ValueError("Adapter ranks must be positive")
        if not isfinite(self.lora_alpha) or self.lora_alpha <= 0:
            raise ValueError("lora_alpha must be finite and positive")
        if (
            self.slots < 2 or not 2 <= self.T <= self.slots + 1
            or any(type(p) is not int or not 2 <= p <= self.slots + 1 for p in self.train_passes)
            or self.T > self.t_max
        ):
            raise ValueError("Training requires slots >= 2 and 2 <= T <= slots + 1")

    def pass_slots(self, pass_index: int, passes: int) -> tuple[int, int]:
        cap = self.t_max - 2  # Match the plugin's t_max clamp when evaluating beyond training T.
        return min(pass_index - 1, cap), min(passes - 1 - pass_index, cap)
