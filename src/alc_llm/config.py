from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class StudyConfig:
    controller: str = "fixed_alc"
    solver_seed: int = 21
    local_evaluations: int = 160
    structural_rounds: int = 24
    structural_candidates: int = 5
    common_references: int = 3
    initial_rho: float = 20.0
    structural_rho_min: float = 20.0
    structural_rho_max: float = 10000.0
    timing_rho: float = 3000.0
    timing_rho_min: float = 1500.0
    timing_rho_max: float = 6000.0
    max_timing_rho_changes: int = 12
    score_weight: float = 20.0
    coupling_tolerance_hours: float = 0.01
    target_tolerance_hours: float = 0.01
    replay_tolerance_hours: float = 0.01
    consecutive_passes: int = 3
    max_total_rounds: int | None = None
    max_structural_evaluations: int | None = None
    max_qp_calls: int | None = None
    max_wall_seconds: float | None = None
    adaptive_residual_ratio: float = 10.0

    policy_fingerprint: str = "none"
    controller_seed: int | None = None
    rule_wait_threshold: float = 0.5
    rule_stall_window: int = 5

    def __post_init__(self):
        if self.controller_seed is not None and type(self.controller_seed) is not int:
            raise ValueError("controller_seed must be an integer")
        if self.controller not in {"fixed_alc", "adaptive_alc", "rule_alc", "random_action_alc", "llm_alc"}:
            raise ValueError("Unknown controller")
        for key in ("local_evaluations", "structural_rounds", "structural_candidates",
                    "common_references", "consecutive_passes", "rule_stall_window"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.structural_candidates < self.common_references + 2:
            raise ValueError("Reserve two candidate slots after the common references")
        for key in ("max_total_rounds", "max_structural_evaluations", "max_qp_calls"):
            value = getattr(self, key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{key} must be None or a positive integer")
        for key in ("score_weight", "coupling_tolerance_hours", "target_tolerance_hours",
                    "replay_tolerance_hours", "adaptive_residual_ratio", "rule_wait_threshold"):
            if not 0 < getattr(self, key) < float("inf"):
                raise ValueError(f"{key} must be finite and positive")
        for lo, value, hi in ((self.structural_rho_min, self.initial_rho, self.structural_rho_max),
                              (self.timing_rho_min, self.timing_rho, self.timing_rho_max)):
            if not 0 < lo <= value <= hi < float("inf"):
                raise ValueError("Invalid penalty interval")
        if self.max_timing_rho_changes < 0:
            raise ValueError("max_timing_rho_changes must be nonnegative")
        if self.max_wall_seconds is not None and not 0 < self.max_wall_seconds < float("inf"):
            raise ValueError("max_wall_seconds must be finite and positive")

    def as_dict(self):
        return asdict(self)
