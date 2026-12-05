"""Chain the stages: fluids -> turbine -> drivetrain."""
from __future__ import annotations

from dataclasses import dataclass

from sizer import drivetrain, fluids, turbine
from sizer.config import MM, section_hash
from sizer.interfaces import DrivetrainResult, FluidsTrace, TurbineDesign, TurbineShaftModel, check_grid

_FLUIDS_CACHE: dict[str, FluidsTrace] = {}


@dataclass
class CaseResult:
    cfg: dict
    fluids: FluidsTrace
    design: TurbineDesign
    shaft: TurbineShaftModel
    drivetrain: DrivetrainResult

    @property
    def score_j(self) -> float:
        return self.drivetrain.energy_j if self.design.feasible else 0.0

    def summary(self) -> dict:
        d, f, e = self.design, self.fluids, self.drivetrain
        g = d.geometry
        return {
            "feasible": d.feasible, "message": d.message,
            "energy_kJ": e.energy_j / 1e3, "avg_power_W": e.average_power_w, "peak_1s_W": e.peak_1s_power_w,
            "design_shaft_W": d.shaft_power, "eta_ts": d.eta_ts, "u_over_c0": d.velocity_ratio,
            "p_t0_bar": d.p_t0 / 1e5, "T_t0_K": d.T_t0, "mdot_g_s": d.mdot * 1e3,
            "air_used_kg": f.meta["air_used_kg"],
            "tank_p_end_bar": f.tank_pressure[-1] / 1e5, "tank_T_end_K": f.tank_temperature[-1],
            "D_tip_mm": g.get("D_tip", 0) / MM, "blade_h_mm": g.get("blade_height", 0) / MM,
            "tip_speed_m_s": g.get("tip_speed", 0), "stator_exit_mach": g.get("stator_exit_mach", 0),
            "final_rpm": float(e.turbine_rpm[-1]),
        }


def get_fluids(cfg: dict) -> FluidsTrace:
    """Blowdown depends only on fluids/ambient/duration, so cache it across sweep points."""
    key = section_hash(cfg["fluids"], cfg["ambient"], cfg["run"]["duration_s"], cfg["run"]["sample_rate_hz"])
    if key not in _FLUIDS_CACHE:
        _FLUIDS_CACHE[key] = fluids.run_blowdown(cfg)
    return _FLUIDS_CACHE[key]


def run_case(cfg: dict) -> CaseResult:
    rate = float(cfg["run"]["sample_rate_hz"])
    trace = get_fluids(cfg)
    check_grid(trace.time, rate, "fluids output")
    design = turbine.design_turbine(cfg, trace)
    shaft = turbine.build_shaft_model(cfg, trace, design)
    check_grid(shaft.time, rate, "turbine output")
    dt_result = drivetrain.evaluate(shaft, cfg)
    check_grid(dt_result.time, rate, "drivetrain output")
    return CaseResult(cfg=cfg, fluids=trace, design=design, shaft=shaft, drivetrain=dt_result)
