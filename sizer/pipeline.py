"""Chain the stages: fluids -> turbine -> turbine map  [-> drivetrain, optional].

The turbine side ends at the TurbineMap (torque/power vs rpm at 10 Hz). The
generator side consumes that map to choose the gear ratio. The drivetrain stage
only runs here if drivetrain.model is set (not "none").
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

from sizer import drivetrain, fluids, turbine
from sizer.config import MM, section_hash
from sizer.interfaces import DrivetrainResult, FluidsTrace, TurbineDesign, TurbineShaftModel, check_grid
from sizer.turbine.map import TurbineMap, build_map, objective_energy

_FLUIDS_CACHE: dict[str, FluidsTrace] = {}


@dataclass
class CaseResult:
    cfg: dict
    fluids: FluidsTrace
    design: TurbineDesign
    shaft: TurbineShaftModel
    map: TurbineMap
    drivetrain: DrivetrainResult | None = None

    @property
    def objective(self) -> str:
        return self.cfg["turbine"].get("objective", "best_constant_rpm")

    @property
    def score_j(self) -> float:
        """Turbine-side score: energy for the configured turbine.objective (0 if infeasible)."""
        return objective_energy(self.map.metrics, self.objective) if self.design.feasible else 0.0

    def summary(self) -> dict:
        d, f, m = self.design, self.fluids, self.map.metrics
        g = d.geometry
        out = {
            "feasible": d.feasible, "message": d.message, "objective": self.objective,
            "energy_kJ": self.score_j / 1e3,
            "energy_best_const_rpm_kJ": m["energy_best_constant_rpm_j"] / 1e3,
            "best_const_rpm": m["best_constant_rpm"],
            "energy_design_rpm_kJ": m["energy_design_rpm_j"] / 1e3,
            "energy_max_power_tracking_kJ": m["energy_max_power_tracking_j"] / 1e3,
            "peak_power_W": m["peak_power_w"],
            "design_rpm": d.rpm, "design_shaft_W": d.shaft_power, "eta_ts": d.eta_ts, "u_over_c0": d.velocity_ratio,
            "p_t0_bar": d.p_t0 / 1e5, "T_t0_K": d.T_t0, "mdot_g_s": d.mdot * 1e3,
            "air_used_kg": f.meta["air_used_kg"], "gas_model": f.gas_model,
            "tank_p_end_bar": f.tank_pressure[-1] / 1e5, "tank_T_end_K": f.tank_temperature[-1],
            "D_tip_mm": g.get("D_tip", 0) / MM, "blade_h_mm": g.get("blade_height", 0) / MM,
            "tip_speed_m_s": g.get("tip_speed", 0), "stator_exit_mach": g.get("stator_exit_mach", 0),
            "nozzle_throat_w_mm": g.get("nozzle_throat_width", 0) / MM,
            "nozzle_throat_h_mm": g.get("nozzle_throat_height", 0) / MM,
        }
        if self.drivetrain is not None:
            e = self.drivetrain
            out.update({"electrical_energy_kJ": e.energy_j / 1e3, "electrical_avg_W": e.average_power_w,
                        "electrical_peak_1s_W": e.peak_1s_power_w})
        return out

    def design_info(self) -> dict:
        d = self.design
        t = self.cfg["turbine"]
        return {"rpm": d.rpm, "mean_diameter_mm": float(t["mean_diameter_mm"]), "nozzle_count": int(t["nozzle_count"]),
                "admission_fraction": float(t["admission_fraction"]), "eta_ts": d.eta_ts,
                "shaft_power_w": d.shaft_power, "rotor_inertia_kg_m2": float(t["rotor_inertia_kg_m2"]),
                "geometry_mm": {k: v / MM for k, v in d.geometry.items()
                                if k in ("D_mean", "D_tip", "D_hub", "blade_height", "rotor_chord",
                                         "nozzle_throat_width", "nozzle_throat_height")},
                "nozzle_shape": d.geometry.get("nozzle_shape")}


def _fluids_code_hash() -> str:
    """Hash of the fluids model source, so editing the model invalidates cached blowdowns."""
    src = sorted((Path(__file__).parent / "fluids").glob("*.py"))
    return section_hash(*[f.read_text(encoding="utf-8") for f in src])


def fluids_cache_path(cfg: dict) -> Path:
    """Disk cache file for the blowdown of this config (shared by single runs and the search)."""
    key = section_hash(cfg["fluids"], cfg["ambient"], cfg["run"]["duration_s"], cfg["run"]["sample_rate_hz"],
                       _fluids_code_hash())
    return Path(cfg["run"]["output_dir"]) / ".cache" / f"blowdown_{key}.pkl"


def get_fluids(cfg: dict, progress: bool = False) -> FluidsTrace:
    """Blowdown depends only on fluids/ambient/run timing, so cache it (memory + disk)."""
    path = fluids_cache_path(cfg)
    key = path.stem
    if key not in _FLUIDS_CACHE:
        if path.exists():
            _FLUIDS_CACHE[key] = pickle.loads(path.read_bytes())
        else:
            _FLUIDS_CACHE[key] = fluids.run_blowdown(cfg, progress=progress)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pickle.dumps(_FLUIDS_CACHE[key]))
    return _FLUIDS_CACHE[key]


def run_turbine_side(cfg: dict, trace: FluidsTrace) -> tuple[TurbineDesign, TurbineShaftModel, TurbineMap]:
    design = turbine.design_turbine(cfg, trace)
    shaft = turbine.build_shaft_model(cfg, trace, design)
    check_grid(shaft.time, float(cfg["run"]["sample_rate_hz"]), "turbine output")
    return design, shaft, build_map(shaft, cfg["turbine"].get("map") or {})


def run_case_with_trace(cfg: dict, trace: FluidsTrace) -> CaseResult:
    rate = float(cfg["run"]["sample_rate_hz"])
    check_grid(trace.time, rate, "fluids output")
    design, shaft, tmap = run_turbine_side(cfg, trace)
    dt_result = None
    if str(cfg["drivetrain"].get("model", "none")).lower() != "none":
        dt_result = drivetrain.evaluate(shaft, cfg)
        check_grid(dt_result.time, rate, "drivetrain output")
    return CaseResult(cfg=cfg, fluids=trace, design=design, shaft=shaft, map=tmap, drivetrain=dt_result)


def run_case(cfg: dict, progress: bool = False) -> CaseResult:
    return run_case_with_trace(cfg, get_fluids(cfg, progress=progress))
