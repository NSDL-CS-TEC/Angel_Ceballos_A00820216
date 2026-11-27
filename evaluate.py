"""
Top-level evaluation and plotting entry point driven by `config.yaml`.

Usage (from project root):
    python evaluate.py --config config.yaml --list
    python evaluate.py --config config.yaml --exp calyx_n5_4l_trainval --dry_run
    python evaluate.py --config config.yaml --exp calyx_n5_4l_trainval
    python evaluate.py --config config.yaml --exp all
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or "eval_experiments" not in cfg:
        raise ValueError(f"Invalid config {config_path}: missing 'eval_experiments'.")
    return cfg


def build_command(cfg: Dict[str, Any], exp_name: str, python_override: str = "") -> List[str]:
    experiments: Dict[str, Any] = cfg["eval_experiments"]
    if exp_name not in experiments:
        valid = ", ".join(experiments.keys())
        raise KeyError(f"Unknown evaluation experiment '{exp_name}'. Available: {valid}")

    exp_cfg: Dict[str, Any] = experiments[exp_name]
    script: str = exp_cfg["script"]
    python_bin: str = python_override or cfg.get("python_bin") or sys.executable

    merged_args: Dict[str, Any] = {}
    defaults_group = exp_cfg.get("defaults_group")
    if defaults_group:
        merged_args.update(cfg.get("defaults", {}).get(defaults_group, {}))
    merged_args.update(exp_cfg.get("args") or {})

    cmd: List[str] = [python_bin, script]
    for key, val in merged_args.items():
        flag = f"--{key}"
        if val is None:
            continue
        if isinstance(val, bool):
            if val:
                cmd.append(flag)
        elif isinstance(val, list):
            if len(val) == 0:
                continue
            cmd.append(flag)
            cmd.extend(str(item) for item in val)
        else:
            cmd.extend([flag, str(val)])
    return cmd


def make_src_env() -> Dict[str, str]:
    env = os.environ.copy()
    src_dir = str((Path(__file__).resolve().parent / "src").resolve())
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evaluation & plotting tasks from config.yaml")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--exp", type=str, default=None, help="Experiment name or 'all'")
    parser.add_argument("--list", action="store_true", help="List evaluation experiments and exit")
    parser.add_argument("--dry_run", action="store_true", help="Print resolved command(s) without executing")
    parser.add_argument("--python", type=str, default="", help="Override Python executable")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.list or args.exp is None:
        print("Available evaluation experiments:")
        for name, meta in cfg["eval_experiments"].items():
            print(f"  - {name:24s} [{meta.get('script', ''):30s}] {meta.get('description', '')}")
        return

    exp_names: List[str] = (
        list(cfg.get("eval_order") or cfg["eval_experiments"].keys())
        if args.exp == "all"
        else [args.exp]
    )

    env = make_src_env()
    for name in exp_names:
        cmd = build_command(cfg, name, python_override=args.python)
        print(f"\n=== [evaluate: {name}] ===")
        print("$ " + " ".join(shlex.quote(tok) for tok in cmd))
        if not args.dry_run:
            res = subprocess.run(cmd, env=env, check=False)
            if res.returncode != 0:
                raise SystemExit(f"Evaluation experiment '{name}' failed (exit code {res.returncode}).")


if __name__ == "__main__":
    main()