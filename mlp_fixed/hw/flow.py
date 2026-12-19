#!/usr/bin/env python3
"""
Hardware flow for a trained fixed-point MLP (from MLPLUTv3/py/flow.py, without hard-coded paths).

Train first with mlp_fixed/train_mlp_fixed.py and export_hex: true; that run's sim/ folder holds the weights, LUT,
test vectors and rtl_params.json. Then, from the akan folder:

  python mlp_fixed/hw/flow.py rtl    --run results/mlp_fixed/<date_time>   # mlp_fixed/hw/rtl/mlp_net.sv
  python mlp_fixed/hw/flow.py sim    --run ...   # Verilator + VCD (needs rtl/tb_mlp_net.sv)
  python mlp_fixed/hw/flow.py synth  --run ...   # Yosys (needs synth/yosys.ys) + gate-level simulation (rtl/cells.v)
  python mlp_fixed/hw/flow.py report --run ...   # OpenROAD (needs sta/sta.tcl, parse_openroad_report.py)
  python mlp_fixed/hw/flow.py all    --run ...

The testbench, Yosys script, STA script, cell models and report parser were not in the MLPLUTv3 archive: put them in
mlp_fixed/hw/rtl, synth, sta. The simulation passes +ROOT=<run folder>; the vectors are in <run folder>/sim/.
--legacy generates the original RTL arithmetic (train with rounding: legacy, overflow: wrap to match it).
"""
import argparse
import json
import pathlib
import shlex
import subprocess
import sys

HW = pathlib.Path(__file__).resolve().parent
RTLDIR, SYNTHDIR, STADIR = HW / "rtl", HW / "synth", HW / "sta"


def _hdr(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def _run(cmd, cwd=None):
    print(f"\n$ (cwd={cwd or pathlib.Path.cwd()}) {cmd}")
    r = subprocess.run(cmd, cwd=str(cwd) if cwd else None, shell=True)
    if r.returncode != 0:
        sys.exit(r.returncode)


def _params(run):
    f = pathlib.Path(run) / "sim" / "rtl_params.json"
    if not f.exists():
        sys.exit(f"{f} not found: train with mlp_fixed.export_hex: true")
    return json.loads(f.read_text())


def step_rtl(a):
    _hdr("STEP 1: generate the SystemVerilog MLP from the trained run")
    p = _params(a.run)
    sim = pathlib.Path(p['sim_dir'])
    L = len(p['widths']) - 1
    RTLDIR.mkdir(parents=True, exist_ok=True)
    if (p['rounding'] == 'legacy') != a.legacy or (p['overflow'] == 'wrap') != a.legacy:
        print(f"WARNING: the run was trained/emulated with rounding {p['rounding']}, overflow {p['overflow']}; the RTL "
              f"is generated {'legacy' if a.legacy else 'with half-away rounding and saturation'}: expected.hex will "
              f"not match bit-exactly")
    cmd = (f"{shlex.quote(sys.executable)} {shlex.quote(str(HW / 'generate_sv.py'))} "
           f"--data_w {p['data_w']} --in_frac_w {p['in_frac_w']} --param_frac_w {p['param_frac_w']} "
           f"--acc_frac_w {p['acc_frac_w']} --pre_frac_w {p['pre_frac_w']} --tanh_frac_w {p['tanh_frac_w']} "
           f"--out_frac_w {p['out_frac_w']} --widths {','.join(map(str, p['widths']))} "
           f"--p {','.join(map(str, p['parallelization']))} --acts {','.join(p['acts'])} "
           f"--lut_size {p['lut_size']} --lut_addr_w {max(1, (p['lut_size'] - 1).bit_length())} "
           f"--tanh_lut_file {shlex.quote(str(sim / 'tanh_LUT.memh'))} --tanh_bp_file {shlex.quote(str(sim / 'tanh_bp.memh'))} "
           f"--w_files {','.join(str(sim / f'W{l}.memh') for l in range(L))} "
           f"--b_files {','.join(str(sim / f'B{l}.memh') for l in range(L))} "
           f"--out {shlex.quote(str(RTLDIR / 'mlp_net.sv'))}" + (" --legacy" if a.legacy else ""))
    _run(cmd)


def step_sim(a):
    _hdr("STEP 2: Verilator simulation (+ VCD)")
    build = pathlib.Path(a.run) / "build" / "sim"
    build.mkdir(parents=True, exist_ok=True)
    files = sorted(str(f) for f in RTLDIR.glob("*.sv")) + sorted(str(f) for f in RTLDIR.glob("*.v") if f.name != "cells.v")
    if not any(f.endswith("tb_mlp_net.sv") for f in files):
        sys.exit(f"testbench {RTLDIR / 'tb_mlp_net.sv'} not found")
    _run(f"verilator --binary {' '.join(shlex.quote(f) for f in files)} --trace --top tb_mlp_net", cwd=build)
    _run(f"./obj_dir/Vtb_mlp_net +ROOT={shlex.quote(str(pathlib.Path(a.run).resolve()))}", cwd=build)


def step_synth(a):
    _hdr("STEP 3: Yosys synthesis + gate-level simulation")
    ys = SYNTHDIR / "yosys.ys"
    if not ys.exists():
        sys.exit(f"{ys} not found")
    run = pathlib.Path(a.run).resolve()
    (run / "build").mkdir(exist_ok=True)
    _run(f"yosys -m slang -l {shlex.quote(str(run / 'build' / 'yosys.log'))} {shlex.quote(str(ys))}", cwd=run)
    net = run / "build" / "GLN.v"
    if not net.exists():
        sys.exit(f"expected netlist {net} (write it from yosys.ys) not found")
    b = run / "build" / "sim_synth"
    b.mkdir(parents=True, exist_ok=True)
    _run(f"verilator -sv --trace --trace-structs --trace-depth 99 --timescale-override 1ns/1ps --top-module tb_mlp_net "
         f"-I{shlex.quote(str(RTLDIR))} -DGL --binary {shlex.quote(str(net))} "
         f"{shlex.quote(str(RTLDIR / 'tb_mlp_net.sv'))} {shlex.quote(str(RTLDIR / 'cells.v'))}", cwd=b)
    _run(f"./obj_dir/Vtb_mlp_net +ROOT={shlex.quote(str(run))}", cwd=b)


def step_report(a):
    _hdr("STEP 4: timing, area and power (OpenROAD)")
    run = pathlib.Path(a.run).resolve()
    tcl = STADIR / "sta.tcl"
    if not tcl.exists():
        sys.exit(f"{tcl} not found")
    _run(f"openroad -exit {shlex.quote(str(tcl))} | tee build/sta_reports.rpt", cwd=run)
    _run(f"{shlex.quote(sys.executable)} {shlex.quote(str(HW / 'parse_openroad_report.py'))} build/sta_reports.rpt "
         f"--json build/report_summary.json", cwd=run)


def main():
    ap = argparse.ArgumentParser(description="fixed-point MLP hardware flow")
    ap.add_argument("cmd", choices=["rtl", "sim", "synth", "report", "all"])
    ap.add_argument("--run", required=True, help="results folder of train_mlp_fixed.py (with sim/)")
    ap.add_argument("--legacy", action="store_true", help="original RTL rounding / overflow")
    a = ap.parse_args()
    steps = {"rtl": [step_rtl], "sim": [step_sim], "synth": [step_synth], "report": [step_report],
             "all": [step_rtl, step_sim, step_synth, step_report]}[a.cmd]
    for s in steps:
        s(a)


if __name__ == "__main__":
    main()
