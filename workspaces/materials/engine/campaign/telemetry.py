"""Low-privilege machine-wide telemetry sampled during actual jobs."""

import argparse
import json
import re
import sqlite3
import subprocess
import time
from pathlib import Path

DB = Path(__file__).resolve().parents[2] / "polar_fluids/materials.sqlite"


def thermal_state():
    import ctypes
    from ctypes.util import find_library

    ctypes.CDLL(find_library("Foundation"))
    objc = ctypes.CDLL(find_library("objc"))
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    send = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )
    receiver = send(
        objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo")
    )
    return int(send(receiver, objc.sel_registerName(b"thermalState")) or 0)


def sample():
    import psutil

    def read(args):
        p = subprocess.run(args, capture_output=True, text=True, timeout=8)
        return p.stdout + p.stderr

    reg = read(["ioreg", "-r", "-c", "AGXAccelerator", "-l", "-w", "0"])
    gpu = re.search(r'"Device Utilization %"=(\d+)', reg)
    thermal = json.dumps(
        {
            "NSProcessInfo": thermal_state(),
            "pmset": read(["pmset", "-g", "therm"]).strip(),
        }
    )
    pressure = read(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip()
    vm = psutil.virtual_memory()
    return (
        time.time(),
        vm.available,
        vm.percent,
        psutil.cpu_percent(0.2),
        int(gpu[1]) if gpu else None,
        thermal,
        int(pressure) if pressure.isdecimal() else None,
    )


def monitor(seconds, interval=5):
    with sqlite3.connect(DB, timeout=90) as db:
        db.execute(
            "create table if not exists ls_telemetry(ts real primary key,available_bytes,system_mem_pct,system_cpu_pct,system_gpu_pct,pmset,memory_pressure_level)"
        )
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            db.execute("insert into ls_telemetry values(?,?,?,?,?,?,?)", sample())
            db.commit()
            time.sleep(interval)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=180)
    monitor(p.parse_args().seconds)
