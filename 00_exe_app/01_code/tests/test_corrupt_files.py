"""Corrupt files are rejected before a worker sees them, and every sound file still indexes."""
import logging
import shutil
import struct
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

CODE = Path(r"C:\Users\aarsh\Desktop\PARIKALP\NEW_QCAD\00_exe_app\01_code")
sys.path.insert(0, str(CODE))

from src.config import DEFAULT_CONFIG, load_config
from src.levels import descriptors_for, weights_for
from src.orchestrator import build, stl_problem


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    src = sorted(Path(r"C:\Users\aarsh\Desktop\PARIKALP\NEW_QCAD\dataset\_sample").rglob("*.stl"))
    root = Path(tempfile.mkdtemp(prefix="corrupt_"))
    folder = root / "parts"
    folder.mkdir(parents=True)

    for i in range(12):
        shutil.copy(src[i], folder / f"good_{i:02d}.stl")
    (folder / "bad_empty.stl").write_bytes(b"")
    (folder / "bad_tiny.stl").write_bytes(b"solid")
    raw = (folder / "good_00.stl").read_bytes()
    (folder / "bad_truncated.stl").write_bytes(raw[: len(raw) // 2])
    hdr = bytearray(raw[:84])
    hdr[80:84] = struct.pack("<I", 90_000_000)
    (folder / "bad_hugecount.stl").write_bytes(bytes(hdr) + raw[84:])

    for workers in (1, 0):
        cfg = replace(load_config(DEFAULT_CONFIG, CODE), dataset_root=folder.parent,
                      datasets=(folder.name,), cache_dir=root / f"cache_{workers}",
                      enabled=descriptors_for("fast"), weights=weights_for("fast"),
                      index_dir="_index_fast", workers=workers)
        rep = build(cfg)
        label = "serial" if workers == 1 else f"pool of {cfg.n_workers()}"
        ok = rep.n_indexed == 12 and len(rep.failures) == 4
        print(f"{label:<14} indexed {rep.n_indexed}/12 sound, rejected {len(rep.failures)}/4 "
              f"corrupt, {rep.seconds:4.1f}s   {'PASS' if ok else 'FAIL'}")

    print("\nreasons given:")
    for f in sorted(folder.glob("bad_*.stl")):
        print(f"  {f.name:<20} {stl_problem(f)}")
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
