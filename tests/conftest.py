"""Throwaway local Postgres for database tests.

Starts a fresh cluster in a temp folder, loads the Supabase role stand-ins and
db/schema.sql, and removes it all afterwards. Uses the psql command line, so the
pipeline itself needs no database driver. Skips the database tests if Postgres
binaries are not installed (locally they come from conda-forge in the nba-model
env; set PG_BIN to point elsewhere).
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "db" / "schema.sql"
LOCAL_ROLES = ROOT / "db" / "local_supabase_roles.sql"


def _pg_bin() -> Path | None:
    candidates = []
    if os.environ.get("PG_BIN"):
        candidates.append(Path(os.environ["PG_BIN"]))
    found = shutil.which("initdb")
    if found:
        candidates.append(Path(found).parent)
    candidates.append(Path(sys.prefix) / "Library" / "bin")  # conda on Windows
    candidates.append(Path(sys.prefix) / "bin")              # conda elsewhere
    exe = ".exe" if os.name == "nt" else ""
    for c in candidates:
        if (c / f"initdb{exe}").exists() and (c / f"psql{exe}").exists():
            return c
    return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LocalPg:
    def __init__(self, bin_dir: Path, port: int):
        self.bin_dir = bin_dir
        self.port = port

    def psql(self, sql: str | None = None, file: Path | None = None, check: bool = True):
        """Run SQL through psql. Returns CompletedProcess; output is unaligned, tuples only."""
        cmd = [
            str(self.bin_dir / "psql"), "-X", "-q", "-A", "-t",
            "-h", "127.0.0.1", "-p", str(self.port), "-U", "postgres", "-d", "postgres",
            "-v", "ON_ERROR_STOP=1",
        ]
        cmd += ["-f", str(file)] if file else ["-c", sql]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if check and result.returncode != 0:
            raise AssertionError(f"psql failed:\n{result.stderr}")
        return result

    def scalar(self, sql: str) -> str:
        return self.psql(sql).stdout.strip()


@pytest.fixture(scope="session")
def pg(tmp_path_factory):
    bin_dir = _pg_bin()
    if bin_dir is None:
        pytest.skip("Postgres binaries not found (install postgresql in the env or set PG_BIN)")

    data_dir = tmp_path_factory.mktemp("pgdata")
    log_file = data_dir.parent / "pg.log"
    port = _free_port()

    subprocess.run(
        [str(bin_dir / "initdb"), "-D", str(data_dir), "-U", "postgres", "-A", "trust",
         "-E", "UTF8", "--no-locale"],
        check=True, capture_output=True,
    )
    # No captured output here: the server inherits pg_ctl's handles, so capturing them
    # makes subprocess wait for a pipe that never closes (hangs on Windows). Server
    # output goes to the -l log file instead.
    subprocess.run(
        [str(bin_dir / "pg_ctl"), "-D", str(data_dir), "-l", str(log_file), "-w",
         "-o", f"-p {port} -c listen_addresses=127.0.0.1", "start"],
        check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, timeout=120,
    )
    db = LocalPg(bin_dir, port)
    try:
        db.psql(file=LOCAL_ROLES)
        db.psql(file=SCHEMA)
        yield db
    finally:
        subprocess.run(
            [str(bin_dir / "pg_ctl"), "-D", str(data_dir), "-m", "fast", "-w", "stop"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, timeout=120,
        )
