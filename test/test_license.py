"""
Tests for the LicenseServer class lifecycle and connectivity.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: May 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-parallel/ENSIMA/blob/main/LICENSE
"""

import logging
import os
import socket
import sys
import time

import pytest

from ensima.classes.license_server import LicenseServer
from ensima.helpers.adjust_args_cluster import adjust_args_for_local_host
from ensima.helpers.parse_args import parse_arguments

LOGGER = logging.getLogger(__name__)


def test_license() -> None:
    if socket.gethostname() != "electric":
        pytest.skip("Test only runs on host 'electric'")

    try:
        args = parse_arguments(["-l", "DEBUG"])
        licenser_server = LicenseServer(adjust_args_for_local_host(args))
        licenser_server.start()
        time.sleep(5)
        licenser_server.logger.debug("Content of log file:")

        log_file = "./license.log"
        with open(log_file) as f:
            content = f.read()

        print(content)
        licenser_server.stop()

        assert len(content) > 0

    except Exception as e:
        LOGGER.info(f"Reading data from {log_file} failed")
        # LOGGER.error(f"Error details: {e}")
        pytest.fail(f"Dummy test failed: {e}")


FAKE_RLM = """#!/bin/bash
# Stand-in for rlm: starts a child that ignores SIGTERM, like the gns-mbh ISV server
bash -c 'trap "" TERM; echo $$ > child.pid; exec sleep 300' &
wait
"""


@pytest.mark.skipif(sys.platform == "win32", reason="needs process groups")
def test_stop_kills_child_processes(tmp_path, monkeypatch):
    """stop() must also end the children of the license server (e.g. gns-mbh)."""
    monkeypatch.chdir(tmp_path)
    fake = tmp_path / "rlm"
    fake.write_text(FAKE_RLM)
    fake.chmod(0o755)
    args = parse_arguments(["-l", "WARNING"])
    args.license_rlm = str(fake)
    args.license_server_service = False

    server = LicenseServer(args)
    server.start()
    child = int((tmp_path / "child.pid").read_text())
    os.kill(child, 0)  # the child runs

    server.stop()
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(child, 9)
        pytest.fail("child of the license server survived stop()")

    server.stop()  # stopping twice is harmless


def test_stop_without_start():
    args = parse_arguments(["-l", "WARNING"])
    args.license_server_service = False
    LicenseServer(args).stop()


if __name__ == "__main__":
    args = parse_arguments(["-l", "DEBUG"])
    licenser_server = LicenseServer(adjust_args_for_local_host(args))
    licenser_server.start()
    time.sleep(10)
    licenser_server.logger.debug("Content of log file:")
    with open("./license.log") as f:
        print(f.read())
    licenser_server.stop()
    print("All tests passed")
