"""
Manages the RLM license server lifecycle for OpenFOAM and OpenForm simulation software.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: May 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-parallel/ENSIMA/blob/main/LICENSE
"""

import contextlib
import os
import signal
import time
from argparse import Namespace

from ensima.classes.execute import execute_background, execute_block
from ensima.classes.logger import Logger
from ensima.helpers.adjust_args_cluster import adjust_args_for_local_host
from ensima.helpers.parse_args import parse_arguments


class LicenseServer:
    def __init__(self, args: Namespace, clean=False):
        self.server = args.license_server
        self.port = args.license_port
        self.type = args.license_type
        self.rlm = args.license_rlm
        self.service = args.license_server_service
        self.process = None
        self.log_level = args.log_level
        self.logger = Logger(__name__, level=self.log_level).get()
        if clean and not self.service:
            self.logger.debug("Closing other instances of license server")
            _, _ = execute_block(f"lsof -ti tcp:{args.license_port} | xargs -r kill -9")

    def start(self):
        if not self.service:
            if not self.rlm:
                raise ValueError(
                    "No license server executable given. Pass --license_rlm "
                    "(or set ENSIMA_LICENSE_RLM), or --license_server_service "
                    "if the license server already runs as a service."
                )
            self.logger.info("Starting License server")
            command = (
                f"export GNS_LICENSE_SERVER={self.server}"
                f" GNS_LICENSE_SERVER_PORT_IPv6={self.port}"
                f" GNS_LICENSE_SERVER_TYPE={self.type} && "
                f" {self.rlm} "
            )
            self.logger.debug(f"License server settings: {command}")
            # Own process group, so stop() also reaches the ISV server (gns-mbh)
            # that rlm starts as a child process.
            self.process = execute_background(
                command,
                log_file="./license.log",
                log_level=self.log_level,
                options={"start_new_session": True},
            )
            self.logger.debug("License server log saved in ./license.log")
            time.sleep(5)
        else:
            self.logger.debug("License server is executed as a service, skipping start")

    def stop(self):
        if not self.service:
            if self.process is None:
                self.logger.debug("License server was not started, nothing to stop")
                return
            self.logger.debug("Killing license server processes")
            # SIGKILL the whole group: the gns-mbh ISV server ignores SIGTERM and
            # would otherwise keep running and hold the license port.
            with contextlib.suppress(ProcessLookupError):  # already gone
                os.killpg(self.process.pid, signal.SIGKILL)
            self.logger.debug("License server processes killed. Waiting for exit")
            self.process.wait()
            self.process = None
            self.logger.debug("License server ended successfully")
        else:
            self.logger.debug("License server is executed as a service, skipping stop")


if __name__ == "__main__":
    args = parse_arguments(["-l", "DEBUG"])
    licenser_server = LicenseServer(adjust_args_for_local_host(args))
    licenser_server.start()
    time.sleep(10)
    licenser_server.logger.debug("Content of log file:")
    with open("./license.log") as f:
        print(f.read())
    licenser_server.stop()
