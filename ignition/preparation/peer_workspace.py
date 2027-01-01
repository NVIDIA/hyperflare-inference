# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0


"""Own a peer's temporary export directories outside the writer's process group."""

import contextlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


@contextlib.contextmanager
def peer_workspace(staging, cache, *, cached):
    """Release the workspace on normal return or when the OS closes the peer's pipe."""
    # The owner creates the directories itself. Even a kill during startup cannot
    # strand an unregistered directory. Isolate it from session-wide SIGTERM/KILL.
    with subprocess.Popen(
        [sys.executable, "-IS", __file__, str(staging or cache or ""), str(cache or "") if cached else ""],
        start_new_session=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as owner:
        line = owner.stdout.readline()
        if not line:
            raise RuntimeError("peer export workspace creation failed")
        graphs, payloads = json.loads(line)
        yield Path(graphs), Path(payloads) if cached else None
    if owner.returncode:
        raise RuntimeError(f"peer export workspace cleanup failed (exit {owner.returncode})")


def _own_directories(staging, cache):
    with contextlib.ExitStack() as resources:
        def temporary(parent, prefix):
            if parent:
                Path(parent).mkdir(parents=True, exist_ok=True)
            return resources.enter_context(tempfile.TemporaryDirectory(dir=parent or None, prefix=prefix))

        graphs = temporary(staging, ".flare-peer-stage-")
        payloads = (temporary(cache, ".flare-peer-cache-") if cache and cache != staging
                    else str(Path(graphs) / "peer-cache"))
        print(json.dumps([graphs, payloads]), flush=True)
        sys.stdin.buffer.read()


if __name__ == "__main__":
    _own_directories(*sys.argv[1:])
