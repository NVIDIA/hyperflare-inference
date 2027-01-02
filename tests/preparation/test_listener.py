# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank listeners recover from temporary resource pressure within the join deadline."""

import errno
import multiprocessing
import select
import socket
import sys
import threading

import pytest

from tests.preparation.test_host_ranks import join, rendezvous


def test_listener_retry_delays():
    from ignition.preparation._listener import accept_retry_delay

    for error in (TimeoutError(), InterruptedError(), BlockingIOError(),
                  ConnectionAbortedError(), ConnectionResetError()):
        assert accept_retry_delay(error) == 0
    for code in (errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM, errno.ENETDOWN, errno.EPROTO):
        assert accept_retry_delay(OSError(code, "temporary failure")) == 0.05
    for code in (errno.EBADF, errno.EINVAL, errno.ENOTSOCK):
        assert accept_retry_delay(OSError(code, "invalid listener")) is None


@pytest.mark.skipif(sys.platform != "linux", reason="Linux returns EINVAL after listener shutdown")
def test_rank_join_propagates_permanent_listener_errors():
    owner, _ = rendezvous()
    with owner.listener:
        owner.listener.shutdown(socket.SHUT_RDWR)
        with pytest.raises(OSError) as caught:
            owner.accept(timeout=1)
        assert caught.value.errno == errno.EINVAL
        assert not owner.peers


def _join_at_descriptor_limit():
    import resource

    owner, address = rendezvous()
    results = []
    peer = threading.Thread(target=join, args=(address, 1), kwargs={"results": results}, daemon=True)
    peer.start()
    # Queue the peer before exhausting descriptors so only the listener needs another socket.
    assert select.select([owner.listener], [], [], 5)[0]
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    reports = []
    resource.setrlimit(resource.RLIMIT_NOFILE, (3, limits[1]))
    try:
        with pytest.raises(TimeoutError) as caught:
            owner.accept(timeout=0.15, report=reports.append)
        assert "ranks [1] did not join" in str(caught.value)
        assert caught.value.__cause__.errno == errno.EMFILE
        assert len(reports) == 1
        assert not owner.peers

        def release_descriptors(message):
            resource.setrlimit(resource.RLIMIT_NOFILE, limits)

        owner.accept(timeout=5, report=release_descriptors)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, limits)
    peer.join()
    assert owner.hosts == ("zero", "peer1")
    assert isinstance(results[0], tuple) and owner.peers[1].executor is not None


@pytest.mark.skipif(sys.platform != "linux", reason="exercises Linux accept under RLIMIT_NOFILE")
def test_rank_join_survives_descriptor_exhaustion():
    child = multiprocessing.get_context("spawn").Process(target=_join_at_descriptor_limit)
    child.start()
    try:
        child.join(timeout=20)
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.kill()
            child.join()
