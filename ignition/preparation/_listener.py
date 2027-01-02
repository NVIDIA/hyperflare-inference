# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Retry policy for rank and checkpoint listeners before they accept a connection."""

import errno


_BACKOFF_ERRORS = {
    errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM,
    errno.EPROTO, errno.ENETDOWN, errno.EHOSTUNREACH, errno.ENETUNREACH,
    errno.EHOSTDOWN, errno.ENOPROTOOPT, errno.EOPNOTSUPP,
}
if hasattr(errno, "ENONET"):
    _BACKOFF_ERRORS.add(errno.ENONET)


def accept_retry_delay(error: OSError) -> float | None:
    """Return seconds to wait before retrying accept, or None for a fatal listener error."""
    if isinstance(error, (TimeoutError, InterruptedError, BlockingIOError,
                          ConnectionAbortedError, ConnectionResetError)):
        return 0.0
    if error.errno in _BACKOFF_ERRORS:
        return 0.05
    return None
