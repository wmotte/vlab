"""Zero-dependency exception hierarchy shared across the `vlab` CLI and FFI."""

from __future__ import annotations


class VlabError(RuntimeError):
    """Error returned by the `vlab` binary or raised during invocation."""

    def __init__(self, message: str, code: str = "usage"):
        super().__init__(message)
        self.code = code


class VlabUsageError(VlabError):
    """Invalid arguments, flags, or input specification (`code == "usage"`)."""


class VlabFileError(VlabError):
    """Missing, unreadable, or malformed input file (`code == "file"`)."""


class VlabRefusedError(VlabError):
    """Valid input refused as outside the supported physical or safety regime (`code == "refused"`)."""


class VlabUnsettledError(VlabError):
    """Numerical convergence / precision threshold was not settled (`code == "unsettled"`)."""


class VlabTimeoutError(VlabError):
    """Subprocess execution exceeded the configured timeout (`code == "timeout"`)."""


class VlabFfiError(VlabError):
    """Error or panic across the native C-ABI boundary."""


_ERROR_BY_CODE: dict[str, type[VlabError]] = {
    "usage": VlabUsageError,
    "file": VlabFileError,
    "refused": VlabRefusedError,
    "unsettled": VlabUnsettledError,
    "timeout": VlabTimeoutError,
    "native_error": VlabFfiError,
}


def vlab_error(message: str, code: str = "usage") -> VlabError:
    """Instantiate the most specific `VlabError` subclass for `code`."""
    cls = _ERROR_BY_CODE.get(code, VlabError)
    return cls(message, code)


def unused(why: str, **given: tuple[object, object]) -> None:
    """Refuse arguments that would be left out of the command: each is a value with its default."""
    for name, (value, default) in given.items():
        if value is not default and value != default:
            raise ValueError(f"{name} has no effect {why}")
