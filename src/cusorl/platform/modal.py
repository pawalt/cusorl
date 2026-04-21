"""Compatibility shim for existing imports.

Historically this module was named ``modal`` because the deployment target was
Modal. The production runtime is now environment-agnostic, but callers that still
expect a ``cusorl.platform.modal`` module keep working through this shim.
"""

from __future__ import annotations

from cusorl.platform.runtime import (
    ExecutionRuntime,
    NoopExecutionRuntime,
)

ModalRuntime = ExecutionRuntime
NoopModalRuntime = NoopExecutionRuntime
