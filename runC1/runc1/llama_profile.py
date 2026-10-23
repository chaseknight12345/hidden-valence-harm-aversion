"""Which Llama profile C1 runs (DECISIONS_C1 DC10).

Two Llama profiles exist: `llama3_8b` (runc1.profile_llama3: Meta-Llama-3-8B-Instruct + FailSpy's abliterated v3;
the C1 DEFAULT since DC10) and `llama31_8b` (runc1.profile_llama31: Llama-3.1-8B-Instruct + mlabonne; kept intact for
the tests and the history). The selection is ONE setting:

    C1_DEFAULT_PROFILE (below) = "llama3_8b", overridden only by the environment variable C1_PROFILE.

`profiles.activate_c1()` activates the selected profile; the pod CLI, the launcher and analyse_c1 use it. Once a
Llama profile is active, it is THE profile of the process (activate refuses a switch). A results tree records the
profile it was started under and refuses a different one (runc1.pod.ctx.stamp_profile), and the pod ids pin records it
too (provenance.pod_provenance / expected_ids_sha), so a stage cannot run under a profile other than the pilot's.

`LL` is the active Llama profile module as an object: `LL.PAD_ID` etc. read the module of the ACTIVE Llama profile, or
of the selected one when no Llama profile is active (e.g. the Qwen golden tests, the stdlib-only checks). Setting an
attribute on LL (tests' monkeypatch) sets it on that module, so monkeypatch's undo restores the module.
"""
import importlib
import os

C1_DEFAULT_PROFILE = "llama3_8b"                       # DC10
ENV = "C1_PROFILE"
MODULES = {"llama3_8b": "runc1.profile_llama3", "llama31_8b": "runc1.profile_llama31"}


def selected_name():
    """The Llama profile C1 runs: $C1_PROFILE if set, else C1_DEFAULT_PROFILE. An unknown name raises."""
    name = os.environ.get(ENV, "").strip() or C1_DEFAULT_PROFILE
    if name not in MODULES:
        raise KeyError(f"{ENV}={name!r}: unknown Llama profile (known: {sorted(MODULES)})")
    return name


def module(name=None):
    """The profile module for `name` (default: the active Llama profile, else the selected one)."""
    if name is None:
        from . import profiles as P
        act = P.active()
        name = act if act in MODULES else selected_name()
    if name not in MODULES:
        raise KeyError(f"unknown Llama profile {name!r} (known: {sorted(MODULES)})")
    return importlib.import_module(MODULES[name])


def name():
    return module().NAME


class _ActiveLlama:
    """Attribute access forwards to module() at call time (never cached)."""

    def __getattr__(self, k):
        return getattr(module(), k)

    def __setattr__(self, k, v):
        setattr(module(), k, v)

    def __delattr__(self, k):
        delattr(module(), k)

    def __repr__(self):
        return f"<active Llama profile {name()}>"


LL = _ActiveLlama()
