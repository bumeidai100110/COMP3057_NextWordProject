"""Windows sleep, display, lid and screensaver probes for the unattended pipeline.

Modern Standby (S0 low power idle) suspends desktop processes: the training
loop freezes, the dGPU load drops to zero and the fans fall to their 0 dB
curve, so each standby silently costs wall-clock that later looks like slow
epochs. ``ES_SYSTEM_REQUIRED`` from ``SetThreadExecutionState`` does not block
S0, so the only reliable guard is to keep ``STANDBYIDLE`` at zero.

Since 2026-12-04 the display must stay on while training runs, so
``VIDEOIDLE`` must also be zero for AC and DC. Since 2026-12-05 the guard
also covers the two ways the screen can blank outside the video idle timer:
the per-user screensaver (``ScreenSaveActive`` / ``ScreenSaveTimeOut`` under
``HKCU\\Control Panel\\Desktop``) and the lid-close action (``LIDACTION`` AC
and DC). Every check fails closed: a probe that cannot read back its source,
or two sources that disagree, is a failure rather than a skipped pass.

Everything here is Windows-only and kept out of the cross-platform code paths:
non-Windows callers get a skip verdict instead of a failure.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass

#: Sub-sleep and standby-idle GUIDs from the Windows power policy schema.
SUB_SLEEP_GUID = "238C9FA8-0AAD-41ED-83F4-97BE242C8F20"
STANDBY_IDLE_GUID = "29F6C1DB-86DA-48C5-9FDB-F2B67B1F44DA"
#: Hibernate-after-idle GUID under the sleep subgroup.
HIBERNATE_IDLE_GUID = "9D7815A6-7EE4-497E-8888-515A05F02364"
#: Display sub-group and turn-off-display idle GUIDs.
SUB_VIDEO_GUID = "7516B95F-F776-4464-8C53-06167F40CC99"
VIDEO_IDLE_GUID = "3C0BC021-C8A8-4E07-A973-6B14CBCB2B7E"
#: Buttons/lid subgroup and lid-close-action setting GUIDs.
SUB_BUTTONS_GUID = "4F971E89-EebD-4455-A8DE-9E59040E7347"
LID_ACTION_GUID = "5CA83367-6E45-459F-A27B-476B1D01C936"
_ACTIVE_SCHEME_KEY = r"SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes"
#: Per-user screensaver settings; missing values count as disabled (0).
_DESKTOP_KEY = r"Control Panel\Desktop"

_STANDBY_HEX_RE = re.compile(r"0x([0-9a-fA-F]{8})")


@dataclass(frozen=True)
class SleepPolicy:
    """AC/DC idle timeouts in seconds, plus where they were read."""

    ac_s: int
    dc_s: int
    source: str
    raw: str
    label: str = "standbyidle"

    @property
    def disabled(self) -> bool:
        return self.ac_s == 0 and self.dc_s == 0

    def describe(self) -> str:
        state = "disabled" if self.disabled else "ENABLED"
        return f"{self.label}={state} ac={self.ac_s}s dc={self.dc_s}s ({self.source})"


@dataclass(frozen=True)
class ScreensaverPolicy:
    """Per-user screensaver active flag and timeout in seconds."""

    active: int
    timeout_s: int
    source: str

    @property
    def disabled(self) -> bool:
        return self.active == 0 and self.timeout_s == 0

    def describe(self) -> str:
        state = "disabled" if self.disabled else "ENABLED"
        return (
            f"screensaver={state} active={self.active} "
            f"timeout={self.timeout_s}s ({self.source})"
        )


def is_windows() -> bool:
    return os.name == "nt"


def _resolve_powercfg() -> str:
    found = shutil.which("powercfg")
    if found:
        return found
    return r"C:\Windows\System32\powercfg.exe"


def _active_scheme_guid() -> str:
    import winreg

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _ACTIVE_SCHEME_KEY) as key:
        value, _ = winreg.QueryValueEx(key, "ActivePowerScheme")
    return str(value).strip("{}")


def _registry_timeouts(
    scheme_guid: str, sub_guid: str, setting_guid: str
) -> tuple[int, int]:
    """Read the per-scheme override; this is locale independent."""
    import winreg

    path = rf"{_ACTIVE_SCHEME_KEY}\{scheme_guid}\{sub_guid}\{setting_guid}"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
        ac = int(winreg.QueryValueEx(key, "ACSettingIndex")[0])
        dc = int(winreg.QueryValueEx(key, "DCSettingIndex")[0])
    return ac, dc


def _powercfg_text(sub_group: str, setting: str) -> str:
    completed = subprocess.run(
        [_resolve_powercfg(), "/query", "SCHEME_CURRENT", sub_group, setting],
        capture_output=True,
        timeout=20,
        check=False,
    )
    raw = completed.stdout or b""
    err = completed.stderr or b""
    return raw.decode("utf-8", errors="replace") + err.decode("utf-8", errors="replace")


def _powercfg_timeouts(raw: str) -> tuple[int, int] | None:
    """Best-effort parse of the two current-index lines.

    powercfg localizes its labels, so only the hex payload is matched. For a
    range-valued setting the block ends with the current AC index followed by
    the current DC index, so the last two hits are used; the min/max/increment
    lines above them would otherwise be picked up.
    """
    hits = _STANDBY_HEX_RE.findall(raw)
    if len(hits) < 2:
        return None
    return int(hits[-2], 16), int(hits[-1], 16)


def _probe_setting(
    sub_guid: str,
    setting_guid: str,
    label: str,
    sub_group_alias: str,
    setting_alias: str,
    *,
    strict_powercfg: bool = False,
) -> SleepPolicy:
    """Read one idle setting from registry and cross-check powercfg output.

    When ``strict_powercfg`` is set, an unparsable powercfg block or a
    registry/powercfg disagreement raises; both are treated as a guard we
    cannot prove, so the gate fails closed. In non-strict mode a missing
    powercfg parse degrades to the registry source alone, matching the older
    standby/video probes.
    """
    if not is_windows():
        raise RuntimeError(f"{label} probe is Windows only")

    raw = _powercfg_text(sub_group_alias, setting_alias)
    scheme = _active_scheme_guid()
    ac, dc = _registry_timeouts(scheme, sub_guid, setting_guid)
    source = f"registry:{scheme}"

    parsed = _powercfg_timeouts(raw)
    if parsed is None:
        if strict_powercfg:
            raise RuntimeError(
                f"{label} powercfg readback unparsable; cannot cross-check registry "
                f"(ac={ac} dc={dc})"
            )
    else:
        cfg_ac, cfg_dc = parsed
        if (cfg_ac, cfg_dc) == (ac, dc):
            source = f"registry+powercfg:{scheme}"
        else:
            # Disagreement means one of the two readers is stale; failing
            # closed is cheaper than losing hours to a silent standby.
            raise RuntimeError(
                f"{label} mismatch between registry "
                f"(ac={ac}s dc={dc}s) and powercfg (ac={cfg_ac}s dc={cfg_dc}s)"
            )
    return SleepPolicy(ac_s=ac, dc_s=dc, source=source, raw=raw, label=label)


def probe_standby_idle() -> SleepPolicy:
    """Return the current standby-idle policy, raising on unsupported hosts."""
    return _probe_setting(
        SUB_SLEEP_GUID,
        STANDBY_IDLE_GUID,
        "standbyidle",
        "SUB_SLEEP",
        "STANDBYIDLE",
    )


def probe_hibernate_idle() -> SleepPolicy:
    """Return the current hibernate-idle policy, raising on unsupported hosts."""
    return _probe_setting(
        SUB_SLEEP_GUID,
        HIBERNATE_IDLE_GUID,
        "hibernateidle",
        "SUB_SLEEP",
        "HIBERNATEIDLE",
        strict_powercfg=True,
    )


def probe_display_idle() -> SleepPolicy:
    """Return the current display-idle policy, raising on unsupported hosts."""
    return _probe_setting(
        SUB_VIDEO_GUID,
        VIDEO_IDLE_GUID,
        "videoidle",
        "SUB_VIDEO",
        "VIDEOIDLE",
    )


def probe_lid_action() -> SleepPolicy:
    """Return the lid-close action AC/DC indices, raising on readback failure."""
    return _probe_setting(
        SUB_BUTTONS_GUID,
        LID_ACTION_GUID,
        "lidaction",
        "SUB_BUTTONS",
        "LIDACTION",
        strict_powercfg=True,
    )


def _desktop_int(value: object) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return 0


def probe_screensaver() -> ScreensaverPolicy:
    """Return the per-user screensaver flag and timeout.

    A missing registry value is treated as disabled (0), matching the Windows
    default when the screensaver was never configured.
    """
    import winreg

    if not is_windows():
        raise RuntimeError("screensaver probe is Windows only")

    active = 0
    timeout = 0
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _DESKTOP_KEY) as key:
            try:
                active = _desktop_int(winreg.QueryValueEx(key, "ScreenSaveActive")[0])
            except FileNotFoundError:
                active = 0
            try:
                timeout = _desktop_int(winreg.QueryValueEx(key, "ScreenSaveTimeOut")[0])
            except FileNotFoundError:
                timeout = 0
    except OSError as error:
        raise RuntimeError(f"screensaver registry read failed: {error}") from error
    return ScreensaverPolicy(
        active=active, timeout_s=timeout, source=f"registry:HKCU\\{_DESKTOP_KEY}"
    )


def _check(
    probe: object, label: str, failure_hint: str
) -> tuple[bool, str]:
    if not is_windows():
        return True, f"{label} check skipped (non-Windows)"
    try:
        policy = probe()  # type: ignore[operator]
    except Exception as error:  # noqa: BLE001 - surface the reason, fail closed
        return False, f"{label} probe failed: {type(error).__name__}: {error}"
    if not policy.disabled:
        return False, policy.describe() + f" -> {failure_hint}"
    return True, policy.describe()


def check_standby_disabled() -> tuple[bool, str]:
    """(ok, detail) for the resource level; non-Windows skips as ok."""
    return _check(
        probe_standby_idle,
        "standbyidle",
        "Modern Standby can freeze training; set STANDBYIDLE to 0",
    )


def check_hibernate_idle_disabled() -> tuple[bool, str]:
    """(ok, detail); hibernate idle must be zero AC/DC, non-Windows skips."""
    return _check(
        probe_hibernate_idle,
        "hibernateidle",
        "system must not hibernate idle during training; set HIBERNATEIDLE to 0",
    )


def check_display_on_required() -> tuple[bool, str]:
    """(ok, detail); display must stay on during training, non-Windows skips."""
    return _check(
        probe_display_idle,
        "videoidle",
        "display must stay on during training; set VIDEOIDLE to 0",
    )


def check_lid_action_none() -> tuple[bool, str]:
    """(ok, detail); lid close must do nothing AC/DC, non-Windows skips."""
    return _check(
        probe_lid_action,
        "lidaction",
        "closing the lid must not sleep/hibernate/shutdown; set LIDACTION AC/DC to 0",
    )


def check_screensaver_disabled() -> tuple[bool, str]:
    """(ok, detail); per-user screensaver must be off, non-Windows skips."""
    return _check(
        probe_screensaver,
        "screensaver",
        "screensaver would blank the screen during training; "
        "set ScreenSaveActive=0 and ScreenSaveTimeOut=0",
    )
