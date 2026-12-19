"""``kolega-code gateway`` — run and inspect the messaging gateway daemon."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from filelock import FileLock
from filelock import Timeout as FileLockTimeout

from kolega_code.cli.settings import SettingsStoreError
from kolega_code.gateway.access import AccessControlError, GatewayAccessControl
from kolega_code.gateway.access_settings import AccessSettingsError, parse_allowed_users, validate_access_settings
from kolega_code.gateway.adapters import adapter_names, build_adapter
from kolega_code.gateway.config import GatewayConfig, GatewayConfigError, load_gateway_config
from kolega_code.gateway.daemon import (
    GatewayDaemon,
    GatewayDaemonError,
    GatewayShutdownIncomplete,
    LOCK_FILE_NAME,
    PID_FILE_NAME,
    STATUS_FILE_NAME,
    STATUS_STALE_SECONDS,
)
from kolega_code.gateway.adapters.echo import EchoTurnHandler
from kolega_code.gateway.service import (
    LAUNCHD_LABEL,
    SERVICE_NAME,
    install_service,
    is_service_installed,
    restart_service,
    service_state_summary,
    uninstall_service,
)


def add_gateway_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    gateway = subparsers.add_parser("gateway", help="Run the messaging gateway (chat platforms to agent sessions).")
    gateway_sub = gateway.add_subparsers(dest="gateway_command", required=True)

    run = gateway_sub.add_parser("run", help="Run the gateway in the foreground.")
    run.add_argument(
        "--adapter",
        choices=adapter_names(),
        default=None,
        help="Messaging adapter to run (default: the gateway.adapter setting, else echo).",
    )
    run.add_argument(
        "--project",
        type=Path,
        default=None,
        help="Directory the gateway's agent sessions work in "
        "(default: the gateway.project setting, else ~/kolega-code-workspace).",
    )
    run.add_argument("--state-dir", type=Path, default=None, help="Override the state directory.")
    run.add_argument("--provider", help="Provider for the gateway's main coding model.")
    run.add_argument("--model", help="Main coding model for gateway sessions.")

    status = gateway_sub.add_parser("status", help="Show whether the gateway daemon is running.")
    status.add_argument("--state-dir", type=Path, default=None, help="Override the state directory.")

    pairing = gateway_sub.add_parser("pairing", help="Manage pending sender pairing requests.")
    pairing_sub = pairing.add_subparsers(dest="pairing_command", required=True)
    pairing_list = pairing_sub.add_parser("list", help="List pending pairing requests.")
    pairing_list.add_argument("--state-dir", type=Path, default=None, help="Override the state directory.")
    pairing_approve = pairing_sub.add_parser("approve", help="Approve a pending pairing code.")
    pairing_approve.add_argument("code", help="The pairing code a new sender was told to relay to you.")
    pairing_approve.add_argument("--state-dir", type=Path, default=None, help="Override the state directory.")

    install = gateway_sub.add_parser("install", help="Install the gateway as a user-level background service.")
    install.add_argument("--state-dir", type=Path, default=None, help="Override the state directory.")
    install.add_argument("--project", type=Path, default=None, help="Directory the service's sessions work in.")
    install.add_argument("--adapter", choices=adapter_names(), default=None, help="Messaging adapter the service runs.")

    uninstall = gateway_sub.add_parser("uninstall", help="Remove the gateway background service.")
    uninstall.add_argument("--state-dir", type=Path, default=None, help="Override the state directory.")

    restart = gateway_sub.add_parser("restart", help="Restart the gateway background service.")
    restart.add_argument("--state-dir", type=Path, default=None, help="Override the state directory.")

    telegram = gateway_sub.add_parser("telegram", help="Telegram adapter setup.")
    telegram_sub = telegram.add_subparsers(dest="telegram_command", required=True)
    setup = telegram_sub.add_parser("setup", help="Save the @BotFather bot token (stored in settings.json).")
    setup.add_argument("--token", default=None, help="Provide the token directly instead of prompting.")
    setup.add_argument(
        "--allow",
        default=None,
        metavar="USER_IDS",
        help="Comma-separated numeric Telegram user IDs. Omit to preserve configured IDs; "
        'use --allow "" to clear them (paired approvals remain). No authorized users = locked unless pairing is enabled.',
    )
    setup.add_argument("--verify", action="store_true", help="Check the token against the Telegram API before saving.")
    setup.add_argument("--clear", action="store_true", help="Remove the saved token instead.")
    setup.add_argument("--state-dir", type=Path, default=None, help="Override the state directory.")


def run_gateway(args: argparse.Namespace) -> int:
    """Dispatch ``kolega-code gateway ...`` (sync entry point for cli/main.py)."""
    watchdog: threading.Event | None = None

    def arm_shutdown() -> None:
        nonlocal watchdog
        from kolega_code.cli.main import _arm_exit_watchdog

        if watchdog is None:
            watchdog = _arm_exit_watchdog(seconds=20, force_exit=lambda _code: os._exit(1))

    try:
        return asyncio.run(_run_gateway(args, on_shutdown=arm_shutdown))
    except (GatewayDaemonError, GatewayConfigError, SettingsStoreError, AccessSettingsError) as exc:
        print(f"gateway: {exc}", file=sys.stderr)
        return 1
    finally:
        if watchdog is not None:
            watchdog.set()


async def _run_gateway(args: argparse.Namespace, *, on_shutdown: Callable[[], None] | None = None) -> int:
    config = load_gateway_config(
        state_dir=args.state_dir,
        project=getattr(args, "project", None),
        adapter=getattr(args, "adapter", None),
    )
    if args.gateway_command == "status":
        return _gateway_status(config)
    if args.gateway_command == "pairing":
        return _gateway_pairing(args, config)
    if args.gateway_command == "telegram":
        return await _gateway_telegram(args, config)
    if args.gateway_command in ("install", "uninstall", "restart"):
        return _gateway_service(args, config)
    return await _gateway_run(config, args, on_shutdown=on_shutdown)


async def _gateway_telegram(args: argparse.Namespace, config: GatewayConfig) -> int:
    import getpass

    from kolega_code.cli.settings import SettingsStore
    from kolega_code.gateway.adapters.telegram.validation import validate_bot_token

    settings_store = SettingsStore(root=config.state_dir)
    if args.clear:
        settings = settings_store.load()
        settings.telegram_bot_token = None
        settings_store.save(settings)
        print("gateway: saved telegram bot token removed")
        return 0
    token = (args.token or "").strip()
    if not token and not sys.stdin.isatty():
        token = sys.stdin.readline().strip()
    if not token:
        try:
            token = getpass.getpass("Telegram bot token (from @BotFather): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("gateway: no token provided", file=sys.stderr)
            return 1
    if not token:
        print("gateway: no token provided", file=sys.stderr)
        return 1
    try:
        token = validate_bot_token(token)
    except ValueError as exc:
        print(f"gateway: {exc}", file=sys.stderr)
        return 1
    allowed = args.allow
    if allowed is None and sys.stdin.isatty() and not args.token:
        allowed = (
            input("Your numeric Telegram user ID (blank keeps existing IDs; none configured/paired = locked): ").strip()
            or None
        )
    settings = settings_store.load()
    candidate = {**settings.gateway, "adapter": "telegram"}
    if allowed is not None:
        candidate["allowed_users"] = parse_allowed_users(allowed)
    # Validate all candidate restrictions before verification or token mutation.
    candidate = validate_access_settings(candidate, adapter="telegram")
    if args.verify:
        try:
            from aiogram import Bot

            bot = Bot(token=token)
            try:
                me = await bot.me()
            finally:
                await bot.session.close()
        except Exception:  # noqa: BLE001 — transport errors can contain the token-bearing URL
            print(
                "gateway: could not verify the token against Telegram; check the BotFather token and connection.",
                file=sys.stderr,
            )
            return 1
        print(f"gateway: token verified — @{me.username}")
    settings.telegram_bot_token = token
    settings.gateway = candidate
    settings_store.save(settings)
    print(f"gateway: telegram bot token saved (state: {config.state_dir})")
    if allowed is not None and not candidate["allowed_users"]:
        print("gateway: configured user IDs cleared; persisted pairing approvals were not revoked.")
    access = GatewayAccessControl(
        state_dir=config.state_dir,
        allowed_users=tuple(candidate.get("allowed_users", [])),
        pairing_enabled=candidate.get("pairing_enabled", False),
    ).summary()
    if not access["configured_users"] and not access["paired_users"]:
        state = "pairing-only (local approval required)" if access["pairing_enabled"] else "locked"
        print(
            f"gateway: WARNING: no operators are authorized; saved access policy is {state}. "
            'Configure --allow "123456789" or enable pairing in Settings → Gateway, '
            "then review and approve the intended user's code locally.",
            file=sys.stderr,
        )
    print(
        "gateway: restart the gateway to apply configured access changes. Authorized users are trusted operators; "
        "'ask' confirmations go to their chat, not a separate owner."
    )
    return 0


def _gateway_service(args: argparse.Namespace, config: GatewayConfig) -> int:
    if args.gateway_command == "install":
        if config.adapter != "telegram":
            print("gateway: only the telegram adapter can be installed as a service right now.", file=sys.stderr)
            return 1
        try:
            result = install_service(config)
        except RuntimeError as exc:
            print(f"gateway: {exc}", file=sys.stderr)
            return 1
        for note in result.notes:
            print(f"gateway: {note}")
        for note in _activate_service(args.gateway_command, result.unit_path):
            print(f"gateway: {note}")
        return 0
    if args.gateway_command == "restart":
        if not is_service_installed():
            print(
                "gateway: background service is not installed (run 'kolega-code gateway install' to set it up)",
                file=sys.stderr,
            )
            return 1
        success, notes = restart_service()
        for note in notes:
            if success:
                print(f"gateway: {note}")
            else:
                print(f"gateway: {note}", file=sys.stderr)
        return 0 if success else 1
    for note in _activate_service("uninstall", None):
        print(f"gateway: {note}")
    for note in uninstall_service(config):
        print(f"gateway: {note}")
    return 0


def _activate_service(action: str, unit_path: Path | None) -> list[str]:
    """Best-effort service activation; failures are notes, never fatal."""
    import platform

    if action == "uninstall":
        if platform.system() == "Darwin":
            _run_service_command(["launchctl", "bootout", f"gui/{os.getuid()}", LAUNCHD_LABEL])
            return ["launchd agent unloaded"]
        _run_service_command(["systemctl", "--user", "disable", "--now", SERVICE_NAME])
        return ["systemd unit disabled and stopped"]
    if platform.system() == "Darwin":
        _run_service_command(["launchctl", "bootout", f"gui/{os.getuid()}", LAUNCHD_LABEL])
        _run_service_command(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(unit_path)])
        return ["launchd agent loaded and started"]
    _run_service_command(["systemctl", "--user", "daemon-reload"])
    _run_service_command(["systemctl", "--user", "enable", "--now", SERVICE_NAME])
    return ["systemd unit enabled and started"]


def _run_service_command(argv: list[str]) -> None:
    import subprocess

    try:
        subprocess.run(argv, capture_output=True, check=False, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"gateway: warning: {argv[0]} failed: {exc}", file=sys.stderr)


def _gateway_pairing(args: argparse.Namespace, config: GatewayConfig) -> int:
    access = GatewayAccessControl(
        state_dir=config.state_dir,
        allowed_users=config.allowed_users,
        pairing_enabled=config.pairing_enabled,
        code_ttl_seconds=config.pairing_code_ttl_seconds,
    )
    if args.pairing_command == "list":
        pending = access.pending()
        if not pending:
            print("gateway: no pending pairing requests")
            return 0
        for request in pending:
            who = request.sender_name or request.sender_id
            print(
                f"gateway: {request.code}  {who}  "
                f"(sender ID {request.sender_id}; {request.channel} chat {request.chat_id})"
            )
        print(
            "gateway: approve only a code confirmed with the intended person; display names are not proof of identity."
        )
        return 0
    try:
        sender_id = access.approve(args.code)
    except AccessControlError as exc:
        print(f"gateway: {exc}", file=sys.stderr)
        return 1
    print(f"gateway: approved sender {sender_id}; their next message will reach the gateway")
    return 0


def _gateway_status(config: GatewayConfig) -> int:
    status_path = config.state_dir / STATUS_FILE_NAME
    payload = _read_status_file(status_path)
    if payload is not None and _pid_alive(payload.get("pid")):
        adapter_state = payload.get("adapter_state") or {}
        adapter_state_text = adapter_state.get("state", "unknown")
        heartbeat_age = _heartbeat_age_seconds(payload)
        if heartbeat_age is not None and heartbeat_age <= STATUS_STALE_SECONDS:
            shutdown_state = payload.get("shutdown_state")
            if shutdown_state in ("stopping", "incomplete"):
                print(
                    f"gateway: shutdown {shutdown_state} (pid {payload.get('pid')}); "
                    "admission stopped, cleanup and instance lock remain owned"
                )
                return 1
            started = str(payload.get("started_at") or "")[:19]
            print(
                f"gateway: running (pid {payload.get('pid')})\n"
                f"  adapter: {payload.get('adapter')} ({adapter_state_text})\n"
                f"  sessions: {payload.get('active_sessions')}\n"
                f"  errors: {payload.get('recent_errors')}\n"
                f"  since: {started} (heartbeat {heartbeat_age:.0f}s ago)"
            )
            _print_access_summary(payload.get("access"))
            return 0
        age_text = f"{heartbeat_age:.0f}s stale" if heartbeat_age is not None else "missing a valid heartbeat time"
        print(f"gateway: not responding (status file is {age_text})")
        _print_access_summary(None)
        return 1
    if payload is not None:
        # A heartbeat from a process that no longer exists (e.g. SIGKILLed).
        print(f"gateway: not running (stale heartbeat from pid {payload.get('pid')})")
        _print_service_state(config)
        return 0
    lock = FileLock(str(config.state_dir / LOCK_FILE_NAME))
    try:
        lock.acquire(timeout=0)
    except FileLockTimeout:
        pid = ""
        pid_path = config.state_dir / PID_FILE_NAME
        if pid_path.exists():
            pid = f" (pid {pid_path.read_text(encoding='utf-8').strip()})"
        print(f"gateway: running{pid} (state: {config.state_dir})")
        _print_access_summary(None)
        return 0
    lock.release()
    print(f"gateway: not running (state: {config.state_dir})")
    _print_service_state(config)
    return 0


def _print_access_summary(access: object) -> None:
    """Display only a complete enforced-policy snapshot, never current settings."""
    if (
        not isinstance(access, dict)
        or access.get("policy") not in ("locked", "pairing-only", "restricted", "local-echo")
        or type(access.get("configured_users")) is not int
        or access["configured_users"] < 0
        or type(access.get("paired_users")) is not int
        or access["paired_users"] < 0
        or not isinstance(access.get("pairing_enabled"), bool)
    ):
        print("  access policy unknown; restart/update to verify")
        return
    pairing = "enabled" if access["pairing_enabled"] else "disabled"
    print(
        f"  access: {access['policy']} "
        f"(configured users: {access['configured_users']}, paired users: {access['paired_users']}, pairing: {pairing})"
    )


def _print_service_state(config: GatewayConfig) -> None:
    summary = service_state_summary()
    if summary is None:
        return
    print(f"  service: {summary}")
    log_path = config.state_dir / "gateway.log"
    if log_path.exists():
        print(f"  log: {log_path}")


def _pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    except OSError:
        # EINVAL etc.: cannot tell; treat as alive rather than lying.
        return True
    return True


def _read_status_file(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return raw if isinstance(raw, dict) else None


def _heartbeat_age_seconds(payload: dict[str, Any]) -> float | None:
    raw = payload.get("heartbeat_at")
    if not isinstance(raw, str):
        return None
    try:
        heartbeat = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if heartbeat.tzinfo is None:
        heartbeat = heartbeat.replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - heartbeat).total_seconds())


def _build_turn_handler(config: GatewayConfig, adapter: Any, args: argparse.Namespace) -> Any:
    """The echo adapter stays the LLM-free transport harness; chat platforms
    run the real agent session host."""
    if config.adapter != "telegram":
        return EchoTurnHandler(adapter)
    from kolega_code.cli.config import CliConfigOverrides
    from kolega_code.cli.session_store import SessionStore
    from kolega_code.cli.settings import SettingsStore
    from kolega_code.gateway.sessions import AgentTurnHandler

    overrides = CliConfigOverrides(provider=getattr(args, "provider", None), model=getattr(args, "model", None))
    return AgentTurnHandler(
        config=config,
        adapter=adapter,
        store=SessionStore(root=config.state_dir),
        settings_store=SettingsStore(root=config.state_dir),
        overrides=overrides,
    )


async def _gateway_run(
    config: GatewayConfig, args: argparse.Namespace, *, on_shutdown: Callable[[], None] | None = None
) -> int:
    adapter = build_adapter(config)
    turn_handler = _build_turn_handler(config, adapter, args)
    daemon = GatewayDaemon(config, adapter, turn_handler=turn_handler)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            # No signal handlers on this loop; Ctrl-C still interrupts the run.
            pass

    exit_status = 0
    try:
        await daemon.start()
        print(f"gateway: {config.adapter} adapter running (project: {config.project_path}, state: {config.state_dir})")
        _print_access_summary(daemon.status().access)
        await stop.wait()
    finally:
        if on_shutdown is not None:
            on_shutdown()
        try:
            # The synchronous launcher watchdog also covers asyncio.run's final drain.
            await asyncio.wait_for(daemon.stop(), timeout=15)
            print("gateway: stopped")
        except (asyncio.TimeoutError, GatewayShutdownIncomplete):
            print("gateway: shutdown incomplete; cleanup and instance lock remain owned", file=sys.stderr)
            exit_status = 1
    return exit_status
