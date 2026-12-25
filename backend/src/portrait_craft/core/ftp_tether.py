"""Lightweight write-only asyncio wireless FTP photo receiver for desktop tethering.

Allows pro cameras (Canon R5/R6 II/R3, Nikon Z8/Z9/Z6 III, Sony A7M4/A7R5/A1,
Fujifilm X-H2S/GFX100 II, Panasonic S5 IIX, Leica SL3) to push RAW/JPEG captures
directly over studio Wi-Fi into Portrait Craft projects without third-party daemons.

Security invariants:
- Disabled by default; starts only on explicit local desktop admin action.
- Mandatory USER/PASS login with constant-time comparison and per-IP brute-force cooldown.
- Strictly write-only: RETR/DELE/RMD/RNFR/RNTO/APPE/SITE are refused with 550.
- LIST/NLST return empty virtual listings so local filesystem contents are never exposed.
- Active PORT enforces target IP == control peer IP (prevents FTP bounce attacks).
- Filename sanitization blocks path traversal (`..`), hidden files, and non-image extensions,
  enforces a 256 MB per-file cap, and deduplicates names without overwriting existing captures.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import os
import re
import secrets
import socket
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from portrait_craft.core.pipeline import SUPPORTED_IMAGE_EXTENSIONS
from portrait_craft.core.security import PathGuard

DEFAULT_FTP_PORT = 2121
MAX_FTP_PORT_PROBE = 2129
DEFAULT_MAX_UPLOAD_BYTES = 256 * 1024 * 1024
_AUTH_MAX_FAILURES = 5
_AUTH_COOLDOWN_SECONDS = 10.0

_FORBIDDEN_COMMANDS = frozenset({
    "RETR",
    "DELE",
    "RMD",
    "XRMD",
    "RNFR",
    "RNTO",
    "APPE",
    "STOU",
    "REST",
    "SITE",
    "SIZE",
    "MDTM",
    "MLSD",
    "MLST",
})

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]")


class FtpTetherStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_dir: str | None = Field(default=None, max_length=4096)
    project_id: str | None = Field(default=None, max_length=128)
    port: int = Field(default=DEFAULT_FTP_PORT, ge=0, le=65535)
    username: str | None = Field(default=None, min_length=1, max_length=32)
    password: str | None = Field(default=None, min_length=4, max_length=32)


class FtpTetherStatus(BaseModel):
    running: bool = False
    port: int = DEFAULT_FTP_PORT
    host_ips: list[str] = Field(default_factory=list)
    username: str = "pc"
    password: str = ""
    target_dir: str = ""
    project_id: str | None = None
    received_count: int = 0
    last_filename: str = ""
    last_saved_path: str = ""
    last_error: str = ""


def _generate_six_digit_pin() -> str:
    return f"{100000 + secrets.randbelow(900000)}"


def is_valid_ftp_photo_filename(raw_name: str) -> bool:
    if not raw_name or ".." in raw_name or "\x00" in raw_name:
        return False
    base = raw_name.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not base or base.startswith("."):
        return False
    suffix = Path(base).suffix.lower()
    return suffix in SUPPORTED_IMAGE_EXTENSIONS


def sanitize_ftp_photo_filename(raw_name: str) -> str:
    base = raw_name.replace("\\", "/").rsplit("/", 1)[-1].strip()
    cleaned = _SAFE_NAME_RE.sub("_", base)
    return cleaned or f"FTP_{int(time.time() * 1000)}.JPG"


def _is_tailscale_cgnat(ip: ipaddress.IPv4Address) -> bool:
    return ip in ipaddress.IPv4Network("100.64.0.0/10")


def discover_local_lan_ips() -> list[str]:
    """Return private LAN IPv4 addresses while excluding loopback, link-local, and Tailscale."""
    candidates: list[tuple[int, str]] = []
    seen: set[str] = set()

    def _consider(raw_ip: str) -> None:
        if raw_ip in seen:
            return
        try:
            addr = ipaddress.IPv4Address(raw_ip)
        except ValueError:
            return
        if addr.is_loopback or addr.is_link_local or addr.is_unspecified or addr.is_multicast:
            return
        if _is_tailscale_cgnat(addr) or not addr.is_private:
            return
        seen.add(raw_ip)
        priority = 0 if raw_ip.startswith("192.168.") else (1 if raw_ip.startswith("10.") else 2)
        candidates.append((priority, raw_ip))

    # Best-effort primary route probe (does not transmit any packet).
    for target in ("192.168.1.1", "10.0.0.1", "8.8.8.8"):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect((target, 80))
            _consider(sock.getsockname()[0])
        except OSError:
            pass
        finally:
            sock.close()

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            _consider(str(info[4][0]))
    except OSError:
        pass

    candidates.sort(key=lambda item: (item[0], item[1]))
    return [ip for _, ip in candidates]


def _reserve_unique_path(directory: Path, filename: str) -> Path:
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    candidate = directory / filename
    counter = 1
    while candidate.exists():
        candidate = directory / f"{stem}_{counter}{suffix}"
        counter += 1
    return candidate


class _PassiveDataChannel:
    """Single-use passive TCP listener (PASV/EPSV) with strict client-IP match."""

    def __init__(self, expected_peer_ip: str) -> None:
        self.expected_peer_ip = expected_peer_ip
        self._server: asyncio.AbstractServer | None = None
        self._conn_future: asyncio.Future[tuple[asyncio.StreamReader, asyncio.StreamWriter]] | None = None
        self.port: int = 0

    async def open(self, bind_host: str) -> int:
        loop = asyncio.get_running_loop()
        self._conn_future = loop.create_future()

        async def _on_connect(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            peer = writer.get_extra_info("peername")
            peer_ip = str(peer[0]) if peer else ""
            if (
                self.expected_peer_ip
                and peer_ip
                and peer_ip != self.expected_peer_ip
                and not (peer_ip.startswith("127.") and self.expected_peer_ip.startswith("127."))
            ):
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()
                return
            if self._conn_future is not None and not self._conn_future.done():
                self._conn_future.set_result((reader, writer))
            else:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

        self._server = await asyncio.start_server(_on_connect, host=bind_host, port=0)
        sock = self._server.sockets[0] if self._server.sockets else None
        self.port = int(sock.getsockname()[1]) if sock is not None else 0
        return self.port

    async def accept(self, timeout: float = 15.0) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        if self._conn_future is None:
            raise OSError("Passive data socket not opened.")
        try:
            return await asyncio.wait_for(self._conn_future, timeout=timeout)
        finally:
            await self.close_listener()

    async def close_listener(self) -> None:
        if self._server is not None:
            # Python 3.12+ Server.wait_closed() waits for all accepted streams to close,
            # so only stop accepting new connections here and let the data handler close the stream.
            self._server.close()
            self._server = None


class FtpTetherReceiver:
    """Asyncio write-only FTP server that ingests camera photos into a folder and optional project."""

    def __init__(
        self,
        *,
        default_capture_dir: Path,
        path_guard: PathGuard,
        on_photo_saved: Callable[[Path, str | None], Awaitable[None]] | None = None,
        max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    ) -> None:
        self._default_capture_dir = default_capture_dir.resolve(strict=False)
        self._path_guard = path_guard
        self._on_photo_saved = on_photo_saved
        self._max_upload_bytes = max(1024, int(max_upload_bytes))

        self._lock = asyncio.Lock()
        self._server: asyncio.AbstractServer | None = None
        self._active_tasks: set[asyncio.Task[Any]] = set()
        self._running = False
        self._bind_host = "0.0.0.0"
        self._port = DEFAULT_FTP_PORT
        self._username = "pc"
        self._password = _generate_six_digit_pin()
        self._target_dir: Path = self._default_capture_dir
        self._project_id: str | None = None
        self._received_count = 0
        self._last_filename = ""
        self._last_saved_path = ""
        self._last_error = ""
        self._failed_auth: dict[str, tuple[int, float]] = {}

    def get_status(self) -> FtpTetherStatus:
        return FtpTetherStatus(
            running=self._running,
            port=self._port,
            host_ips=discover_local_lan_ips() if self._running else [],
            username=self._username,
            password=self._password,
            target_dir=str(self._target_dir),
            project_id=self._project_id,
            received_count=self._received_count,
            last_filename=self._last_filename,
            last_saved_path=self._last_saved_path,
            last_error=self._last_error,
        )

    async def start(
        self,
        *,
        target_dir: str | Path | None = None,
        project_id: str | None = None,
        port: int = DEFAULT_FTP_PORT,
        username: str | None = None,
        password: str | None = None,
        bind_host: str = "0.0.0.0",
    ) -> FtpTetherStatus:
        async with self._lock:
            resolved_dir = self._resolve_target_dir(target_dir)
            resolved_dir.mkdir(parents=True, exist_ok=True)
            self._target_dir = resolved_dir
            self._project_id = project_id.strip() if isinstance(project_id, str) and project_id.strip() else None

            if username is not None and username.strip():
                self._username = username.strip()[:32]
            if password is not None and len(password.strip()) >= 4:
                self._password = password.strip()[:32]
            elif not self._password:
                self._password = _generate_six_digit_pin()

            if self._running and self._server is not None:
                return self.get_status()

            self._bind_host = bind_host
            self._last_error = ""
            server, bound_port = await self._bind_server(bind_host, port)
            self._server = server
            self._port = bound_port
            self._running = True
            return self.get_status()

    async def stop(self) -> FtpTetherStatus:
        async with self._lock:
            self._running = False
            server = self._server
            self._server = None
            if server is not None:
                server.close()
            tasks = list(self._active_tasks)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._active_tasks.clear()
            if server is not None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(server.wait_closed(), timeout=1.0)
            return self.get_status()

    def _resolve_target_dir(self, target_dir: str | Path | None) -> Path:
        if target_dir is None or not str(target_dir).strip():
            return self._default_capture_dir
        return self._path_guard.validate_write_path(target_dir)

    async def _bind_server(self, bind_host: str, preferred_port: int) -> tuple[asyncio.AbstractServer, int]:
        if preferred_port == 0:
            srv = await asyncio.start_server(self._on_client, host=bind_host, port=0)
            sock = srv.sockets[0]
            return srv, int(sock.getsockname()[1])

        max_probe = max(preferred_port, MAX_FTP_PORT_PROBE) if preferred_port == DEFAULT_FTP_PORT else preferred_port
        last_exc: OSError | None = None
        for candidate in range(preferred_port, max_probe + 1):
            try:
                srv = await asyncio.start_server(self._on_client, host=bind_host, port=candidate)
                return srv, candidate
            except OSError as exc:
                last_exc = exc
        raise OSError(f"Unable to bind FTP tether port ({preferred_port}-{max_probe}): {last_exc}")

    def _on_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(self._handle_client(reader, writer))
        self._active_tasks.add(task)
        task.add_done_callback(self._active_tasks.discard)

    def _is_throttled(self, peer_ip: str) -> bool:
        entry = self._failed_auth.get(peer_ip)
        if not entry:
            return False
        fails, until = entry
        if fails >= _AUTH_MAX_FAILURES and time.monotonic() < until:
            return True
        if until > 0.0 and time.monotonic() >= until:
            self._failed_auth.pop(peer_ip, None)
        return False

    def _record_auth_failure(self, peer_ip: str) -> None:
        if peer_ip not in self._failed_auth and len(self._failed_auth) >= 4096:
            oldest_ip = next(iter(self._failed_auth))
            self._failed_auth.pop(oldest_ip, None)
        fails, _ = self._failed_auth.get(peer_ip, (0, 0.0))
        fails += 1
        until = time.monotonic() + _AUTH_COOLDOWN_SECONDS if fails >= _AUTH_MAX_FAILURES else 0.0
        self._failed_auth[peer_ip] = (fails, until)

    def _clear_auth_failures(self, peer_ip: str) -> None:
        self._failed_auth.pop(peer_ip, None)

    @staticmethod
    async def _send_line(writer: asyncio.StreamWriter, text: str) -> None:
        writer.write(f"{text}\r\n".encode())
        await writer.drain()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peer = writer.get_extra_info("peername")
        peer_ip = str(peer[0]) if peer else ""
        local_sock = writer.get_extra_info("sockname")
        local_ip = str(local_sock[0]) if local_sock else "127.0.0.1"
        if local_ip in ("0.0.0.0", "::", ""):
            lan_ips = discover_local_lan_ips()
            local_ip = lan_ips[0] if lan_ips else "127.0.0.1"

        authenticated = False
        pending_user = ""
        passive: _PassiveDataChannel | None = None
        active_target: tuple[str, int] | None = None

        async def _clear_data_mode() -> None:
            nonlocal passive, active_target
            if passive is not None:
                await passive.close_listener()
                passive = None
            active_target = None

        async def _open_data_connection() -> tuple[asyncio.StreamReader, asyncio.StreamWriter] | None:
            nonlocal passive, active_target
            if passive is not None:
                ch = passive
                passive = None
                try:
                    return await ch.accept(timeout=15.0)
                except (OSError, TimeoutError):
                    return None
            if active_target is not None:
                host, port = active_target
                active_target = None
                try:
                    return await asyncio.wait_for(asyncio.open_connection(host, port), timeout=10.0)
                except (OSError, TimeoutError):
                    return None
            return None

        try:
            await self._send_line(writer, "220 Portrait Craft Wireless FTP Receiver Ready")

            while self._running:
                try:
                    raw_line = await asyncio.wait_for(reader.readline(), timeout=120.0)
                except TimeoutError:
                    break
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue

                parts = line.split(" ", 1)
                cmd = parts[0].upper()
                arg = parts[1].strip() if len(parts) > 1 else ""

                if cmd == "QUIT":
                    await self._send_line(writer, "221 Goodbye.")
                    break
                if cmd == "NOOP":
                    await self._send_line(writer, "200 NOOP ok.")
                    continue
                if cmd == "SYST":
                    await self._send_line(writer, "215 UNIX Type: L8")
                    continue
                if cmd == "FEAT":
                    writer.write(b"211-Features:\r\n UTF8\r\n PASV\r\n EPSV\r\n211 End\r\n")
                    await writer.drain()
                    continue
                if cmd == "OPTS":
                    await self._send_line(writer, "200 OPTS accepted.")
                    continue
                if cmd == "USER":
                    pending_user = arg
                    authenticated = False
                    await self._send_line(writer, "331 Username okay, need password.")
                    continue
                if cmd == "PASS":
                    if self._is_throttled(peer_ip):
                        await self._send_line(writer, "421 Too many failed login attempts, retry later.")
                        break
                    user_ok = secrets.compare_digest(pending_user, self._username)
                    pass_ok = secrets.compare_digest(arg, self._password)
                    if user_ok and pass_ok:
                        authenticated = True
                        self._clear_auth_failures(peer_ip)
                        await self._send_line(writer, "230 User logged in, proceed.")
                    else:
                        authenticated = False
                        self._record_auth_failure(peer_ip)
                        await self._send_line(writer, "530 Login incorrect.")
                    continue

                if not authenticated:
                    await self._send_line(writer, "530 Please login with USER and PASS.")
                    continue

                if cmd in _FORBIDDEN_COMMANDS:
                    await self._send_line(writer, "550 Command disabled for write-only photo receiver.")
                    continue

                if cmd in ("TYPE", "MODE", "STRU"):
                    await self._send_line(writer, f"200 {cmd} set.")
                elif cmd in ("PWD", "XPWD"):
                    await self._send_line(writer, '257 "/" is current directory.')
                elif cmd in ("CWD", "XCWD"):
                    if ".." in arg:
                        await self._send_line(writer, "550 Invalid directory path.")
                    else:
                        await self._send_line(writer, "250 Directory changed.")
                elif cmd in ("MKD", "XMKD"):
                    if ".." in arg or "\x00" in arg:
                        await self._send_line(writer, "550 Invalid directory name.")
                    else:
                        await self._send_line(writer, '257 "/" virtual directory ready.')
                elif cmd == "PASV":
                    await _clear_data_mode()
                    ch = _PassiveDataChannel(peer_ip)
                    data_port = await ch.open(self._bind_host)
                    passive = ch
                    octets = local_ip.split(".")
                    if len(octets) != 4:
                        octets = ["127", "0", "0", "1"]
                    p1, p2 = (data_port >> 8) & 0xFF, data_port & 0xFF
                    await self._send_line(
                        writer,
                        f"227 Entering Passive Mode ({octets[0]},{octets[1]},{octets[2]},{octets[3]},{p1},{p2}).",
                    )
                elif cmd == "EPSV":
                    await _clear_data_mode()
                    ch = _PassiveDataChannel(peer_ip)
                    data_port = await ch.open(self._bind_host)
                    passive = ch
                    await self._send_line(writer, f"229 Entering Extended Passive Mode (|||{data_port}|).")
                elif cmd == "PORT":
                    await _clear_data_mode()
                    nums = [p.strip() for p in arg.split(",")]
                    if len(nums) != 6 or not all(n.isdigit() and 0 <= int(n) <= 255 for n in nums):
                        await self._send_line(writer, "501 Invalid PORT syntax.")
                        continue
                    target_ip = ".".join(nums[:4])
                    target_port = (int(nums[4]) << 8) | int(nums[5])
                    if target_port <= 0:
                        await self._send_line(writer, "501 Invalid PORT number.")
                        continue
                    if peer_ip and target_ip != peer_ip:
                        await self._send_line(writer, "504 Active PORT target must match control peer.")
                        continue
                    active_target = (target_ip, target_port)
                    await self._send_line(writer, "200 PORT command successful.")
                elif cmd in ("LIST", "NLST"):
                    if passive is None and active_target is None:
                        await self._send_line(writer, "425 Can't open data connection.")
                        continue
                    await self._send_line(writer, "150 Opening virtual empty directory listing.")
                    conn = await _open_data_connection()
                    if conn is None:
                        await self._send_line(writer, "425 Can't open data connection.")
                        continue
                    _, data_writer = conn
                    data_writer.close()
                    with contextlib.suppress(Exception):
                        await data_writer.wait_closed()
                    await self._send_line(writer, "226 Transfer complete.")
                elif cmd == "STOR":
                    if not is_valid_ftp_photo_filename(arg):
                        await _clear_data_mode()
                        await self._send_line(
                            writer,
                            "553 Rejected filename or unsupported photo extension.",
                        )
                        continue
                    if passive is None and active_target is None:
                        await self._send_line(writer, "425 Use PASV or PORT first.")
                        continue
                    await self._send_line(writer, "150 Opening binary mode data connection.")
                    conn = await _open_data_connection()
                    if conn is None:
                        await self._send_line(writer, "425 Can't open data connection.")
                        continue
                    data_reader, data_writer = conn
                    ok, err_code, err_msg = await self._receive_photo_stream(arg, data_reader, data_writer)
                    if ok:
                        await self._send_line(writer, "226 Photo received.")
                    else:
                        await self._send_line(writer, f"{err_code} {err_msg}")
                else:
                    await self._send_line(writer, "502 Command not implemented.")
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            await _clear_data_mode()
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _receive_photo_stream(
        self,
        raw_filename: str,
        data_reader: asyncio.StreamReader,
        data_writer: asyncio.StreamWriter,
    ) -> tuple[bool, int, str]:
        safe_name = sanitize_ftp_photo_filename(raw_filename)
        self._target_dir.mkdir(parents=True, exist_ok=True)
        part_path = self._target_dir / f".ftp_{secrets.token_hex(8)}_{safe_name}.part"
        total = 0
        exceeded = False

        try:
            with part_path.open("wb") as handle:
                while True:
                    chunk = await asyncio.wait_for(data_reader.read(65536), timeout=30.0)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > self._max_upload_bytes:
                        exceeded = True
                        break
                    handle.write(chunk)
        except (OSError, TimeoutError) as exc:
            self._last_error = f"FTP receive failed ({safe_name}): {exc}"
            with contextlib.suppress(OSError):
                part_path.unlink(missing_ok=True)
            return False, 426, "Connection closed; transfer aborted."
        finally:
            data_writer.close()
            with contextlib.suppress(Exception):
                await data_writer.wait_closed()

        if exceeded:
            with contextlib.suppress(OSError):
                part_path.unlink(missing_ok=True)
            self._last_error = f"Rejected oversized FTP upload (> {self._max_upload_bytes} bytes): {safe_name}"
            return False, 552, "File exceeds maximum allowed photo size."

        if total <= 0:
            with contextlib.suppress(OSError):
                part_path.unlink(missing_ok=True)
            return False, 451, "Empty upload rejected."

        async with self._lock:
            final_path = _reserve_unique_path(self._target_dir, safe_name)
            os.replace(part_path, final_path)
            self._received_count += 1
            self._last_filename = final_path.name
            self._last_saved_path = str(final_path)
            self._last_error = ""
            project_id = self._project_id

        if self._on_photo_saved is not None:
            try:
                await self._on_photo_saved(final_path, project_id)
            except Exception as exc:
                self._last_error = f"Photo saved ({final_path.name}) but project import failed: {exc}"

        return True, 226, "Photo received."
