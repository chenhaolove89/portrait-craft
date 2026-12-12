"""SQLite-backed accounts, opaque sessions, and per-project authorization.

This service owns identities and shared project metadata, not camera files. It is
kept separate from the loopback administrator boundary used by the desktop.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO
from uuid import uuid4

from portrait_craft.core.collaboration_models import (
    AccountRequest,
    CollaborationIdentity,
    CollaborationSession,
    CollaborationStatus,
    CollaborationUser,
    MemberRequest,
    MemberUpdateRequest,
    OriginalStorageStatus,
    OriginalUploadReceipt,
    ProjectCreateRequest,
    ProjectEvent,
    ProjectEventPage,
    ProjectMember,
    SharedImage,
    SharedImageUpdate,
    SharedProjectDetail,
    SharedProjectSummary,
)
from portrait_craft.core.luts import LutLibrary
from portrait_craft.core.models import ExportRecipe
from portrait_craft.core.original_storage import OriginalStorage, OriginalStorageError
from portrait_craft.core.pipeline import SUPPORTED_IMAGE_EXTENSIONS
from portrait_craft.core.presets import resolve_preset

_ID = re.compile(r"[a-f0-9]{32}")
_USERNAME = re.compile(r"[a-z0-9][a-z0-9._-]{2,31}")
_SCRYPT = {"n": 2**14, "r": 8, "p": 1, "dklen": 32}


class CollaborationError(RuntimeError):
    """Base class for expected collaboration failures."""


class AuthenticationError(CollaborationError):
    """A credential or bearer session is invalid or expired."""


class CollaborationPermissionError(CollaborationError):
    """The authenticated user does not have the required project role."""


class CollaborationNotFoundError(CollaborationError):
    """The requested resource does not exist or is not visible to this user."""


class CollaborationConflictError(CollaborationError):
    """A unique identity or membership constraint would be violated."""


class LoginRateLimitError(CollaborationError):
    """Repeated failed login attempts must wait before retrying."""


class ImageConflictError(CollaborationConflictError):
    """Return the latest image so the client can rebase without losing a colleague's edit."""

    def __init__(self, current: SharedImage, project_revision: int) -> None:
        super().__init__("This photo changed on the server. Review the latest version before saving again.")
        self.current = current
        self.project_revision = project_revision


@dataclass(frozen=True)
class OriginalDownload:
    filename: str
    size: int
    sha256: str
    stream: BinaryIO


def _filename(value: str) -> str:
    filename = value.strip()
    if (not filename or len(filename) > 255 or filename in {".", ".."}
            or "/" in filename or "\\" in filename or "\x00" in filename):
        raise ValueError("A shared filename must be a basename of at most 255 characters.")
    if Path(filename).suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported original image format: {Path(filename).suffix}")
    return filename


def _username(value: str) -> str:
    normalized = value.strip().casefold()
    if not _USERNAME.fullmatch(normalized):
        raise ValueError("Usernames need 3–32 lowercase letters, digits, dots, dashes, or underscores.")
    return normalized


def _password(value: str) -> bytes:
    if not 12 <= len(value) <= 128:
        raise ValueError("Passwords must contain 12–128 characters.")
    return value.encode("utf-8")


def _user(row: sqlite3.Row) -> CollaborationUser:
    return CollaborationUser(
        user_id=row["user_id"], username=row["username"],
        display_name=row["display_name"], is_admin=bool(row["is_admin"]),
    )


class CollaborationStore:
    """Small, transactional identity service suitable for a trusted self-hosted deployment."""

    def __init__(
        self,
        db_path: Path,
        *,
        session_hours: int = 12,
        lut_library: LutLibrary | None = None,
        clock: Callable[[], datetime] | None = None,
        original_store: OriginalStorage | None = None,
        max_original_bytes: int = 1024 * 1024 * 1024,
    ) -> None:
        if not 1 <= session_hours <= 168:
            raise ValueError("Session lifetime must be between 1 and 168 hours.")
        if max_original_bytes < 1:
            raise ValueError("The original upload limit must be positive.")
        self.original_store = original_store
        self.max_original_bytes = max_original_bytes
        self.db_path = db_path.expanduser().resolve(strict=False)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_hours = session_hours
        self.lut_library = lut_library
        self.clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.RLock()
        self._login_attempts: dict[str, list[float]] = defaultdict(list)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    def _initialize(self) -> None:
        with self._lock, closing(self._connect()) as connection, connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL,
                    password_salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL,
                    is_admin INTEGER NOT NULL DEFAULT 0 CHECK (is_admin IN (0, 1)),
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_sha256 TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS sessions_user ON sessions(user_id);
                CREATE TABLE IF NOT EXISTS shared_projects (
                    project_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    owner_id TEXT NOT NULL REFERENCES users(user_id),
                    revision INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS project_members (
                    project_id TEXT NOT NULL REFERENCES shared_projects(project_id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('owner', 'editor', 'viewer')),
                    joined_at TEXT NOT NULL,
                    PRIMARY KEY (project_id, user_id)
                );
                CREATE INDEX IF NOT EXISTS project_members_user ON project_members(user_id);
                CREATE TABLE IF NOT EXISTS shared_images (
                    project_id TEXT NOT NULL REFERENCES shared_projects(project_id) ON DELETE CASCADE,
                    image_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    source_size_bytes INTEGER NOT NULL,
                    recipe TEXT NOT NULL,
                    rating INTEGER NOT NULL,
                    flag TEXT NOT NULL CHECK (flag IN ('none', 'keep', 'reject')),
                    comment TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    updated_by TEXT NOT NULL REFERENCES users(user_id),
                    updated_at TEXT NOT NULL,
                    original_upload_id TEXT,
                    PRIMARY KEY (project_id, image_id)
                );
                CREATE TABLE IF NOT EXISTS original_uploads (
                    upload_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES shared_projects(project_id) ON DELETE CASCADE,
                    image_id TEXT NOT NULL,
                    uploaded_by TEXT NOT NULL REFERENCES users(user_id),
                    filename TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    source_size_bytes INTEGER NOT NULL,
                    storage_key TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    bound_at TEXT,
                    UNIQUE (project_id, image_id)
                );
                CREATE TABLE IF NOT EXISTS project_events (
                    project_id TEXT NOT NULL REFERENCES shared_projects(project_id) ON DELETE CASCADE,
                    revision INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    actor_id TEXT NOT NULL REFERENCES users(user_id),
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (project_id, revision)
                );
                PRAGMA user_version = 3;
            """)
            columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(shared_images)")
            }
            if "original_upload_id" not in columns:
                connection.execute("ALTER TABLE shared_images ADD COLUMN original_upload_id TEXT")

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with self._lock:
            connection = self._connect()
            try:
                connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield connection
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                connection.close()

    def _now(self) -> datetime:
        now = self.clock()
        return now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)

    def _new_session(
        self, connection: sqlite3.Connection, user: CollaborationUser,
    ) -> CollaborationSession:
        token = secrets.token_urlsafe(32)
        now = self._now()
        expires = now + timedelta(hours=self.session_hours)
        connection.execute("DELETE FROM sessions WHERE expires_at <= ?", (now.isoformat(),))
        connection.execute(
            "INSERT INTO sessions (token_sha256, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (hashlib.sha256(token.encode("ascii")).hexdigest(), user.user_id,
             now.isoformat(), expires.isoformat()),
        )
        return CollaborationSession(user=user, token=token, expires_at=expires)

    @staticmethod
    def _create_user(
        connection: sqlite3.Connection, request: AccountRequest, *, is_admin: bool,
    ) -> CollaborationUser:
        username = _username(request.username)
        password = _password(request.password)
        display_name = request.display_name.strip()
        if not display_name:
            raise ValueError("Display name cannot be empty.")
        if connection.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
            raise CollaborationConflictError("This username is already registered.")
        user = CollaborationUser(
            user_id=uuid4().hex, username=username, display_name=display_name, is_admin=is_admin,
        )
        salt = secrets.token_bytes(16)
        digest = hashlib.scrypt(password, salt=salt, **_SCRYPT)
        connection.execute(
            "INSERT INTO users VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user.user_id, username, display_name, salt, digest, int(is_admin), datetime.now(UTC).isoformat()),
        )
        return user

    def status(self) -> CollaborationStatus:
        with self._transaction() as connection:
            count = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        return CollaborationStatus(enabled=True, needs_bootstrap=count == 0)

    def bootstrap(self, request: AccountRequest) -> CollaborationSession:
        """Create the first administrator exactly once; this is not open registration."""
        with self._transaction(write=True) as connection:
            if connection.execute("SELECT 1 FROM users LIMIT 1").fetchone():
                raise CollaborationConflictError("Initial administrator already exists. Sign in instead.")
            user = self._create_user(connection, request, is_admin=True)
            return self._new_session(connection, user)

    def create_user(self, token: str, request: AccountRequest) -> CollaborationUser:
        with self._transaction(write=True) as connection:
            actor = self._authenticate(connection, token)
            if not actor.user.is_admin:
                raise CollaborationPermissionError("Only an administrator can create accounts.")
            return self._create_user(connection, request, is_admin=False)

    def list_users(self, token: str) -> list[CollaborationUser]:
        with self._transaction() as connection:
            actor = self._authenticate(connection, token)
            if not actor.user.is_admin:
                raise CollaborationPermissionError("Only an administrator can list all accounts.")
            rows = connection.execute("SELECT * FROM users ORDER BY username").fetchall()
            return [_user(row) for row in rows]

    def _login_rate(self, key: str) -> None:
        now = time.monotonic()
        recent = [stamp for stamp in self._login_attempts[key] if now - stamp < 60]
        self._login_attempts[key] = recent
        if len(recent) >= 5:
            raise LoginRateLimitError("Too many failed sign-in attempts. Try again in 60 seconds.")

    def login(self, username: str, password: str, *, client: str = "") -> CollaborationSession:
        normalized = _username(username)
        key = f"{normalized}|{client}"
        with self._lock:
            self._login_rate(key)
        with self._transaction(write=True) as connection:
            row = connection.execute("SELECT * FROM users WHERE username = ?", (normalized,)).fetchone()
            salt = row["password_salt"] if row else b"portrait-craft"
            candidate = hashlib.scrypt(password.encode("utf-8"), salt=salt, **_SCRYPT)
            valid = row is not None and hmac.compare_digest(candidate, row["password_hash"])
            if not valid:
                with self._lock:
                    self._login_attempts[key].append(time.monotonic())
                raise AuthenticationError("Invalid username or password.")
            with self._lock:
                self._login_attempts.pop(key, None)
            return self._new_session(connection, _user(row))

    def _authenticate(self, connection: sqlite3.Connection, token: str) -> CollaborationIdentity:
        if not 20 <= len(token) <= 256:
            raise AuthenticationError("A valid bearer session is required.")
        digest = hashlib.sha256(token.encode("ascii", errors="ignore")).hexdigest()
        row = connection.execute(
            "SELECT u.*, s.expires_at FROM sessions s JOIN users u ON u.user_id = s.user_id "
            "WHERE s.token_sha256 = ?", (digest,),
        ).fetchone()
        if row is None:
            raise AuthenticationError("The session is invalid or has been revoked.")
        expires = datetime.fromisoformat(row["expires_at"])
        if expires <= self._now():
            connection.execute("DELETE FROM sessions WHERE token_sha256 = ?", (digest,))
            raise AuthenticationError("The session has expired. Sign in again.")
        return CollaborationIdentity(user=_user(row), expires_at=expires)

    def me(self, token: str) -> CollaborationIdentity:
        with self._transaction() as connection:
            return self._authenticate(connection, token)

    def logout(self, token: str) -> None:
        with self._transaction(write=True) as connection:
            self._authenticate(connection, token)
            connection.execute(
                "DELETE FROM sessions WHERE token_sha256 = ?",
                (hashlib.sha256(token.encode("ascii")).hexdigest(),),
            )

    @staticmethod
    def _access(
        connection: sqlite3.Connection, user_id: str, project_id: str,
    ) -> sqlite3.Row:
        if not _ID.fullmatch(project_id):
            raise CollaborationNotFoundError("Shared project not found.")
        row = connection.execute(
            "SELECT p.*, m.role FROM shared_projects p JOIN project_members m "
            "ON m.project_id = p.project_id WHERE p.project_id = ? AND m.user_id = ?",
            (project_id, user_id),
        ).fetchone()
        if row is None:
            raise CollaborationNotFoundError("Shared project not found or you are not a member.")
        return row

    def create_project(self, token: str, request: ProjectCreateRequest) -> SharedProjectDetail:
        name = request.name.strip()
        if not name:
            raise ValueError("Project name cannot be empty.")
        with self._transaction(write=True) as connection:
            identity = self._authenticate(connection, token)
            project_id = uuid4().hex
            now = self._now().isoformat()
            connection.execute(
                "INSERT INTO shared_projects VALUES (?, ?, ?, 1, ?, ?)",
                (project_id, name, identity.user.user_id, now, now),
            )
            connection.execute(
                "INSERT INTO project_members VALUES (?, ?, 'owner', ?)",
                (project_id, identity.user.user_id, now),
            )
            connection.execute(
                "INSERT INTO project_events VALUES (?, 1, 'project.created', ?, ?, ?)",
                (project_id, identity.user.user_id, json.dumps({"name": name}), now),
            )
        return self.project(token, project_id)

    def list_projects(self, token: str) -> list[SharedProjectSummary]:
        with self._transaction() as connection:
            identity = self._authenticate(connection, token)
            rows = connection.execute(
                "SELECT p.*, m.role, COUNT(all_members.user_id) AS member_count, "
                "(SELECT COUNT(*) FROM shared_images i WHERE i.project_id = p.project_id) AS image_count "
                "FROM project_members m JOIN shared_projects p ON p.project_id = m.project_id "
                "JOIN project_members all_members ON all_members.project_id = p.project_id "
                "WHERE m.user_id = ? GROUP BY p.project_id, m.role ORDER BY p.updated_at DESC",
                (identity.user.user_id,),
            ).fetchall()
            return [SharedProjectSummary(
                project_id=row["project_id"], name=row["name"], role=row["role"],
                revision=row["revision"], member_count=row["member_count"],
                image_count=row["image_count"],
                created_at=row["created_at"], updated_at=row["updated_at"],
            ) for row in rows]

    @staticmethod
    def _image(row: sqlite3.Row) -> SharedImage:
        return SharedImage(
            image_id=row["image_id"], filename=row["filename"],
            source_sha256=row["source_sha256"], source_size_bytes=row["source_size_bytes"],
            original_available=bool(row["original_upload_id"]),
            recipe=ExportRecipe.model_validate_json(row["recipe"]), rating=row["rating"],
            flag=row["flag"], comment=row["comment"], revision=row["revision"],
            updated_by=_user(row), updated_at=row["updated_at"],
        )

    @staticmethod
    def _image_row(
        connection: sqlite3.Connection, project_id: str, image_id: str,
    ) -> sqlite3.Row | None:
        return connection.execute(
            "SELECT i.*, u.user_id, u.username, u.display_name, u.is_admin "
            "FROM shared_images i JOIN users u ON u.user_id = i.updated_by "
            "WHERE i.project_id = ? AND i.image_id = ?", (project_id, image_id),
        ).fetchone()

    def project(self, token: str, project_id: str) -> SharedProjectDetail:
        with self._transaction() as connection:
            identity = self._authenticate(connection, token)
            row = self._access(connection, identity.user.user_id, project_id)
            members = connection.execute(
                "SELECT m.user_id, m.role, m.joined_at, u.username, u.display_name "
                "FROM project_members m JOIN users u ON u.user_id = m.user_id "
                "WHERE m.project_id = ? ORDER BY m.joined_at, u.username", (project_id,),
            ).fetchall()
            images = connection.execute(
                "SELECT i.*, u.user_id, u.username, u.display_name, u.is_admin "
                "FROM shared_images i JOIN users u ON u.user_id = i.updated_by "
                "WHERE i.project_id = ? ORDER BY i.filename, i.image_id", (project_id,),
            ).fetchall()
            return SharedProjectDetail(
                project_id=row["project_id"], name=row["name"], role=row["role"],
                revision=row["revision"], member_count=len(members), image_count=len(images),
                created_at=row["created_at"], updated_at=row["updated_at"],
                members=[ProjectMember(**dict(member)) for member in members],
                images=[self._image(image) for image in images],
            )

    def add_member(
        self, token: str, project_id: str, request: MemberRequest,
    ) -> SharedProjectDetail:
        username = _username(request.username)
        with self._transaction(write=True) as connection:
            identity = self._authenticate(connection, token)
            project = self._access(connection, identity.user.user_id, project_id)
            if project["role"] != "owner":
                raise CollaborationPermissionError("Only the project owner can manage members.")
            user = connection.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            if user is None:
                raise CollaborationNotFoundError("No account has this username. Ask an administrator to create it.")
            if connection.execute(
                "SELECT 1 FROM project_members WHERE project_id = ? AND user_id = ?",
                (project_id, user["user_id"]),
            ).fetchone():
                raise CollaborationConflictError("This user is already a project member.")
            connection.execute(
                "INSERT INTO project_members VALUES (?, ?, ?, ?)",
                (project_id, user["user_id"], request.role, self._now().isoformat()),
            )
            self._touch(connection, project_id, "member.added", identity.user.user_id, {
                "user_id": user["user_id"], "role": request.role,
            })
        return self.project(token, project_id)

    def _require_owner(
        self, connection: sqlite3.Connection, token: str, project_id: str,
    ) -> tuple[sqlite3.Row, CollaborationIdentity]:
        identity = self._authenticate(connection, token)
        project = self._access(connection, identity.user.user_id, project_id)
        if project["role"] != "owner":
            raise CollaborationPermissionError("Only the project owner can manage members.")
        return project, identity

    def _touch(
        self, connection: sqlite3.Connection, project_id: str, event_type: str,
        actor_id: str, payload: dict[str, Any],
    ) -> int:
        now = self._now().isoformat()
        row = connection.execute(
            "UPDATE shared_projects SET revision = revision + 1, updated_at = ? "
            "WHERE project_id = ? RETURNING revision", (now, project_id),
        ).fetchone()
        if row is None:
            raise CollaborationNotFoundError("Shared project not found.")
        connection.execute(
            "INSERT INTO project_events VALUES (?, ?, ?, ?, ?, ?)",
            (project_id, row["revision"], event_type, actor_id,
             json.dumps(payload, ensure_ascii=False, separators=(",", ":")), now),
        )
        return row["revision"]

    @staticmethod
    def _event(row: sqlite3.Row) -> ProjectEvent:
        payload = json.loads(row["payload"])
        image_data = payload.pop("image", None) if row["event_type"] in {
            "image.updated", "original.uploaded",
        } else None
        return ProjectEvent(
            revision=row["revision"], event_type=row["event_type"], actor=_user(row),
            created_at=row["created_at"], payload=payload,
            image=SharedImage.model_validate(image_data) if image_data else None,
        )

    def update_member(
        self, token: str, project_id: str, user_id: str, request: MemberUpdateRequest,
    ) -> SharedProjectDetail:
        with self._transaction(write=True) as connection:
            project, identity = self._require_owner(connection, token, project_id)
            if user_id == project["owner_id"] or not _ID.fullmatch(user_id):
                raise CollaborationConflictError("The project owner's membership cannot be changed.")
            result = connection.execute(
                "UPDATE project_members SET role = ? WHERE project_id = ? AND user_id = ?",
                (request.role, project_id, user_id),
            )
            if not result.rowcount:
                raise CollaborationNotFoundError("Project member not found.")
            self._touch(connection, project_id, "member.updated", identity.user.user_id, {
                "user_id": user_id, "role": request.role,
            })
        return self.project(token, project_id)

    def remove_member(self, token: str, project_id: str, user_id: str) -> SharedProjectDetail:
        with self._transaction(write=True) as connection:
            project, identity = self._require_owner(connection, token, project_id)
            if user_id == project["owner_id"] or not _ID.fullmatch(user_id):
                raise CollaborationConflictError("The project owner cannot be removed.")
            result = connection.execute(
                "DELETE FROM project_members WHERE project_id = ? AND user_id = ?",
                (project_id, user_id),
            )
            if not result.rowcount:
                raise CollaborationNotFoundError("Project member not found.")
            self._touch(connection, project_id, "member.removed", identity.user.user_id, {
                "user_id": user_id,
            })
        return self.project(token, project_id)

    def authorize_project(self, token: str, project_id: str) -> CollaborationIdentity:
        with self._transaction() as connection:
            identity = self._authenticate(connection, token)
            self._access(connection, identity.user.user_id, project_id)
            return identity

    def _access_images(
        self, connection: sqlite3.Connection, token: str, project_id: str, *, write: bool,
    ) -> tuple[sqlite3.Row, CollaborationIdentity]:
        identity = self._authenticate(connection, token)
        project = self._access(connection, identity.user.user_id, project_id)
        if write and project["role"] not in {"owner", "editor"}:
            raise CollaborationPermissionError("Read-only members cannot change shared photos.")
        return project, identity

    def _validate_recipe(self, recipe: ExportRecipe) -> ExportRecipe:
        preset = resolve_preset(
            recipe.preset, recipe.strength_overrides,
            adjustments=recipe.adjustments, face_edits=recipe.face_edits,
        )
        if preset.adjustments.lut and preset.adjustments.lut.strength > 0:
            if self.lut_library is None:
                raise ValueError("Shared LUT validation is not configured on this server.")
            self.lut_library.get(preset.adjustments.lut.asset_id)
        return recipe.model_copy(update={
            "preset": preset.name, "strength_overrides": preset.strengths.model_dump(),
            "adjustments": preset.adjustments, "face_edits": preset.face_edits,
        })

    def original_status(self) -> OriginalStorageStatus:
        return OriginalStorageStatus(
            enabled=self.original_store is not None,
            max_original_bytes=self.max_original_bytes if self.original_store else 0,
        )

    def authorize_original_upload(self, token: str, project_id: str, image_id: str) -> None:
        if self.original_store is None:
            raise ValueError("Original object storage is not configured.")
        with self._transaction() as connection:
            self._access_images(connection, token, project_id, write=True)

    @staticmethod
    def _upload_row(
        connection: sqlite3.Connection, project_id: str, image_id: str,
    ) -> sqlite3.Row | None:
        return connection.execute(
            "SELECT * FROM original_uploads WHERE project_id = ? AND image_id = ?",
            (project_id, image_id),
        ).fetchone()

    def upload_original(
        self, token: str, project_id: str, image_id: str, filename: str, stream: BinaryIO,
        *, match_existing: bool = False,
    ) -> tuple[OriginalUploadReceipt, ProjectEvent | None]:
        filename = _filename(filename)
        if self.original_store is None:
            raise OriginalStorageError("Original object storage is not configured.")
        if not _ID.fullmatch(image_id):
            raise CollaborationNotFoundError("Shared photo not found.")
        with self._transaction() as connection:
            _, identity = self._access_images(connection, token, project_id, write=True)
            pending = self._upload_row(connection, project_id, image_id)
            if (
                pending is not None and pending["bound_at"] is None
                and pending["uploaded_by"] != identity.user.user_id
            ):
                raise CollaborationConflictError("Another editor has already uploaded this original.")

        upload_id = uuid4().hex
        key = f"originals/{project_id}/{image_id}/{upload_id}"
        stored = self.original_store.put(key, stream, max_bytes=self.max_original_bytes)
        try:
            with self._transaction(write=True) as connection:
                _, identity = self._access_images(connection, token, project_id, write=True)
                current = self._image_row(connection, project_id, image_id)
                pending = self._upload_row(connection, project_id, image_id)
                if match_existing and current is None and pending is None:
                    matches = connection.execute(
                        "SELECT image_id FROM shared_images WHERE project_id = ? "
                        "AND source_sha256 = ? AND source_size_bytes = ? LIMIT 2",
                        (project_id, stored.sha256, stored.size),
                    ).fetchall()
                    if len(matches) > 1:
                        raise CollaborationConflictError(
                            "More than one shared photo matches these original bytes.",
                        )
                    if matches:
                        image_id = matches[0]["image_id"]
                        current = self._image_row(connection, project_id, image_id)
                        pending = self._upload_row(connection, project_id, image_id)
                expected = current if current is not None else pending
                if expected is not None and (
                    expected["source_sha256"] != stored.sha256
                    or expected["source_size_bytes"] != stored.size
                ):
                    raise CollaborationConflictError(
                        "Uploaded original bytes do not match this photo's verified identity.",
                    )
                event = None
                duplicate = pending is not None
                if pending is not None:
                    if pending["uploaded_by"] != identity.user.user_id and not current:
                        raise CollaborationConflictError("Another editor has already uploaded this original.")
                    receipt = OriginalUploadReceipt(
                        upload_id=pending["upload_id"], image_id=image_id,
                        filename=pending["filename"], source_sha256=pending["source_sha256"],
                        source_size_bytes=pending["source_size_bytes"],
                        original_available=bool(current and current["original_upload_id"]),
                    )
                else:
                    now = self._now().isoformat()
                    connection.execute(
                        "INSERT INTO original_uploads VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (upload_id, project_id, image_id, identity.user.user_id, filename,
                         stored.sha256, stored.size, key, now, now if current is not None else None),
                    )
                    if current is not None:
                        connection.execute(
                            "UPDATE shared_images SET original_upload_id = ? "
                            "WHERE project_id = ? AND image_id = ?",
                            (upload_id, project_id, image_id),
                        )
                        updated = self._image(self._image_row(connection, project_id, image_id))
                        revision = self._touch(
                            connection, project_id, "original.uploaded", identity.user.user_id,
                            {"image": updated.model_dump(mode="json")},
                        )
                        row = connection.execute(
                            "SELECT e.*, u.user_id, u.username, u.display_name, u.is_admin "
                            "FROM project_events e JOIN users u ON u.user_id = e.actor_id "
                            "WHERE e.project_id = ? AND e.revision = ?", (project_id, revision),
                        ).fetchone()
                        event = self._event(row)
                    receipt = OriginalUploadReceipt(
                        upload_id=upload_id, image_id=image_id, filename=filename,
                        source_sha256=stored.sha256, source_size_bytes=stored.size,
                        original_available=current is not None,
                    )
            if duplicate:
                self.original_store.delete(key)
            return receipt, event
        except Exception:
            self.original_store.delete(key)
            raise

    def _bind_original(
        self, connection: sqlite3.Connection, identity: CollaborationIdentity,
        project_id: str, image_id: str, request: SharedImageUpdate,
        current: sqlite3.Row | None,
    ) -> str | None:
        if self.original_store is None:
            if request.original_upload_id:
                raise ValueError("Original object storage is not configured.")
            return current["original_upload_id"] if current is not None else None
        if current is not None and not request.original_upload_id:
            return current["original_upload_id"]
        if not request.original_upload_id:
            raise ValueError("Upload and verify the original bytes before creating a shared photo.")
        uploaded = connection.execute(
            "SELECT * FROM original_uploads WHERE upload_id = ? AND project_id = ? "
            "AND image_id = ? AND uploaded_by = ?",
            (request.original_upload_id, project_id, image_id, identity.user.user_id),
        ).fetchone()
        if uploaded is None or uploaded["source_sha256"] != request.source_sha256 or (
            uploaded["source_size_bytes"] != request.source_size_bytes
        ):
            raise ValueError("A matching verified original upload is required for this photo.")
        if current is not None and current["original_upload_id"] not in {
            None, request.original_upload_id,
        }:
            raise CollaborationConflictError("A bound original cannot be replaced under the same photo ID.")
        connection.execute(
            "UPDATE original_uploads SET bound_at = COALESCE(bound_at, ?) WHERE upload_id = ?",
            (self._now().isoformat(), request.original_upload_id),
        )
        return request.original_upload_id

    def download_original(self, token: str, project_id: str, image_id: str) -> OriginalDownload:
        if self.original_store is None:
            raise CollaborationNotFoundError("Original bytes are not available for this photo.")
        with self._transaction() as connection:
            identity = self._authenticate(connection, token)
            self._access(connection, identity.user.user_id, project_id)
            row = connection.execute(
                "SELECT i.filename, i.source_sha256, i.source_size_bytes, u.storage_key "
                "FROM shared_images i JOIN original_uploads u ON u.upload_id = i.original_upload_id "
                "WHERE i.project_id = ? AND i.image_id = ?",
                (project_id, image_id),
            ).fetchone()
            if row is None:
                raise CollaborationNotFoundError("Original bytes are not available for this photo.")
        try:
            stream = self.original_store.get(row["storage_key"])
        except OSError as exc:
            raise OriginalStorageError("The bound original object is unavailable.") from exc
        return OriginalDownload(
            filename=row["filename"], size=row["source_size_bytes"],
            sha256=row["source_sha256"], stream=stream,
        )

    def save_image(
        self, token: str, project_id: str, image_id: str, request: SharedImageUpdate,
    ) -> ProjectEvent:
        if not _ID.fullmatch(image_id):
            raise CollaborationNotFoundError("Shared photo not found.")
        filename = _filename(request.filename)
        with self._transaction(write=True) as connection:
            project, identity = self._access_images(connection, token, project_id, write=True)
            recipe = self._validate_recipe(request.recipe)
            current = self._image_row(connection, project_id, image_id)
            if current is not None and current["revision"] != request.base_revision:
                raise ImageConflictError(self._image(current), project["revision"])
            if current is None:
                if request.base_revision != 0:
                    raise CollaborationConflictError(
                        "This photo is not on the server. Refresh before creating it again.",
                    )
                count = connection.execute(
                    "SELECT COUNT(*) FROM shared_images WHERE project_id = ?", (project_id,),
                ).fetchone()[0]
                if count >= 2000:
                    raise ValueError("A shared project supports at most 2,000 photos.")
            if current is not None and (
                current["source_sha256"] != request.source_sha256
                or current["source_size_bytes"] != request.source_size_bytes
            ):
                raise CollaborationConflictError(
                    "An image ID stays bound to its original bytes. Add changed bytes as a new photo.",
                )
            original_upload_id = self._bind_original(
                connection, identity, project_id, image_id, request, current,
            )
            revision = current["revision"] + 1 if current is not None else 1
            now = self._now().isoformat()
            image = SharedImage(
                image_id=image_id, filename=filename, source_sha256=request.source_sha256,
                source_size_bytes=request.source_size_bytes, recipe=recipe,
                original_available=bool(original_upload_id),
                rating=request.rating, flag=request.flag, comment=request.comment.strip(),
                revision=revision, updated_by=identity.user, updated_at=now,
            )
            values = (
                filename, request.source_sha256, request.source_size_bytes,
                recipe.model_dump_json(), request.rating, request.flag, image.comment,
                revision, identity.user.user_id, now, original_upload_id,
            )
            if current is None:
                connection.execute(
                    "INSERT INTO shared_images ("
                    "project_id, image_id, filename, source_sha256, source_size_bytes, "
                    "recipe, rating, flag, comment, revision, updated_by, updated_at, "
                    "original_upload_id"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (project_id, image_id, *values),
                )
            else:
                result = connection.execute(
                    "UPDATE shared_images SET filename = ?, source_sha256 = ?, source_size_bytes = ?, "
                    "recipe = ?, rating = ?, flag = ?, comment = ?, revision = ?, updated_by = ?, "
                    "updated_at = ?, original_upload_id = ? "
                    "WHERE project_id = ? AND image_id = ? AND revision = ?",
                    (*values, project_id, image_id, request.base_revision),
                )
                if result.rowcount != 1:
                    raise CollaborationConflictError("The photo changed while saving. Refresh and retry.")
            revision = self._touch(
                connection, project_id, "image.updated", identity.user.user_id,
                {"image": image.model_dump(mode="json")},
            )
            row = connection.execute(
                "SELECT e.*, u.user_id, u.username, u.display_name, u.is_admin "
                "FROM project_events e JOIN users u ON u.user_id = e.actor_id "
                "WHERE e.project_id = ? AND e.revision = ?", (project_id, revision),
            ).fetchone()
            return self._event(row)

    def events(self, token: str, project_id: str, *, after: int = 0, limit: int = 100) -> ProjectEventPage:
        if after < 0 or not 1 <= limit <= 500:
            raise ValueError("Event offsets must be non-negative and the page size must be 1–500.")
        with self._transaction() as connection:
            identity = self._authenticate(connection, token)
            project = self._access(connection, identity.user.user_id, project_id)
            rows = connection.execute(
                "SELECT e.*, u.user_id, u.username, u.display_name, u.is_admin "
                "FROM project_events e JOIN users u ON u.user_id = e.actor_id "
                "WHERE e.project_id = ? AND e.revision > ? ORDER BY e.revision LIMIT ?",
                (project_id, after, limit + 1),
            ).fetchall()
            return ProjectEventPage(
                events=[self._event(row) for row in rows[:limit]],
                revision=project["revision"], has_more=len(rows) > limit,
            )
