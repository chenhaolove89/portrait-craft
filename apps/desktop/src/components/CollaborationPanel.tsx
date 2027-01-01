import { tr } from "../i18n";
import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle, Check, Cloud, Download, FolderInput, LogIn, LogOut, RefreshCw,
  Save, Upload, UserPlus, Users,
} from "lucide-react";
import type { SharedWorkspaceController } from "../services/useSharedWorkspace";
import type { ProjectRole } from "../types/collaboration";
import "../styles/collaboration.css";

const EMPTY_ACCOUNT = { username: "", display_name: "", password: "" };
const ROLE_NAMES: Record<ProjectRole, string> = { get owner() { return tr("collaborationPanel.owner"); }, get editor() { return tr("collaborationPanel.editor"); }, get viewer() { return tr("collaborationPanel.readOnly"); } };
const CONNECTION_NAMES = {
  get connecting() { return tr("collaborationPanel.connecting"); }, get online() { return tr("collaborationPanel.live"); }, get reconnecting() { return tr("collaborationPanel.reconnecting"); }, get offline() { return tr("collaborationPanel.disconnected"); },
};

function normalizeServerInput(raw: string): string {
  return raw.trim().replace(/\/+$/, "");
}

export function CollaborationPanel({ workspace }: { workspace: SharedWorkspaceController }) {
  const [serverInput, setServerInput] = useState(workspace.serverUrl);
  const [account, setAccount] = useState(EMPTY_ACCOUNT);
  const [collaborator, setCollaborator] = useState(EMPTY_ACCOUNT);
  const [projectName, setProjectName] = useState(tr("collaborationPanel.jointRetouchProject"));
  const [selectedId, setSelectedId] = useState("");
  const [inviteName, setInviteName] = useState("");
  const [inviteRole, setInviteRole] = useState<"editor" | "viewer">("editor");
  const [confirmOverwrite, setConfirmOverwrite] = useState<{ imageId: string; revision: number } | null>(null);
  const [confirmRemoveMemberId, setConfirmRemoveMemberId] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const disabled = !!workspace.busy;
  const active = workspace.project;
  const canEdit = active?.role === "owner" || active?.role === "editor";

  useEffect(() => {
    setServerInput(workspace.serverUrl);
  }, [workspace.serverUrl]);

  useEffect(() => {
    setConfirmOverwrite(null);
    setConfirmRemoveMemberId(null);
  }, [active?.project_id, workspace.session?.token]);

  const signIn = (bootstrap: boolean) => {
    const canBootstrap = Boolean(workspace.status?.needs_bootstrap);
    const canLogin = Boolean(workspace.status?.enabled);
    if (bootstrap ? !canBootstrap : !canLogin) return;
    if (!account.username.trim() || account.password.length < 12 || disabled) return;
    workspace.login({
      username: account.username.trim(),
      display_name: account.display_name.trim() || account.username.trim(),
      password: account.password,
    }, bootstrap);
    setAccount((current) => ({ ...current, password: "" }));
  };

  return <details className="collaboration-panel">
    <summary>
      <Users size={14} /> {tr("collaborationPanel.collaboration")}
      {workspace.pending.length > 0 && <strong className="collaboration-count">{workspace.pending.length}</strong>}
      <span>{workspace.session ? workspace.session.user.display_name : tr("collaborationPanel.signedOut")}</span>
    </summary>

    <label className="collaboration-field">{tr("collaborationPanel.collaborationServer")}
      <input value={serverInput} spellCheck={false} disabled={disabled}
        placeholder="http://127.0.0.1:8765"
        onChange={(event) => setServerInput(event.target.value)}
        onBlur={() => {
          if (normalizeServerInput(serverInput) !== normalizeServerInput(workspace.serverUrl)) {
            workspace.changeServer(serverInput);
          }
        }}
        onKeyDown={(event) => {
          if (
            event.key === "Enter" &&
            normalizeServerInput(serverInput) !== normalizeServerInput(workspace.serverUrl)
          ) {
            workspace.changeServer(serverInput);
          }
        }} />
    </label>

    {!workspace.session && <div className="collaboration-login">
      <label className="collaboration-field">{tr("collaborationPanel.account")}
        <input aria-label={tr("collaborationPanel.collaborationAccount")} autoComplete="username" value={account.username} maxLength={32}
          disabled={disabled} onChange={(event) => setAccount({ ...account, username: event.target.value })} />
      </label>
      {workspace.status?.needs_bootstrap && <label className="collaboration-field">{tr("collaborationPanel.adminDisplayName")}
        <input aria-label={tr("collaborationPanel.adminDisplayName")} value={account.display_name} maxLength={80} disabled={disabled}
          onChange={(event) => setAccount({ ...account, display_name: event.target.value })} />
      </label>}
      <label className="collaboration-field">{tr("collaborationPanel.password")}
        <input aria-label={tr("collaborationPanel.collaborationPassword")} type="password" autoComplete="current-password" value={account.password}
          maxLength={128} disabled={disabled} placeholder={tr("collaborationPanel.atLeast12Characters")}
          onChange={(event) => setAccount({ ...account, password: event.target.value })}
          onKeyDown={(event) => {
            if (event.key === "Enter") signIn(Boolean(workspace.status?.needs_bootstrap));
          }} />
      </label>
      <button type="button" className="btn btn-secondary collaboration-main-action"
        disabled={disabled || !account.username.trim() || account.password.length < 12 || !workspace.status?.enabled}
        onClick={() => signIn(false)}>
        <LogIn size={13} />{workspace.busy === "login" ? tr("collaborationPanel.signingIn") : tr("collaborationPanel.signIn")}
      </button>
      {workspace.status?.needs_bootstrap && <button type="button" className="btn btn-accent collaboration-main-action"
        disabled={disabled || !account.username.trim() || account.password.length < 12}
        onClick={() => signIn(true)}><UserPlus size={13} />{tr("collaborationPanel.setUpFirstAdmin")}</button>}
      {workspace.status && !workspace.status.enabled && <p className="collaboration-help">
        {tr("collaborationPanel.collaborationIsOffStartTheEngine")}
      </p>}
      {workspace.status?.needs_bootstrap && <p className="collaboration-help">
        {tr("collaborationPanel.setUpTheFirstAdminOn")}
      </p>}
    </div>}

    {workspace.session && <>
      <div className="collaboration-account">
        <span><Cloud size={13} />{workspace.session.user.display_name}</span>
        <button type="button" className="collaboration-logout" disabled={disabled}
          onClick={workspace.logout}><LogOut size={12} />{tr("collaborationPanel.signOut")}</button>
      </div>

      {workspace.session.user.is_admin && <details className="collaboration-subsection">
        <summary><UserPlus size={12} />{tr("collaborationPanel.createCollaborator")}</summary>
        <label className="collaboration-field">{tr("collaborationPanel.username")}
          <input aria-label={tr("collaborationPanel.newCollaboratorAccount")} value={collaborator.username} maxLength={32} disabled={disabled}
            onChange={(event) => setCollaborator({ ...collaborator, username: event.target.value })} />
        </label>
        <label className="collaboration-field">{tr("collaborationPanel.displayName")}
          <input aria-label={tr("collaborationPanel.collaboratorName")} value={collaborator.display_name} maxLength={80} disabled={disabled}
            onChange={(event) => setCollaborator({ ...collaborator, display_name: event.target.value })} />
        </label>
        <label className="collaboration-field">{tr("collaborationPanel.initialPassword")}
          <input aria-label={tr("collaborationPanel.newCollaboratorPassword")} type="password" autoComplete="new-password" value={collaborator.password}
            maxLength={128} disabled={disabled}
            onChange={(event) => setCollaborator({ ...collaborator, password: event.target.value })} />
        </label>
        <button type="button" className="btn btn-secondary collaboration-main-action"
          disabled={disabled || collaborator.username.trim().length < 3 || !collaborator.display_name.trim() || collaborator.password.length < 12}
          onClick={() => {
            workspace.createUser({
              username: collaborator.username.trim(), display_name: collaborator.display_name.trim(),
              password: collaborator.password,
            });
            setCollaborator((current) => ({ ...current, password: "" }));
          }}><UserPlus size={12} />{tr("collaborationPanel.createAccount")}</button>
      </details>}

      <div className="collaboration-project-create">
        <label className="collaboration-field">{tr("collaborationPanel.newSharedProject")}
          <input aria-label={tr("collaborationPanel.sharedProjectName")} value={projectName} maxLength={120} disabled={disabled}
            onChange={(event) => setProjectName(event.target.value)} />
        </label>
        <button type="button" className="btn btn-secondary" disabled={disabled || !projectName.trim()}
          onClick={() => workspace.createProject(projectName.trim())}>{tr("collaborationPanel.create")}</button>
      </div>
      {workspace.projects.length > 0 && <select aria-label={tr("collaborationPanel.sharedProjects")} className="collaboration-project-select"
        value={active?.project_id ?? (workspace.busy === "open" ? selectedId : "")} disabled={disabled}
        onChange={(event) => {
          setSelectedId(event.target.value);
          if (event.target.value) workspace.openProject(event.target.value);
        }}>
        <option value="">{tr("collaborationPanel.chooseASharedProject")}</option>
        {workspace.projects.map((project) => <option value={project.project_id} key={project.project_id}>
          {project.name} · {project.image_count} {tr("collaborationPanel.photos")} {ROLE_NAMES[project.role]}
        </option>)}
      </select>}
    </>}

    {active && <div className="collaboration-workspace">
      <div className="collaboration-project-heading">
        <div><strong>{active.name}</strong><span>{ROLE_NAMES[active.role]} · {active.member_count} {tr("collaborationPanel.members")}</span></div>
        <span className={`collaboration-connection ${workspace.connection}`}>
          <i />{CONNECTION_NAMES[workspace.connection]}
        </span>
      </div>
      <div className="collaboration-sync-actions">
        <input ref={fileInput} type="file" multiple hidden aria-label={tr("collaborationPanel.chooseOriginalsToShare")}
          accept=".jpg,.jpeg,.png,.tif,.tiff,.webp,.heic,.heif,.dng,.cr2,.cr3,.nef,.arw,.orf,.rw2,.raf"
          onChange={(event) => {
            const files = Array.from(event.target.files ?? []);
            event.target.value = "";
            if (files.length) workspace.importOriginals(files);
          }} />
        {workspace.originalStorage?.enabled
          ? <button type="button" className="btn btn-secondary" disabled={disabled || !canEdit}
            onClick={() => fileInput.current?.click()}><Upload size={13} />
            {workspace.busy === "import" ? tr("collaborationPanel.uploading") : tr("collaborationPanel.chooseAndUploadOriginals")}</button>
          : <button type="button" className="btn btn-secondary" disabled={disabled || !canEdit}
            onClick={workspace.importImages}><FolderInput size={13} />
            {workspace.busy === "import" ? tr("collaborationPanel.importing") : tr("collaborationPanel.importLocalPhotos")}</button>}
        <button type="button" className="btn btn-accent" disabled={disabled || !canEdit || !workspace.currentImage?.localPath}
          onClick={() => workspace.saveImage()}><Save size={13} />
          {workspace.busy === "save" ? tr("collaborationPanel.saving") : tr("collaborationPanel.saveCurrentPhoto")}</button>
        <button type="button" className="btn btn-secondary" disabled={disabled}
          onClick={workspace.matchOriginals}><RefreshCw size={13} />{tr("collaborationPanel.matchLibraryOriginals")}</button>
      </div>
      <p className="collaboration-help">
        {tr("collaborationPanel.matched")} {workspace.matchedCount}/{active.images.length} {tr("collaborationPanel.localOriginals")} {workspace.originalStorage?.enabled
          ? tr("collaborationPanel.uploadOriginalsBeforeSavingNewRecipes", { value: (workspace.originalStorage.max_original_bytes / 1024 / 1024).toFixed(0) })
          : tr("collaborationPanel.onlySettingsStrokesRatingsAndComments")}
      </p>

      {workspace.pending.length > 0 && <div className="collaboration-pending" role="region" aria-label={tr("collaborationPanel.pendingChanges")}>
        <strong><AlertTriangle size={13} />{workspace.pending.length} {tr("collaborationPanel.pendingUpdates")}</strong>
        {workspace.pending.map(({ image, reason }) => {
          const localPath = workspace.images[image.image_id]?.localPath;
          return <div className="collaboration-pending-item" key={image.image_id}>
            <div><strong>{image.filename}</strong>
              <span>{tr("collaborationPanel.serverVersion")} {image.revision} {tr("collaborationPanel.message")} {image.updated_by.display_name}</span>
              <p>{reason === "missing_original"
                ? image.original_available
                  ? tr("collaborationPanel.originalOnServerNoMatchingLocal")
                  : tr("collaborationPanel.noLocalSha256MatchAn")
                : tr("collaborationPanel.unsavedEditsConflictNoAutomaticOverwrite")}</p>
            </div>
            <div className="collaboration-pending-actions">
              {reason === "missing_original"
                ? <>
                  {image.original_available && <button type="button" className="btn btn-secondary"
                    disabled={disabled} onClick={() => workspace.downloadOriginal(image.image_id)}>
                    <Download size={12} />{workspace.busy === "download" ? tr("collaborationPanel.downloading") : tr("collaborationPanel.downloadOriginal")}</button>}
                  <button type="button" className="btn btn-secondary" disabled={disabled}
                    onClick={workspace.matchOriginals}>{tr("collaborationPanel.rematch")}</button>
                </>
                : <button type="button" className="btn btn-secondary" disabled={disabled || !localPath}
                  onClick={() => {
                    if (confirmOverwrite?.imageId === image.image_id) setConfirmOverwrite(null);
                    workspace.acceptPending(image.image_id);
                  }}><Check size={12} />{tr("collaborationPanel.acceptChanges")}</button>}
              {reason === "local_changes" && canEdit && (
                confirmOverwrite?.imageId === image.image_id && confirmOverwrite.revision === image.revision ? (
                  <>
                    <button
                      type="button"
                      className="collaboration-overwrite"
                      disabled={disabled || !localPath}
                      onClick={() => {
                        setConfirmOverwrite(null);
                        workspace.saveImage(image.image_id, true, image.revision);
                      }}
                    >
                      {tr("collaborationPanel.confirmReplace", { version: image.revision })}
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary"
                      disabled={disabled}
                      onClick={() => setConfirmOverwrite(null)}
                    >
                      {tr("aiModelCenterDialog.cancel")}
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    className="collaboration-overwrite"
                    disabled={disabled || !localPath}
                    title={tr("collaborationPanel.keepLocalEditsAndOverwriteServer", { filename: image.filename, revision: image.revision })}
                    onClick={() => setConfirmOverwrite({ imageId: image.image_id, revision: image.revision })}
                  >
                    {tr("collaborationPanel.overwriteWithLocal")}
                  </button>
                )
              )}
            </div>
          </div>;
        })}
      </div>}

      <details className="collaboration-subsection collaboration-members">
        <summary><Users size={12} />{tr("collaborationPanel.projectMembers")} <span>{active.member_count}</span></summary>
        {active.members.map((member) => <div className="collaboration-member" key={member.user_id}>
          <div><strong>{member.display_name}</strong><span>{member.username}</span></div>
          <select aria-label={tr("collaborationPanel.roleOf", { display_name: member.display_name })} value={member.role}
            disabled={disabled || active.role !== "owner" || member.role === "owner"}
            onChange={(event) => workspace.changeMember(member.user_id, event.target.value as ProjectRole)}>
            {member.role === "owner" && <option value="owner">{tr("collaborationPanel.owner")}</option>}
            <option value="editor">{tr("collaborationPanel.editor")}</option><option value="viewer">{tr("collaborationPanel.readOnly")}</option>
          </select>
          {active.role === "owner" && member.role !== "owner" && (
            confirmRemoveMemberId === member.user_id ? (
              <span className="collaboration-member-confirm">
                <button
                  type="button"
                  className="collaboration-remove"
                  disabled={disabled}
                  onClick={() => {
                    setConfirmRemoveMemberId(null);
                    workspace.removeMember(member.user_id);
                  }}
                >
                  {tr("collaborationPanel.confirmRemoval")}
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={disabled}
                  onClick={() => setConfirmRemoveMemberId(null)}
                >
                  {tr("aiModelCenterDialog.cancel")}
                </button>
              </span>
            ) : (
              <button
                type="button"
                className="collaboration-remove"
                disabled={disabled}
                title={tr("collaborationPanel.removeAndRevokeAccessToThis", { display_name: member.display_name })}
                onClick={() => setConfirmRemoveMemberId(member.user_id)}
              >
                {tr("collaborationPanel.remove")}
              </button>
            )
          )}
        </div>)}
        {active.role === "owner" && <div className="collaboration-invite">
          <input aria-label={tr("collaborationPanel.accountToInvite")} placeholder={tr("collaborationPanel.existingUsername")} value={inviteName} disabled={disabled}
            onChange={(event) => setInviteName(event.target.value)} />
          <select aria-label={tr("collaborationPanel.invitedRole")} value={inviteRole} disabled={disabled}
            onChange={(event) => setInviteRole(event.target.value as "editor" | "viewer")}>
            <option value="editor">{tr("collaborationPanel.editor")}</option><option value="viewer">{tr("collaborationPanel.readOnly")}</option>
          </select>
          <button type="button" className="btn btn-secondary" disabled={disabled || inviteName.trim().length < 3}
            onClick={() => { workspace.addMember(inviteName.trim(), inviteRole); setInviteName(""); }}>{tr("collaborationPanel.invite")}</button>
        </div>}
      </details>
    </div>}

    {workspace.error && <p className="collaboration-error" role="alert">{workspace.error}</p>}
    {workspace.notice && <p className="collaboration-notice" role="status"><Check size={13} />{workspace.notice}</p>}
    <p className="collaboration-help collaboration-boundary">
      {tr("collaborationPanel.sessionStaysInThisTabRemote")}
    </p>
  </details>;
}
