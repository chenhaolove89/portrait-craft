import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle, Check, Cloud, Download, FolderInput, LogIn, LogOut, RefreshCw,
  Save, Upload, UserPlus, Users,
} from "lucide-react";
import type { SharedWorkspaceController } from "../services/useSharedWorkspace";
import type { ProjectRole } from "../types/collaboration";
import "../styles/collaboration.css";

const EMPTY_ACCOUNT = { username: "", display_name: "", password: "" };
const ROLE_NAMES: Record<ProjectRole, string> = { owner: "所有者", editor: "编辑者", viewer: "只读" };
const CONNECTION_NAMES = {
  connecting: "正在连接", online: "实时在线", reconnecting: "正在重连", offline: "未连接",
};

function normalizeServerInput(raw: string): string {
  return raw.trim().replace(/\/+$/, "");
}

export function CollaborationPanel({ workspace }: { workspace: SharedWorkspaceController }) {
  const [serverInput, setServerInput] = useState(workspace.serverUrl);
  const [account, setAccount] = useState(EMPTY_ACCOUNT);
  const [collaborator, setCollaborator] = useState(EMPTY_ACCOUNT);
  const [projectName, setProjectName] = useState("双人精修项目");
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
      <Users size={14} /> 多人协作
      {workspace.pending.length > 0 && <strong className="collaboration-count">{workspace.pending.length}</strong>}
      <span>{workspace.session ? workspace.session.user.display_name : "未登录"}</span>
    </summary>

    <label className="collaboration-field">协作服务地址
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
      <label className="collaboration-field">账号
        <input aria-label="协作账号" autoComplete="username" value={account.username} maxLength={32}
          disabled={disabled} onChange={(event) => setAccount({ ...account, username: event.target.value })} />
      </label>
      {workspace.status?.needs_bootstrap && <label className="collaboration-field">管理员显示名称
        <input aria-label="管理员显示名称" value={account.display_name} maxLength={80} disabled={disabled}
          onChange={(event) => setAccount({ ...account, display_name: event.target.value })} />
      </label>}
      <label className="collaboration-field">密码
        <input aria-label="协作密码" type="password" autoComplete="current-password" value={account.password}
          maxLength={128} disabled={disabled} placeholder="至少 12 个字符"
          onChange={(event) => setAccount({ ...account, password: event.target.value })}
          onKeyDown={(event) => {
            if (event.key === "Enter") signIn(Boolean(workspace.status?.needs_bootstrap));
          }} />
      </label>
      <button type="button" className="btn btn-secondary collaboration-main-action"
        disabled={disabled || !account.username.trim() || account.password.length < 12 || !workspace.status?.enabled}
        onClick={() => signIn(false)}>
        <LogIn size={13} />{workspace.busy === "login" ? "正在登录…" : "登录协作服务"}
      </button>
      {workspace.status?.needs_bootstrap && <button type="button" className="btn btn-accent collaboration-main-action"
        disabled={disabled || !account.username.trim() || account.password.length < 12}
        onClick={() => signIn(true)}><UserPlus size={13} />初始化首位管理员</button>}
      {workspace.status && !workspace.status.enabled && <p className="collaboration-help">
        协作服务未启用。启动后端时指定独立的协作数据库；本机修图仍可正常使用。
      </p>}
      {workspace.status?.needs_bootstrap && <p className="collaboration-help">
        首次初始化只能在服务所在电脑上完成，不开放自由注册。请先完成初始化，再开放反向代理。
      </p>}
    </div>}

    {workspace.session && <>
      <div className="collaboration-account">
        <span><Cloud size={13} />{workspace.session.user.display_name}</span>
        <button type="button" className="collaboration-logout" disabled={disabled}
          onClick={workspace.logout}><LogOut size={12} />退出</button>
      </div>

      {workspace.session.user.is_admin && <details className="collaboration-subsection">
        <summary><UserPlus size={12} />创建协作者账号</summary>
        <label className="collaboration-field">登录账号
          <input aria-label="新协作者账号" value={collaborator.username} maxLength={32} disabled={disabled}
            onChange={(event) => setCollaborator({ ...collaborator, username: event.target.value })} />
        </label>
        <label className="collaboration-field">显示名称
          <input aria-label="新协作者名称" value={collaborator.display_name} maxLength={80} disabled={disabled}
            onChange={(event) => setCollaborator({ ...collaborator, display_name: event.target.value })} />
        </label>
        <label className="collaboration-field">初始密码
          <input aria-label="新协作者密码" type="password" autoComplete="new-password" value={collaborator.password}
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
          }}><UserPlus size={12} />创建账号</button>
      </details>}

      <div className="collaboration-project-create">
        <label className="collaboration-field">新共享项目
          <input aria-label="共享项目名称" value={projectName} maxLength={120} disabled={disabled}
            onChange={(event) => setProjectName(event.target.value)} />
        </label>
        <button type="button" className="btn btn-secondary" disabled={disabled || !projectName.trim()}
          onClick={() => workspace.createProject(projectName.trim())}>创建</button>
      </div>
      {workspace.projects.length > 0 && <select aria-label="共享项目" className="collaboration-project-select"
        value={active?.project_id ?? (workspace.busy === "open" ? selectedId : "")} disabled={disabled}
        onChange={(event) => {
          setSelectedId(event.target.value);
          if (event.target.value) workspace.openProject(event.target.value);
        }}>
        <option value="">选择要打开的共享项目</option>
        {workspace.projects.map((project) => <option value={project.project_id} key={project.project_id}>
          {project.name} · {project.image_count} 张 · {ROLE_NAMES[project.role]}
        </option>)}
      </select>}
    </>}

    {active && <div className="collaboration-workspace">
      <div className="collaboration-project-heading">
        <div><strong>{active.name}</strong><span>{ROLE_NAMES[active.role]} · {active.member_count} 位成员</span></div>
        <span className={`collaboration-connection ${workspace.connection}`}>
          <i />{CONNECTION_NAMES[workspace.connection]}
        </span>
      </div>
      <div className="collaboration-sync-actions">
        <input ref={fileInput} type="file" multiple hidden aria-label="选择共享原图"
          accept=".jpg,.jpeg,.png,.tif,.tiff,.webp,.heic,.heif,.dng,.cr2,.cr3,.nef,.arw,.orf,.rw2,.raf"
          onChange={(event) => {
            const files = Array.from(event.target.files ?? []);
            event.target.value = "";
            if (files.length) workspace.importOriginals(files);
          }} />
        {workspace.originalStorage?.enabled
          ? <button type="button" className="btn btn-secondary" disabled={disabled || !canEdit}
            onClick={() => fileInput.current?.click()}><Upload size={13} />
            {workspace.busy === "import" ? "正在上传…" : "选择并上传原图"}</button>
          : <button type="button" className="btn btn-secondary" disabled={disabled || !canEdit}
            onClick={workspace.importImages}><FolderInput size={13} />
            {workspace.busy === "import" ? "正在导入…" : "导入本机照片"}</button>}
        <button type="button" className="btn btn-accent" disabled={disabled || !canEdit || !workspace.currentImage?.localPath}
          onClick={() => workspace.saveImage()}><Save size={13} />
          {workspace.busy === "save" ? "正在保存…" : "保存当前照片"}</button>
        <button type="button" className="btn btn-secondary" disabled={disabled}
          onClick={workspace.matchOriginals}><RefreshCw size={13} />匹配当前图库原图</button>
      </div>
      <p className="collaboration-help">
        已匹配 {workspace.matchedCount}/{active.images.length} 张本机原图。{workspace.originalStorage?.enabled
          ? `新照片先上传真实原图，再保存配方；单张上限 ${(workspace.originalStorage.max_original_bytes / 1024 / 1024).toFixed(0)} MiB。`
          : "当前只同步配方、画笔、评分和意见，不上传原图；成员须各自持有相同的原始文件。"}
      </p>

      {workspace.pending.length > 0 && <div className="collaboration-pending" role="region" aria-label="待处理协作更新">
        <strong><AlertTriangle size={13} />{workspace.pending.length} 项更新待处理</strong>
        {workspace.pending.map(({ image, reason }) => {
          const localPath = workspace.images[image.image_id]?.localPath;
          return <div className="collaboration-pending-item" key={image.image_id}>
            <div><strong>{image.filename}</strong>
              <span>服务器第 {image.revision} 版 · {image.updated_by.display_name}</span>
              <p>{reason === "missing_original"
                ? image.original_available
                  ? "服务器已保存原图；本机尚未匹配相同 SHA-256 的文件。"
                  : "未找到相同 SHA-256 的本机原图，需由持有原图的编辑者补传。"
                : "与本地未保存修改冲突，未自动覆盖。"}</p>
            </div>
            <div className="collaboration-pending-actions">
              {reason === "missing_original"
                ? <>
                  {image.original_available && <button type="button" className="btn btn-secondary"
                    disabled={disabled} onClick={() => workspace.downloadOriginal(image.image_id)}>
                    <Download size={12} />{workspace.busy === "download" ? "正在下载…" : "下载原图"}</button>}
                  <button type="button" className="btn btn-secondary" disabled={disabled}
                    onClick={workspace.matchOriginals}>重新匹配</button>
                </>
                : <button type="button" className="btn btn-secondary" disabled={disabled || !localPath}
                  onClick={() => {
                    if (confirmOverwrite?.imageId === image.image_id) setConfirmOverwrite(null);
                    workspace.acceptPending(image.image_id);
                  }}><Check size={12} />接收更新</button>}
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
                      确认覆盖第 {image.revision} 版
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary"
                      disabled={disabled}
                      onClick={() => setConfirmOverwrite(null)}
                    >
                      取消
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    className="collaboration-overwrite"
                    disabled={disabled || !localPath}
                    title={`保留本地修改并覆盖 ${image.filename} 的服务器第 ${image.revision} 版（本地与服务器历史均会保留）`}
                    onClick={() => setConfirmOverwrite({ imageId: image.image_id, revision: image.revision })}
                  >
                    保留本地并覆盖
                  </button>
                )
              )}
            </div>
          </div>;
        })}
      </div>}

      <details className="collaboration-subsection collaboration-members">
        <summary><Users size={12} />项目成员 <span>{active.member_count}</span></summary>
        {active.members.map((member) => <div className="collaboration-member" key={member.user_id}>
          <div><strong>{member.display_name}</strong><span>{member.username}</span></div>
          <select aria-label={`${member.display_name} 的项目角色`} value={member.role}
            disabled={disabled || active.role !== "owner" || member.role === "owner"}
            onChange={(event) => workspace.changeMember(member.user_id, event.target.value as ProjectRole)}>
            {member.role === "owner" && <option value="owner">所有者</option>}
            <option value="editor">编辑者</option><option value="viewer">只读</option>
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
                  确认移除
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={disabled}
                  onClick={() => setConfirmRemoveMemberId(null)}
                >
                  取消
                </button>
              </span>
            ) : (
              <button
                type="button"
                className="collaboration-remove"
                disabled={disabled}
                title={`移除成员 ${member.display_name}（共享项目访问权限会立即撤销）`}
                onClick={() => setConfirmRemoveMemberId(member.user_id)}
              >
                移除
              </button>
            )
          )}
        </div>)}
        {active.role === "owner" && <div className="collaboration-invite">
          <input aria-label="邀请成员账号" placeholder="已创建的登录账号" value={inviteName} disabled={disabled}
            onChange={(event) => setInviteName(event.target.value)} />
          <select aria-label="邀请成员角色" value={inviteRole} disabled={disabled}
            onChange={(event) => setInviteRole(event.target.value as "editor" | "viewer")}>
            <option value="editor">编辑者</option><option value="viewer">只读</option>
          </select>
          <button type="button" className="btn btn-secondary" disabled={disabled || inviteName.trim().length < 3}
            onClick={() => { workspace.addMember(inviteName.trim(), inviteRole); setInviteName(""); }}>邀请</button>
        </div>}
      </details>
    </div>}

    {workspace.error && <p className="collaboration-error" role="alert">{workspace.error}</p>}
    {workspace.notice && <p className="collaboration-notice" role="status"><Check size={13} />{workspace.notice}</p>}
    <p className="collaboration-help collaboration-boundary">
      账号会话仅保留在当前标签页。异地服务必须使用 HTTPS；当前为自托管协作，不代表已部署公有云。
    </p>
  </details>;
}
