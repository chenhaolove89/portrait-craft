package host

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/chenhaolove89/portrait-craft/native/tsnet-bridge/internal/policy"
	"tailscale.com/client/local"
	"tailscale.com/ipn"
	"tailscale.com/ipn/ipnstate"
	"tailscale.com/tsnet"
)

const (
	DefaultListenPort = 8765
	DefaultHostname   = "portrait-craft-pc"
	ControlSecretHdr  = "X-Control-Secret"
	tokenAlphabet     = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)

// PersistedHostConfig stores non-secret runtime preferences alongside the
// generated 48-char application-layer session token.
type PersistedHostConfig struct {
	AccessToken string `json:"accessToken"`
	Hostname    string `json:"hostname"`
	ControlURL  string `json:"controlUrl,omitempty"`
	ListenPort  int    `json:"listenPort"`
	AutoStart   bool   `json:"autoStart"`
}

// StartRequest configures how the embedded tsnet host starts.
type StartRequest struct {
	Hostname   string `json:"hostname,omitempty"`
	ControlURL string `json:"controlUrl,omitempty"`
	AuthKey    string `json:"authKey,omitempty"`
	ListenPort int    `json:"listenPort,omitempty"`
	AutoStart  *bool  `json:"autoStart,omitempty"`
}

// PeerSummary describes a peer visible on the tailnet for UI observability.
type PeerSummary struct {
	HostName   string   `json:"hostName"`
	DNSName    string   `json:"dnsName,omitempty"`
	IPs        []string `json:"ips"`
	Online     bool     `json:"online"`
	Active     bool     `json:"active"`
	CurAddr    string   `json:"curAddr,omitempty"`
	Relay      string   `json:"relay,omitempty"`
	RouteMode  string   `json:"routeMode"`
	OS         string   `json:"os,omitempty"`
}

// HostStatus is returned by the local control API and mirrored by Tauri Rust.
type HostStatus struct {
	Running               bool          `json:"running"`
	BackendState          string        `json:"backendState"`
	NeedsLogin            bool          `json:"needsLogin"`
	AuthURL               string        `json:"authUrl,omitempty"`
	Hostname              string        `json:"hostname"`
	DNSName               string        `json:"dnsName,omitempty"`
	TailscaleIPs          []string      `json:"tailscaleIps"`
	ListenPort            int           `json:"listenPort"`
	ControlURL            string        `json:"controlUrl,omitempty"`
	BackendAddr           string        `json:"backendAddr"`
	BackendReachable      bool          `json:"backendReachable"`
	AutoStart             bool          `json:"autoStart"`
	UsingEnvToken         bool          `json:"usingEnvToken"`
	AccessToken           string        `json:"accessToken,omitempty"`
	ActiveStreams         int64         `json:"activeStreams"`
	AuthenticatedRequests uint64        `json:"authenticatedRequests"`
	RejectedAttempts      uint64        `json:"rejectedAttempts"`
	Peers                 []PeerSummary `json:"peers"`
	LastError             string        `json:"lastError,omitempty"`
}

// UpdateBackendRequest atomically refreshes the upstream local backend host:port
// and/or ephemeral desktop admin token without tearing down the active tsnet node.
type UpdateBackendRequest struct {
	BackendAddr        string  `json:"backendAddr,omitempty"`
	UpstreamAdminToken *string `json:"upstreamAdminToken,omitempty"`
	ClearUpstreamToken bool    `json:"clearUpstreamToken,omitempty"`
}

// Options constructs a HostNode instance.
type Options struct {
	StateDir           string
	ConfigPath         string
	BackendAddr        string
	UpstreamAdminToken string
	ControlSecret      string
}

// HostNode manages the desktop embedded tsnet.Server and its local control plane.
type HostNode struct {
	stateDir      string
	configPath    string
	controlSecret string

	mu                 sync.RWMutex
	backendAddr        string
	upstreamAdminToken string
	cfg                PersistedHostConfig
	running            bool
	server             *tsnet.Server
	localClient        *local.Client
	listener           net.Listener
	httpServer         *http.Server
	gateway            *policy.MobileGateway
	cancelWatcher      context.CancelFunc
	metrics            *policy.Metrics

	backendState string
	authURL      string
	lastError    string
}

// NewHostNode loads or creates the persistent config and returns a ready HostNode.
func NewHostNode(opts Options) (*HostNode, error) {
	stateDir := strings.TrimSpace(opts.StateDir)
	if stateDir == "" {
		cfgDir, err := os.UserConfigDir()
		if err != nil {
			cfgDir = os.TempDir()
		}
		stateDir = filepath.Join(cfgDir, "PortraitCraft", "tsnet-host")
	}
	if err := os.MkdirAll(stateDir, 0o700); err != nil {
		return nil, fmt.Errorf("create tsnet host state dir: %w", err)
	}

	configPath := strings.TrimSpace(opts.ConfigPath)
	if configPath == "" {
		configPath = filepath.Join(stateDir, "portrait-tsnet-host.json")
	}

	backendAddr := strings.TrimSpace(opts.BackendAddr)
	if backendAddr == "" {
		backendAddr = resolveBackendAddrFromEnv()
	}

	upstreamTok := strings.TrimSpace(opts.UpstreamAdminToken)
	if upstreamTok == "" {
		upstreamTok = strings.TrimSpace(os.Getenv("PORTRAIT_CRAFT_UPSTREAM_ADMIN_TOKEN"))
	}

	cfg, err := LoadOrCreateConfig(configPath)
	if err != nil {
		return nil, err
	}

	return &HostNode{
		stateDir:           stateDir,
		configPath:         configPath,
		backendAddr:        backendAddr,
		upstreamAdminToken: upstreamTok,
		controlSecret:      strings.TrimSpace(opts.ControlSecret),
		cfg:                cfg,
		metrics:            &policy.Metrics{},
		backendState:       "Stopped",
	}, nil
}

func resolveBackendAddrFromEnv() string {
	raw := strings.TrimSpace(os.Getenv("PORTRAIT_CRAFT_API_URL"))
	if raw == "" {
		return "127.0.0.1:8765"
	}
	if !strings.Contains(raw, "://") {
		raw = "http://" + raw
	}
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" {
		return "127.0.0.1:8765"
	}
	return u.Host
}

// GenerateRandomToken returns a cryptographically random alphanumeric token.
func GenerateRandomToken(length int) (string, error) {
	if length < policy.MinTokenLen {
		length = 48
	}
	buf := make([]byte, length)
	if _, err := rand.Read(buf); err != nil {
		return "", err
	}
	out := make([]byte, length)
	for i, b := range buf {
		out[i] = tokenAlphabet[int(b)%len(tokenAlphabet)]
	}
	return string(out), nil
}

// ValidateControlURL checks that an optional custom Headscale/Tailscale control URL
// is either empty (official Tailscale cloud) or a valid http/https URL.
func ValidateControlURL(raw string) (string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", nil
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return "", fmt.Errorf("无效的控制面 URL (%s): %w", trimmed, err)
	}
	if u.Scheme != "https" && u.Scheme != "http" {
		return "", errors.New("控制面 URL 必须以 https:// 或 http:// 开头")
	}
	if u.Host == "" {
		return "", errors.New("控制面 URL 缺少有效主机名")
	}
	return strings.TrimRight(u.String(), "/"), nil
}

// SanitizeHostname normalizes a Tailscale node hostname to safe DNS label characters.
func SanitizeHostname(raw string) string {
	cleaned := strings.ToLower(strings.TrimSpace(raw))
	if cleaned == "" {
		return DefaultHostname
	}
	var b strings.Builder
	for i := 0; i < len(cleaned); i++ {
		c := cleaned[i]
		if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' {
			b.WriteByte(c)
		} else if c == '_' || c == ' ' || c == '.' {
			b.WriteByte('-')
		}
		if b.Len() >= 48 {
			break
		}
	}
	res := strings.Trim(b.String(), "-")
	if res == "" {
		return DefaultHostname
	}
	return res
}

// LoadOrCreateConfig reads an existing host config or initializes a fresh one.
func LoadOrCreateConfig(path string) (PersistedHostConfig, error) {
	if raw, err := os.ReadFile(path); err == nil {
		var cfg PersistedHostConfig
		if err := json.Unmarshal(raw, &cfg); err == nil && len(strings.TrimSpace(cfg.AccessToken)) >= policy.MinTokenLen {
			cfg.Hostname = SanitizeHostname(cfg.Hostname)
			if cfg.ListenPort <= 0 || cfg.ListenPort > 65535 {
				cfg.ListenPort = DefaultListenPort
			}
			return cfg, nil
		}
	}

	tok, err := GenerateRandomToken(48)
	if err != nil {
		return PersistedHostConfig{}, fmt.Errorf("generate tsnet token: %w", err)
	}
	defaultHost := DefaultHostname
	if osHost, err := os.Hostname(); err == nil && strings.TrimSpace(osHost) != "" {
		defaultHost = SanitizeHostname("portrait-" + osHost)
	}
	cfg := PersistedHostConfig{
		AccessToken: tok,
		Hostname:    defaultHost,
		ListenPort:  DefaultListenPort,
		AutoStart:   false,
	}
	if err := SaveConfig(path, cfg); err != nil {
		return PersistedHostConfig{}, err
	}
	return cfg, nil
}

// SaveConfig atomically persists host config to disk with 0600 permissions.
func SaveConfig(path string, cfg PersistedHostConfig) error {
	dir := filepath.Dir(path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return fmt.Errorf("create config dir: %w", err)
		}
	}
	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func (h *HostNode) effectiveTokenLocked() (string, bool) {
	if envTok := strings.TrimSpace(os.Getenv("PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN")); len(envTok) >= policy.MinTokenLen && len(envTok) <= policy.MaxTokenLen {
		return envTok, true
	}
	return strings.TrimSpace(h.cfg.AccessToken), false
}

func (h *HostNode) currentToken() string {
	h.mu.RLock()
	defer h.mu.RUnlock()
	tok, _ := h.effectiveTokenLocked()
	return tok
}

func (h *HostNode) currentBackendAddr() string {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.backendAddr
}

func (h *HostNode) currentUpstreamToken() string {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.upstreamAdminToken
}

func normalizeBackendHostPort(raw string) (string, error) {
	cleaned := strings.TrimSpace(raw)
	if cleaned == "" {
		return "", errors.New("backend address cannot be empty")
	}
	if strings.Contains(cleaned, "://") {
		u, err := url.Parse(cleaned)
		if err != nil || u.Host == "" {
			return "", fmt.Errorf("invalid backend address: %q", raw)
		}
		cleaned = u.Host
	}
	cleaned = strings.TrimSuffix(cleaned, "/")
	hostPart, portStr, err := net.SplitHostPort(cleaned)
	if err != nil || strings.TrimSpace(hostPart) == "" {
		return "", fmt.Errorf("invalid backend host:port: %q", raw)
	}
	port, err := strconv.Atoi(portStr)
	if err != nil || port < 1 || port > 65535 {
		return "", fmt.Errorf("invalid backend port: %q", portStr)
	}
	return net.JoinHostPort(strings.TrimSpace(hostPart), strconv.Itoa(port)), nil
}

func checkTCPReachable(addr string) bool {
	c, err := net.DialTimeout("tcp", addr, 150*time.Millisecond)
	if err != nil {
		return false
	}
	_ = c.Close()
	return true
}

// Start brings up the embedded tsnet.Server, attaches the hardened mobile
// reverse proxy on tailnet TCP :<listenPort>, and begins watching IPN state.
func (h *HostNode) Start(ctx context.Context, req StartRequest) (HostStatus, error) {
	cleanControlURL, err := ValidateControlURL(req.ControlURL)
	if err != nil {
		return HostStatus{}, err
	}

	h.mu.Lock()
	if req.Hostname != "" {
		h.cfg.Hostname = SanitizeHostname(req.Hostname)
	}
	if req.ControlURL != "" || cleanControlURL == "" {
		// Explicit override: empty resets to Tailscale official cloud when provided via request.
		h.cfg.ControlURL = cleanControlURL
	}
	if req.ListenPort > 0 && req.ListenPort <= 65535 {
		h.cfg.ListenPort = req.ListenPort
	}
	if req.AutoStart != nil {
		h.cfg.AutoStart = *req.AutoStart
	}
	cfgSnapshot := h.cfg
	_ = SaveConfig(h.configPath, cfgSnapshot)
	h.mu.Unlock()

	// Tear down any previous tsnet instance cleanly first.
	h.Stop()

	tsStateDir := filepath.Join(h.stateDir, "tailscale-state")
	if err := os.MkdirAll(tsStateDir, 0o700); err != nil {
		return HostStatus{}, fmt.Errorf("create tailscale state dir: %w", err)
	}

	srv := &tsnet.Server{
		Dir:        tsStateDir,
		Hostname:   cfgSnapshot.Hostname,
		ControlURL: cfgSnapshot.ControlURL,
		AuthKey:    strings.TrimSpace(req.AuthKey),
		Logf:       func(string, ...any) {},
		UserLogf:   func(string, ...any) {},
	}

	if err := srv.Start(); err != nil {
		h.setError(fmt.Sprintf("启动内嵌 Tailscale 节点失败: %v", err))
		return h.Status(ctx), err
	}

	lc, err := srv.LocalClient()
	if err != nil {
		_ = srv.Close()
		h.setError(fmt.Sprintf("获取 Tailscale LocalClient 失败: %v", err))
		return h.Status(ctx), err
	}

	metrics := &policy.Metrics{}
	gw, err := policy.NewMobileGateway(policy.GatewayConfig{
		BackendAddr:         h.currentBackendAddr(),
		BackendAddrSource:   h.currentBackendAddr,
		TokenSource:         h.currentToken,
		UpstreamTokenSource: h.currentUpstreamToken,
		Metrics:             metrics,
	})
	if err != nil {
		_ = srv.Close()
		return HostStatus{}, err
	}

	ln, err := srv.Listen("tcp", fmt.Sprintf(":%d", cfgSnapshot.ListenPort))
	if err != nil {
		_ = srv.Close()
		h.setError(fmt.Sprintf("绑定 Tailscale 监听端口 :%d 失败: %v", cfgSnapshot.ListenPort, err))
		return h.Status(ctx), err
	}

	httpSrv := &http.Server{
		Handler:           gw,
		ReadHeaderTimeout: 15 * time.Second,
	}

	watchCtx, cancelWatch := context.WithCancel(context.Background())

	h.mu.Lock()
	h.server = srv
	h.localClient = lc
	h.listener = ln
	h.httpServer = httpSrv
	h.gateway = gw
	h.cancelWatcher = cancelWatch
	h.metrics = metrics
	h.running = true
	h.backendState = "Starting"
	h.authURL = ""
	h.lastError = ""
	h.mu.Unlock()

	go func() {
		if err := httpSrv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) && !errors.Is(err, net.ErrClosed) {
			h.mu.Lock()
			if h.httpServer == httpSrv && h.running {
				h.lastError = fmt.Sprintf("Tailscale 网关服务异常退出: %v", err)
			}
			h.mu.Unlock()
		}
	}()

	go h.watchIPNLoop(watchCtx, lc)

	// Give control plane a brief window (up to 4s) to either reach Running or emit AuthURL.
	deadline := time.Now().Add(4 * time.Second)
	for time.Now().Before(deadline) {
		st := h.Status(ctx)
		if st.BackendState == "Running" && len(st.TailscaleIPs) > 0 {
			return st, nil
		}
		if st.NeedsLogin && st.AuthURL != "" {
			return st, nil
		}
		if st.NeedsLogin && st.AuthURL == "" && strings.TrimSpace(req.AuthKey) == "" {
			pingCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
			_ = lc.StartLoginInteractive(pingCtx)
			cancel()
		}
		select {
		case <-ctx.Done():
			return h.Status(context.Background()), nil
		case <-time.After(250 * time.Millisecond):
		}
	}

	return h.Status(ctx), nil
}

func (h *HostNode) watchIPNLoop(ctx context.Context, lc *local.Client) {
	watcher, err := lc.WatchIPNBus(ctx, ipn.NotifyInitialState)
	if err != nil {
		return
	}
	defer watcher.Close()

	for {
		n, err := watcher.Next()
		if err != nil {
			return
		}
		h.mu.Lock()
		if h.localClient != lc || !h.running || ctx.Err() != nil {
			h.mu.Unlock()
			return
		}
		if n.State != nil {
			h.backendState = n.State.String()
			if *n.State == ipn.Running {
				h.authURL = ""
				h.lastError = ""
			}
		}
		if n.BrowseToURL != nil && strings.TrimSpace(*n.BrowseToURL) != "" {
			h.authURL = strings.TrimSpace(*n.BrowseToURL)
		}
		if n.ErrMessage != nil && strings.TrimSpace(*n.ErrMessage) != "" {
			h.lastError = strings.TrimSpace(*n.ErrMessage)
		}
		h.mu.Unlock()
	}
}

func (h *HostNode) setError(msg string) {
	h.mu.Lock()
	h.lastError = msg
	h.mu.Unlock()
}

// Stop gracefully closes the HTTP gateway and embedded tsnet server.
func (h *HostNode) Stop() {
	h.mu.Lock()
	srv := h.server
	httpSrv := h.httpServer
	ln := h.listener
	cancel := h.cancelWatcher
	h.server = nil
	h.localClient = nil
	h.listener = nil
	h.httpServer = nil
	h.gateway = nil
	h.cancelWatcher = nil
	h.running = false
	h.backendState = "Stopped"
	h.authURL = ""
	h.mu.Unlock()

	if cancel != nil {
		cancel()
	}
	if httpSrv != nil {
		ctx, c := context.WithTimeout(context.Background(), 2*time.Second)
		_ = httpSrv.Shutdown(ctx)
		c()
	}
	if ln != nil {
		_ = ln.Close()
	}
	if srv != nil {
		_ = srv.Close()
	}
}

// UpdateBackend updates the target local backend host:port and/or managed upstream
// admin token in place so desktop backend restarts take effect immediately without
// tearing down the embedded Tailscale node.
func (h *HostNode) UpdateBackend(ctx context.Context, req UpdateBackendRequest) (HostStatus, error) {
	var cleanAddr string
	if strings.TrimSpace(req.BackendAddr) != "" {
		normalized, err := normalizeBackendHostPort(req.BackendAddr)
		if err != nil {
			return HostStatus{}, err
		}
		cleanAddr = normalized
	}

	h.mu.Lock()
	if cleanAddr != "" {
		h.backendAddr = cleanAddr
	}
	if req.ClearUpstreamToken {
		h.upstreamAdminToken = ""
	} else if req.UpstreamAdminToken != nil {
		h.upstreamAdminToken = strings.TrimSpace(*req.UpstreamAdminToken)
	}
	gw := h.gateway
	h.mu.Unlock()

	if gw != nil {
		gw.CloseIdleConnections()
	}
	return h.Status(ctx), nil
}

// Logout logs out the current Tailscale identity and wipes local tailscale state
// so the user can bind another Tailscale / Headscale account cleanly.
func (h *HostNode) Logout(ctx context.Context) (HostStatus, error) {
	h.mu.RLock()
	lc := h.localClient
	h.mu.RUnlock()

	if lc != nil {
		logoutCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
		_ = lc.Logout(logoutCtx)
		cancel()
	}
	h.Stop()

	tsStateDir := filepath.Join(h.stateDir, "tailscale-state")
	_ = os.RemoveAll(tsStateDir)
	return h.Status(ctx), nil
}

// RotateToken generates a new 48-char random session token, immediately
// invalidating all previously paired mobile clients.
func (h *HostNode) RotateToken(ctx context.Context) (HostStatus, error) {
	newTok, err := GenerateRandomToken(48)
	if err != nil {
		return HostStatus{}, err
	}
	h.mu.Lock()
	h.cfg.AccessToken = newTok
	cfgCopy := h.cfg
	h.mu.Unlock()

	if err := SaveConfig(h.configPath, cfgCopy); err != nil {
		return HostStatus{}, err
	}
	return h.Status(ctx), nil
}

// Status returns a complete live snapshot of the embedded tsnet host.
func (h *HostNode) Status(ctx context.Context) HostStatus {
	h.mu.RLock()
	running := h.running
	lc := h.localClient
	cfg := h.cfg
	cachedState := h.backendState
	cachedAuthURL := h.authURL
	lastErr := h.lastError
	metricsSnap := h.metrics.Snapshot()
	token, usingEnv := h.effectiveTokenLocked()
	backendAddr := h.backendAddr
	h.mu.RUnlock()

	out := HostStatus{
		Running:               running,
		BackendState:          cachedState,
		NeedsLogin:            cachedState == "NeedsLogin" || cachedState == "NeedsMachineAuth",
		AuthURL:               cachedAuthURL,
		Hostname:              cfg.Hostname,
		TailscaleIPs:          []string{},
		ListenPort:            cfg.ListenPort,
		ControlURL:            cfg.ControlURL,
		BackendAddr:           backendAddr,
		BackendReachable:      checkTCPReachable(backendAddr),
		AutoStart:             cfg.AutoStart,
		UsingEnvToken:         usingEnv,
		AccessToken:           token,
		ActiveStreams:         metricsSnap.ActiveStreams,
		AuthenticatedRequests: metricsSnap.AuthenticatedRequests,
		RejectedAttempts:      metricsSnap.RejectedAttempts,
		Peers:                 []PeerSummary{},
		LastError:             lastErr,
	}

	if !running || lc == nil {
		return out
	}

	queryCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	st, err := lc.Status(queryCtx)
	if err != nil || st == nil {
		return out
	}

	applyIPNStatus(&out, st)
	return out
}

func applyIPNStatus(out *HostStatus, st *ipnstate.Status) {
	if st.BackendState != "" {
		out.BackendState = st.BackendState
	}
	out.NeedsLogin = out.BackendState == "NeedsLogin" || out.BackendState == "NeedsMachineAuth"
	if st.AuthURL != "" {
		out.AuthURL = st.AuthURL
	}
	if out.BackendState == "Running" {
		out.AuthURL = ""
	}

	ips := make([]string, 0, len(st.TailscaleIPs))
	for _, ip := range st.TailscaleIPs {
		ips = append(ips, ip.String())
	}
	out.TailscaleIPs = ips

	if st.Self != nil {
		if st.Self.HostName != "" {
			out.Hostname = st.Self.HostName
		}
		if st.Self.DNSName != "" {
			out.DNSName = strings.TrimSuffix(st.Self.DNSName, ".")
		}
	}

	peers := make([]PeerSummary, 0, len(st.Peer))
	for _, peer := range st.Peer {
		if peer == nil {
			continue
		}
		pIPs := make([]string, 0, len(peer.TailscaleIPs))
		for _, ip := range peer.TailscaleIPs {
			pIPs = append(pIPs, ip.String())
		}
		routeMode := "idle"
		if peer.CurAddr != "" {
			routeMode = "tailscale_p2p"
		} else if peer.Relay != "" {
			routeMode = "tailscale_derp"
		}
		peers = append(peers, PeerSummary{
			HostName:  peer.HostName,
			DNSName:   strings.TrimSuffix(peer.DNSName, "."),
			IPs:       pIPs,
			Online:    peer.Online,
			Active:    peer.Active,
			CurAddr:   peer.CurAddr,
			Relay:     peer.Relay,
			RouteMode: routeMode,
			OS:        peer.OS,
		})
	}
	sort.Slice(peers, func(i, j int) bool {
		if peers[i].Online != peers[j].Online {
			return peers[i].Online
		}
		return peers[i].HostName < peers[j].HostName
	})
	out.Peers = peers
}

// ControlHandler returns an HTTP handler intended to bind ONLY to
// 127.0.0.1:<ephemeral_port> and protected by X-Control-Secret.
func (h *HostNode) ControlHandler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/control/status", h.handleControlStatus)
	mux.HandleFunc("/control/start", h.handleControlStart)
	mux.HandleFunc("/control/stop", h.handleControlStop)
	mux.HandleFunc("/control/logout", h.handleControlLogout)
	mux.HandleFunc("/control/rotate-token", h.handleControlRotateToken)
	mux.HandleFunc("/control/update-backend", h.handleControlUpdateBackend)
	mux.HandleFunc("/control/shutdown", h.handleControlShutdown)

	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if h.controlSecret != "" {
			supplied := strings.TrimSpace(r.Header.Get(ControlSecretHdr))
			if !policy.ConstantTimeTokenEqual(supplied, h.controlSecret) {
				writeJSON(w, http.StatusForbidden, map[string]string{
					"detail": "Missing or invalid local control secret",
				})
				return
			}
		}
		mux.ServeHTTP(w, r)
	})
}

func writeJSON(w http.ResponseWriter, code int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(payload)
}

func (h *HostNode) handleControlStatus(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"detail": "method not allowed"})
		return
	}
	writeJSON(w, http.StatusOK, h.Status(r.Context()))
}

func (h *HostNode) handleControlStart(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"detail": "method not allowed"})
		return
	}
	var req StartRequest
	if r.Body != nil {
		_ = json.NewDecoder(r.Body).Decode(&req)
	}
	st, err := h.Start(r.Context(), req)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{
			"detail": err.Error(),
			"status": st,
		})
		return
	}
	writeJSON(w, http.StatusOK, st)
}

func (h *HostNode) handleControlStop(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"detail": "method not allowed"})
		return
	}
	var body struct {
		DisableAutoStart bool `json:"disableAutoStart"`
	}
	if r.Body != nil {
		_ = json.NewDecoder(r.Body).Decode(&body)
	}
	h.Stop()
	if body.DisableAutoStart {
		h.mu.Lock()
		h.cfg.AutoStart = false
		cfgCopy := h.cfg
		h.mu.Unlock()
		_ = SaveConfig(h.configPath, cfgCopy)
	}
	writeJSON(w, http.StatusOK, h.Status(r.Context()))
}

func (h *HostNode) handleControlLogout(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"detail": "method not allowed"})
		return
	}
	st, err := h.Logout(r.Context())
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"detail": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, st)
}

func (h *HostNode) handleControlRotateToken(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"detail": "method not allowed"})
		return
	}
	st, err := h.RotateToken(r.Context())
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"detail": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, st)
}

func (h *HostNode) handleControlUpdateBackend(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"detail": "method not allowed"})
		return
	}
	var req UpdateBackendRequest
	if r.Body != nil {
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{"detail": "invalid JSON payload: " + err.Error()})
			return
		}
	}
	st, err := h.UpdateBackend(r.Context(), req)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"detail": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, st)
}

func (h *HostNode) handleControlShutdown(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"detail": "method not allowed"})
		return
	}
	h.Stop()
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}
