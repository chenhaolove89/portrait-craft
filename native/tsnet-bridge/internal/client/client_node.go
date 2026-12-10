package client

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/netip"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/chenhaolove89/portrait-craft/native/tsnet-bridge/internal/host"
	"github.com/chenhaolove89/portrait-craft/native/tsnet-bridge/internal/policy"
	"golang.org/x/sync/singleflight"
	"tailscale.com/client/local"
	"tailscale.com/ipn"
	"tailscale.com/ipn/ipnstate"
	"tailscale.com/tailcfg"
	"tailscale.com/tsnet"
)

const DefaultClientHostname = "portrait-craft-mobile"

// StartConfig configures the mobile embedded tsnet client tunnel.
type StartConfig struct {
	StateDir   string `json:"stateDir"`
	Hostname   string `json:"hostname,omitempty"`
	ControlURL string `json:"controlUrl,omitempty"`
	AuthKey    string `json:"authKey,omitempty"`
	TargetHost string `json:"targetHost"`
	TargetPort int    `json:"targetPort"`
	Token      string `json:"token"`
}

// ClientStatus reports the real-time connection, login, and path telemetry of
// the mobile embedded tsnet client.
type ClientStatus struct {
	Available     bool     `json:"available"`
	Active        bool     `json:"active"`
	BackendState  string   `json:"backendState"`
	NeedsLogin    bool     `json:"needsLogin"`
	AuthURL       string   `json:"authUrl,omitempty"`
	LocalProxyURL string   `json:"localProxyUrl,omitempty"`
	TargetAddr    string   `json:"targetAddr,omitempty"`
	Hostname      string   `json:"hostname,omitempty"`
	DNSName       string   `json:"dnsName,omitempty"`
	TailscaleIPs  []string `json:"tailscaleIps"`
	ControlURL    string   `json:"controlUrl,omitempty"`
	RouteMode     string   `json:"routeMode"`
	DerpRegion    string   `json:"derpRegion,omitempty"`
	RemoteAddr    string   `json:"remoteAddr,omitempty"`
	RTTMs         int64    `json:"rttMs,omitempty"`
	LastError     string   `json:"lastError,omitempty"`
}

// DialFunc matches tsnet.Server.Dial so unit tests can inject an in-memory dialer.
type DialFunc func(ctx context.Context, network, address string) (net.Conn, error)

// ClientNode manages the mobile embedded tsnet client and its loopback HTTP+WS proxy.
type ClientNode struct {
	mu            sync.RWMutex
	active        bool
	stateDir      string
	hostname      string
	controlURL    string
	targetHost    string
	targetPort    int
	token         string
	localProxyURL string

	server        *tsnet.Server
	localClient   *local.Client
	proxyListener net.Listener
	proxyServer   *http.Server
	cancelWatcher context.CancelFunc

	backendState string
	authURL      string
	lastError    string

	lastPingAt    time.Time
	cachedRoute   string
	cachedDerp    string
	cachedRemote  string
	cachedRTTMs   int64

	sfGroup singleflight.Group
}

// NewClientNode creates an idle mobile tsnet client node.
func NewClientNode() *ClientNode {
	return &ClientNode{
		backendState: "Stopped",
		cachedRoute:  "disconnected",
	}
}

// ValidateTarget normalizes and validates the remote workstation host & port.
func ValidateTarget(targetHost string, targetPort int) (string, int, error) {
	cleaned := strings.TrimSpace(targetHost)
	cleaned = strings.TrimPrefix(cleaned, "http://")
	cleaned = strings.TrimPrefix(cleaned, "https://")
	cleaned = strings.TrimSuffix(cleaned, "/")
	if cleaned == "" {
		return "", 0, errors.New("目标电脑 Tailscale 地址不能为空")
	}
	if h, p, err := net.SplitHostPort(cleaned); err == nil {
		cleaned = h
		if targetPort <= 0 {
			var parsed int
			_, _ = fmt.Sscanf(p, "%d", &parsed)
			if parsed > 0 {
				targetPort = parsed
			}
		}
	}
	if targetPort <= 0 || targetPort > 65535 {
		targetPort = host.DefaultListenPort
	}
	return cleaned, targetPort, nil
}

// Start brings up the embedded tsnet client and opens a loopback HTTP+WS proxy
// bound exclusively to 127.0.0.1:<ephemeral_port>.
func (c *ClientNode) Start(ctx context.Context, cfg StartConfig) (ClientStatus, error) {
	cleanControl, err := host.ValidateControlURL(cfg.ControlURL)
	if err != nil {
		return ClientStatus{}, err
	}
	targetHost, targetPort, err := ValidateTarget(cfg.TargetHost, cfg.TargetPort)
	if err != nil {
		return ClientStatus{}, err
	}
	token := strings.TrimSpace(cfg.Token)
	if len(token) < policy.MinTokenLen || len(token) > policy.MaxTokenLen {
		return ClientStatus{}, errors.New("访问密钥 Token 长度无效（需 8~512 字符）")
	}

	stateDir := strings.TrimSpace(cfg.StateDir)
	if stateDir == "" {
		cfgDir, err := os.UserConfigDir()
		if err != nil {
			cfgDir = os.TempDir()
		}
		stateDir = filepath.Join(cfgDir, "PortraitCraft", "tsnet-mobile")
	}
	tsDir := filepath.Join(stateDir, "tailscale-state")
	if err := os.MkdirAll(tsDir, 0o700); err != nil {
		return ClientStatus{}, fmt.Errorf("create mobile tsnet state dir: %w", err)
	}

	hostname := host.SanitizeHostname(cfg.Hostname)
	if strings.TrimSpace(cfg.Hostname) == "" {
		hostname = DefaultClientHostname
	}

	// Stop any previous client session cleanly.
	c.Stop()

	srv := &tsnet.Server{
		Dir:        tsDir,
		Hostname:   hostname,
		ControlURL: cleanControl,
		AuthKey:    strings.TrimSpace(cfg.AuthKey),
		Logf:       func(string, ...any) {},
		UserLogf:   func(string, ...any) {},
	}
	if err := srv.Start(); err != nil {
		c.setError(fmt.Sprintf("启动手机内嵌 Tailscale 失败: %v", err))
		return c.Status(ctx), err
	}
	lc, err := srv.LocalClient()
	if err != nil {
		_ = srv.Close()
		c.setError(fmt.Sprintf("获取手机 Tailscale LocalClient 失败: %v", err))
		return c.Status(ctx), err
	}

	targetAddr := net.JoinHostPort(targetHost, fmt.Sprintf("%d", targetPort))
	proxyHandler, err := NewLoopbackProxyHandler(targetAddr, token, srv.Dial)
	if err != nil {
		_ = srv.Close()
		return ClientStatus{}, err
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		_ = srv.Close()
		return ClientStatus{}, fmt.Errorf("bind mobile loopback proxy: %w", err)
	}

	proxySrv := &http.Server{
		Handler:           proxyHandler,
		ReadHeaderTimeout: 15 * time.Second,
	}

	watchCtx, cancelWatch := context.WithCancel(context.Background())

	c.mu.Lock()
	c.active = true
	c.stateDir = stateDir
	c.hostname = hostname
	c.controlURL = cleanControl
	c.targetHost = targetHost
	c.targetPort = targetPort
	c.token = token
	c.localProxyURL = fmt.Sprintf("http://%s", ln.Addr().String())
	c.server = srv
	c.localClient = lc
	c.proxyListener = ln
	c.proxyServer = proxySrv
	c.cancelWatcher = cancelWatch
	c.backendState = "Starting"
	c.authURL = ""
	c.lastError = ""
	c.cachedRoute = "negotiating"
	c.cachedDerp = ""
	c.cachedRemote = ""
	c.cachedRTTMs = 0
	c.lastPingAt = time.Time{}
	c.mu.Unlock()

	go func() {
		if err := proxySrv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) && !errors.Is(err, net.ErrClosed) {
			c.setError(fmt.Sprintf("手机本地回环代理异常退出: %v", err))
		}
	}()

	go c.watchIPNLoop(watchCtx, lc)

	// Wait briefly (up to 4s) for either Running or interactive login AuthURL.
	deadline := time.Now().Add(4 * time.Second)
	for time.Now().Before(deadline) {
		st := c.Status(ctx)
		if st.BackendState == "Running" && len(st.TailscaleIPs) > 0 {
			return st, nil
		}
		if st.NeedsLogin && st.AuthURL != "" {
			return st, nil
		}
		if st.NeedsLogin && st.AuthURL == "" && strings.TrimSpace(cfg.AuthKey) == "" {
			loginCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
			_ = lc.StartLoginInteractive(loginCtx)
			cancel()
		}
		select {
		case <-ctx.Done():
			return c.Status(context.Background()), nil
		case <-time.After(250 * time.Millisecond):
		}
	}

	return c.Status(ctx), nil
}

func (c *ClientNode) watchIPNLoop(ctx context.Context, lc *local.Client) {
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
		c.mu.Lock()
		if n.State != nil {
			c.backendState = n.State.String()
			if *n.State == ipn.Running {
				c.authURL = ""
				c.lastError = ""
			}
		}
		if n.BrowseToURL != nil && strings.TrimSpace(*n.BrowseToURL) != "" {
			c.authURL = strings.TrimSpace(*n.BrowseToURL)
		}
		if n.ErrMessage != nil && strings.TrimSpace(*n.ErrMessage) != "" {
			c.lastError = strings.TrimSpace(*n.ErrMessage)
		}
		c.mu.Unlock()
	}
}

func (c *ClientNode) setError(msg string) {
	c.mu.Lock()
	c.lastError = msg
	c.mu.Unlock()
}

// NotifyNetworkChange coalesces rapid Android Wi-Fi <-> 5G link transitions via
// singleflight and signals tailscale's netmon to immediately re-probe endpoints.
func (c *ClientNode) NotifyNetworkChange() {
	_, _, _ = c.sfGroup.Do("network-change", func() (any, error) {
		c.mu.Lock()
		srv := c.server
		c.lastPingAt = time.Time{}
		c.mu.Unlock()

		if srv != nil && srv.Sys() != nil {
			if mon, ok := srv.Sys().NetMon.GetOK(); ok && mon != nil {
				mon.InjectEvent()
			}
		}
		return nil, nil
	})
}

// Stop shuts down the loopback proxy and embedded tsnet server cleanly.
func (c *ClientNode) Stop() {
	c.mu.Lock()
	srv := c.server
	proxySrv := c.proxyServer
	ln := c.proxyListener
	cancel := c.cancelWatcher
	c.active = false
	c.localProxyURL = ""
	c.server = nil
	c.localClient = nil
	c.proxyServer = nil
	c.proxyListener = nil
	c.cancelWatcher = nil
	c.backendState = "Stopped"
	c.authURL = ""
	c.cachedRoute = "disconnected"
	c.cachedDerp = ""
	c.cachedRemote = ""
	c.cachedRTTMs = 0
	c.mu.Unlock()

	if cancel != nil {
		cancel()
	}
	if proxySrv != nil {
		ctx, cxl := context.WithTimeout(context.Background(), 2*time.Second)
		_ = proxySrv.Shutdown(ctx)
		cxl()
	}
	if ln != nil {
		_ = ln.Close()
	}
	if srv != nil {
		_ = srv.Close()
	}
}

// Logout logs out the mobile Tailscale account and deletes local state.
func (c *ClientNode) Logout(ctx context.Context) ClientStatus {
	c.mu.RLock()
	lc := c.localClient
	stateDir := c.stateDir
	c.mu.RUnlock()

	if lc != nil {
		logoutCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
		_ = lc.Logout(logoutCtx)
		cancel()
	}
	c.Stop()
	if stateDir != "" {
		_ = os.RemoveAll(filepath.Join(stateDir, "tailscale-state"))
	}
	return c.Status(ctx)
}

// Status returns live telemetry for UI badges (LAN / Tailscale P2P / Tailscale DERP + RTT).
func (c *ClientNode) Status(ctx context.Context) ClientStatus {
	c.mu.RLock()
	active := c.active
	lc := c.localClient
	hostname := c.hostname
	controlURL := c.controlURL
	localProxy := c.localProxyURL
	targetHost := c.targetHost
	targetPort := c.targetPort
	cachedState := c.backendState
	cachedAuth := c.authURL
	lastErr := c.lastError
	cachedRoute := c.cachedRoute
	cachedDerp := c.cachedDerp
	cachedRemote := c.cachedRemote
	cachedRTT := c.cachedRTTMs
	lastPingAt := c.lastPingAt
	c.mu.RUnlock()

	targetAddr := ""
	if targetHost != "" && targetPort > 0 {
		targetAddr = net.JoinHostPort(targetHost, fmt.Sprintf("%d", targetPort))
	}

	out := ClientStatus{
		Available:     true,
		Active:        active,
		BackendState:  cachedState,
		NeedsLogin:    cachedState == "NeedsLogin" || cachedState == "NeedsMachineAuth",
		AuthURL:       cachedAuth,
		LocalProxyURL: localProxy,
		TargetAddr:    targetAddr,
		Hostname:      hostname,
		TailscaleIPs:  []string{},
		ControlURL:    controlURL,
		RouteMode:     cachedRoute,
		DerpRegion:    cachedDerp,
		RemoteAddr:    cachedRemote,
		RTTMs:         cachedRTT,
		LastError:     lastErr,
	}

	if !active || lc == nil {
		out.RouteMode = "disconnected"
		return out
	}

	queryCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	st, err := lc.Status(queryCtx)
	if err != nil || st == nil {
		return out
	}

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
	for _, ip := range st.TailscaleIPs {
		out.TailscaleIPs = append(out.TailscaleIPs, ip.String())
	}
	if st.Self != nil {
		if st.Self.HostName != "" {
			out.Hostname = st.Self.HostName
		}
		if st.Self.DNSName != "" {
			out.DNSName = strings.TrimSuffix(st.Self.DNSName, ".")
		}
	}

	if out.NeedsLogin {
		out.RouteMode = "needs_login"
		return out
	}

	peer, peerIP := FindTargetPeer(st, targetHost)
	routeMode, derpRegion, remoteAddr := ClassifyPeerRoute(peer)
	if routeMode != "" {
		out.RouteMode = routeMode
		out.DerpRegion = derpRegion
		out.RemoteAddr = remoteAddr
	}

	// Throttle disco ping to at most once every 3s, coalesced with singleflight.
	if out.BackendState == "Running" && peerIP.IsValid() && time.Since(lastPingAt) >= 3*time.Second {
		val, _, _ := c.sfGroup.Do("disco-ping", func() (any, error) {
			pingCtx, pCancel := context.WithTimeout(ctx, 1800*time.Millisecond)
			defer pCancel()
			res, pingErr := lc.Ping(pingCtx, peerIP, tailcfg.PingDisco)
			if pingErr != nil || res == nil || res.Err != "" {
				return nil, pingErr
			}
			return res, nil
		})
		if pr, ok := val.(*ipnstate.PingResult); ok && pr != nil {
			rtt := int64(pr.LatencySeconds * 1000)
			if rtt < 1 && pr.LatencySeconds > 0 {
				rtt = 1
			}
			if pr.Endpoint != "" {
				out.RouteMode = "tailscale_p2p"
				out.RemoteAddr = pr.Endpoint
				out.DerpRegion = ""
			} else if pr.DERPRegionCode != "" || pr.DERPRegionID != 0 {
				out.RouteMode = "tailscale_derp"
				out.DerpRegion = strings.ToUpper(pr.DERPRegionCode)
				if out.DerpRegion == "" {
					out.DerpRegion = fmt.Sprintf("DERP-%d", pr.DERPRegionID)
				}
			}
			out.RTTMs = rtt

			c.mu.Lock()
			c.lastPingAt = time.Now()
			c.cachedRoute = out.RouteMode
			c.cachedDerp = out.DerpRegion
			c.cachedRemote = out.RemoteAddr
			c.cachedRTTMs = out.RTTMs
			c.mu.Unlock()
		}
	}

	return out
}

// FindTargetPeer locates the workstation PeerStatus matching a Tailscale IP,
// MagicDNS name, or short hostname.
func FindTargetPeer(st *ipnstate.Status, targetHost string) (*ipnstate.PeerStatus, netip.Addr) {
	if st == nil {
		return nil, netip.Addr{}
	}
	needle := strings.ToLower(strings.TrimSuffix(strings.TrimSpace(targetHost), "."))
	parsedIP, ipErr := netip.ParseAddr(needle)

	for _, peer := range st.Peer {
		if peer == nil {
			continue
		}
		if ipErr == nil {
			for _, ip := range peer.TailscaleIPs {
				if ip == parsedIP {
					return peer, ip
				}
			}
		}
		dns := strings.ToLower(strings.TrimSuffix(peer.DNSName, "."))
		hostLower := strings.ToLower(peer.HostName)
		if needle != "" && (dns == needle || hostLower == needle || strings.HasPrefix(dns, needle+".")) {
			var firstIP netip.Addr
			if len(peer.TailscaleIPs) > 0 {
				firstIP = peer.TailscaleIPs[0]
			}
			return peer, firstIP
		}
	}
	if ipErr == nil {
		return nil, parsedIP
	}
	return nil, netip.Addr{}
}

// ClassifyPeerRoute interprets a Tailscale PeerStatus into Portrait Craft's
// transparent UI route label.
func ClassifyPeerRoute(peer *ipnstate.PeerStatus) (routeMode, derpRegion, remoteAddr string) {
	if peer == nil {
		return "negotiating", "", ""
	}
	if strings.TrimSpace(peer.CurAddr) != "" {
		return "tailscale_p2p", "", strings.TrimSpace(peer.CurAddr)
	}
	if strings.TrimSpace(peer.Relay) != "" {
		return "tailscale_derp", strings.ToUpper(strings.TrimSpace(peer.Relay)), ""
	}
	return "negotiating", "", ""
}

// NewLoopbackProxyHandler creates the mobile-side loopback HTTP+WebSocket proxy
// that stamps the paired session token and dials the workstation over tsnet.
func NewLoopbackProxyHandler(targetAddr, token string, dialFn DialFunc) (http.Handler, error) {
	if strings.TrimSpace(targetAddr) == "" {
		return nil, errors.New("empty targetAddr")
	}
	if dialFn == nil {
		return nil, errors.New("nil dialFn")
	}
	targetURL, err := url.Parse("http://" + targetAddr)
	if err != nil {
		return nil, err
	}

	proxy := &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(targetURL)
			pr.Out.Host = targetAddr
			if token != "" {
				pr.Out.Header.Set("X-Review-Admin-Token", token)
				pr.Out.Header.Set("Authorization", "Bearer "+token)
			}
		},
		Transport: &http.Transport{
			Proxy:                 nil,
			DialContext:           dialFn,
			MaxIdleConns:          16,
			IdleConnTimeout:       60 * time.Second,
			ResponseHeaderTimeout: 120 * time.Second,
		},
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("Access-Control-Allow-Origin", "*")
			w.WriteHeader(http.StatusBadGateway)
			_, _ = fmt.Fprintf(w, `{"detail":"Tailscale 隧道连接家庭电脑失败: %s"}`, strings.ReplaceAll(err.Error(), `"`, `'`))
		},
	}

	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if policy.IsWebSocketUpgrade(r) {
			proxyLoopbackWebSocket(w, r, targetAddr, token, dialFn)
			return
		}
		proxy.ServeHTTP(w, r)
	}), nil
}

func proxyLoopbackWebSocket(w http.ResponseWriter, r *http.Request, targetAddr, token string, dialFn DialFunc) {
	hj, ok := w.(http.Hijacker)
	if !ok {
		http.Error(w, "websocket hijack unsupported", http.StatusInternalServerError)
		return
	}
	dialCtx, cancel := context.WithTimeout(r.Context(), 10*time.Second)
	remoteConn, err := dialFn(dialCtx, "tcp", targetAddr)
	cancel()
	if err != nil {
		http.Error(w, "remote workstation unreachable over tailscale", http.StatusBadGateway)
		return
	}
	defer remoteConn.Close()

	clientConn, clientBuf, err := hj.Hijack()
	if err != nil {
		return
	}
	defer clientConn.Close()

	outReq := r.Clone(r.Context())
	outReq.Host = targetAddr
	if token != "" {
		outReq.Header.Set("X-Review-Admin-Token", token)
		outReq.Header.Set("Authorization", "Bearer "+token)
		q := outReq.URL.Query()
		if q.Get("admin_token") == "" {
			q.Set("admin_token", token)
			outReq.URL.RawQuery = q.Encode()
		}
	}
	if err := outReq.Write(remoteConn); err != nil {
		return
	}
	if clientBuf != nil && clientBuf.Reader.Buffered() > 0 {
		buffered := make([]byte, clientBuf.Reader.Buffered())
		if n, _ := io.ReadFull(clientBuf.Reader, buffered); n > 0 {
			if _, err := remoteConn.Write(buffered[:n]); err != nil {
				return
			}
		}
	}

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		_, _ = io.Copy(remoteConn, clientConn)
	}()
	go func() {
		defer wg.Done()
		_, _ = io.Copy(clientConn, remoteConn)
	}()
	wg.Wait()
}
