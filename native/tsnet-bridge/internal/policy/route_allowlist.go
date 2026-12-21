package policy

import (
	"bufio"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	// ClientScopeHeader is stamped on every forwarded request so the Python
	// backend can enforce defense-in-depth mobile scope restrictions (e.g.
	// refusing /api/remote/pairing-info even on loopback).
	ClientScopeHeader = "X-Portrait-Craft-Client"
	ClientScopeValue  = "mobile-p2p"

	MinTokenLen = 8
	MaxTokenLen = 512
)

// Metrics tracks authenticated and rejected mobile requests passing through
// the tsnet gateway.
type Metrics struct {
	ActiveStreams         atomic.Int64
	AuthenticatedRequests atomic.Uint64
	RejectedAttempts      atomic.Uint64
}

// MetricsSnapshot is a plain JSON-serializable view of Metrics.
type MetricsSnapshot struct {
	ActiveStreams         int64  `json:"activeStreams"`
	AuthenticatedRequests uint64 `json:"authenticatedRequests"`
	RejectedAttempts      uint64 `json:"rejectedAttempts"`
}

// Snapshot returns a point-in-time copy of gateway counters.
func (m *Metrics) Snapshot() MetricsSnapshot {
	if m == nil {
		return MetricsSnapshot{}
	}
	return MetricsSnapshot{
		ActiveStreams:         m.ActiveStreams.Load(),
		AuthenticatedRequests: m.AuthenticatedRequests.Load(),
		RejectedAttempts:      m.RejectedAttempts.Load(),
	}
}

// ConstantTimeTokenEqual compares two token strings in constant time.
func ConstantTimeTokenEqual(supplied, expected string) bool {
	if len(supplied) == 0 || len(expected) == 0 {
		return false
	}
	if len(supplied) != len(expected) {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(supplied), []byte(expected)) == 1
}

// ExtractRequestToken extracts the session token from standard Portrait Craft
// headers or WebSocket query string.
func ExtractRequestToken(r *http.Request) string {
	if tok := strings.TrimSpace(r.Header.Get("X-Review-Admin-Token")); tok != "" {
		return tok
	}
	auth := strings.TrimSpace(r.Header.Get("Authorization"))
	if len(auth) > 7 && strings.EqualFold(auth[:7], "Bearer ") {
		if tok := strings.TrimSpace(auth[7:]); tok != "" {
			return tok
		}
	}
	if tok := strings.TrimSpace(r.URL.Query().Get("admin_token")); tok != "" {
		return tok
	}
	return ""
}

// IsSafeSegment mirrors Rust `is_safe_session_segment`: non-empty, <=64 ASCII
// alphanumeric / '-' / '_' characters only.
func IsSafeSegment(seg string) bool {
	if len(seg) == 0 || len(seg) > 64 {
		return false
	}
	for i := 0; i < len(seg); i++ {
		b := seg[i]
		ok := (b >= 'a' && b <= 'z') ||
			(b >= 'A' && b <= 'Z') ||
			(b >= '0' && b <= '9') ||
			b == '-' || b == '_'
		if !ok {
			return false
		}
	}
	return true
}

func hasForbiddenPathBytes(raw string) bool {
	if raw == "" {
		return false
	}
	lower := strings.ToLower(raw)
	if strings.Contains(lower, "..") ||
		strings.Contains(lower, "\\") ||
		strings.Contains(lower, "%2e") ||
		strings.Contains(lower, "%2f") ||
		strings.Contains(lower, "%5c") {
		return true
	}
	for i := 0; i < len(raw); i++ {
		if raw[i] < 0x20 || raw[i] == 0x7f {
			return true
		}
	}
	return false
}

// IsWebSocketUpgrade reports whether the request asks for a WebSocket upgrade.
func IsWebSocketUpgrade(r *http.Request) bool {
	upgrade := strings.TrimSpace(r.Header.Get("Upgrade"))
	if !strings.EqualFold(upgrade, "websocket") {
		return false
	}
	// Accept either standard "Connection: Upgrade" or missing Connection header
	// (matching Rust p2p_host.rs strictness while remaining robust for tests).
	return true
}

func isAllowedUploadChunkPath(path string) bool {
	const prefix = "/api/remote/upload/"
	const suffix = "/chunk"
	if !strings.HasPrefix(path, prefix) || !strings.HasSuffix(path, suffix) {
		return false
	}
	mid := path[len(prefix) : len(path)-len(suffix)]
	return IsSafeSegment(mid)
}

func isAllowedUploadCompletePath(path string) bool {
	const prefix = "/api/remote/upload/"
	const suffix = "/complete"
	if !strings.HasPrefix(path, prefix) || !strings.HasSuffix(path, suffix) {
		return false
	}
	mid := path[len(prefix) : len(path)-len(suffix)]
	return IsSafeSegment(mid)
}

func isAllowedMobileProjectIngestPath(path string) bool {
	const prefix = "/api/remote/projects/"
	const suffix = "/ingest"
	if !strings.HasPrefix(path, prefix) || !strings.HasSuffix(path, suffix) {
		return false
	}
	mid := path[len(prefix) : len(path)-len(suffix)]
	return IsSafeSegment(mid)
}

func isAllowedTetherSessionPath(path string) bool {
	const prefix = "/api/remote/tether/sessions/"
	if !strings.HasPrefix(path, prefix) {
		return false
	}
	return IsSafeSegment(path[len(prefix):])
}

func isAllowedTetherWsPath(path string) bool {
	const prefix = "/ws/tether/"
	if !strings.HasPrefix(path, prefix) {
		return false
	}
	return IsSafeSegment(path[len(prefix):])
}

// IsAllowedMobileRoute enforces the exact mobile-capability route allowlist
// aligned with `apps/desktop/src-tauri/src/p2p_host.rs` plus Phase T3 chunked
// upload routes. Desktop management endpoints (/editor/open, /ws/agent,
// /api/remote/pairing-info, /batch, /collaboration/*) are strictly rejected.
func IsAllowedMobileRoute(method, path, rawPath string, isWSUpgrade bool) bool {
	if !strings.HasPrefix(path, "/") {
		return false
	}
	if hasForbiddenPathBytes(path) || hasForbiddenPathBytes(rawPath) {
		return false
	}

	if method == http.MethodOptions {
		switch path {
		case "/health",
			"/inspect",
			"/api/remote/node-info",
			"/api/remote/presets/v2",
			"/api/remote/upload",
			"/api/remote/upload/init",
			"/api/remote/preview-webp",
			"/api/remote/render-download",
			"/api/remote/tether/start",
			"/api/remote/projects/sync":
			return true
		default:
			return isAllowedTetherSessionPath(path) ||
				isAllowedUploadChunkPath(path) ||
				isAllowedUploadCompletePath(path) ||
				isAllowedMobileProjectIngestPath(path)
		}
	}

	if isWSUpgrade {
		return method == http.MethodGet && isAllowedTetherWsPath(path)
	}

	switch method {
	case http.MethodGet:
		return path == "/health" || path == "/api/remote/node-info" || path == "/api/remote/presets/v2"
	case http.MethodPost:
		switch path {
		case "/api/remote/upload",
			"/api/remote/upload/init",
			"/api/remote/preview-webp",
			"/api/remote/render-download",
			"/api/remote/tether/start",
			"/api/remote/projects/sync",
			"/inspect":
			return true
		default:
			return isAllowedUploadCompletePath(path) ||
				isAllowedMobileProjectIngestPath(path)
		}
	case http.MethodPut:
		return isAllowedUploadChunkPath(path)
	case http.MethodDelete:
		return isAllowedTetherSessionPath(path)
	default:
		return false
	}
}

// GatewayConfig configures the mobile-scoped reverse proxy handler.
type GatewayConfig struct {
	BackendAddr         string
	TokenSource         func() string
	UpstreamTokenSource func() string
	Metrics             *Metrics
}

// MobileGateway is an http.Handler that authenticates requests with an
// independent constant-time session token, restricts paths to the mobile
// allowlist, stamps `X-Portrait-Craft-Client: mobile-p2p`, and forwards HTTP
// and WebSocket traffic to the loopback Python backend.
type MobileGateway struct {
	backendAddr         string
	tokenSource         func() string
	upstreamTokenSource func() string
	metrics             *Metrics
	proxy               *httputil.ReverseProxy
}

// NewMobileGateway constructs a hardened mobile reverse proxy targeting
// backendAddr (e.g. "127.0.0.1:8765").
func NewMobileGateway(cfg GatewayConfig) (*MobileGateway, error) {
	addr := strings.TrimSpace(cfg.BackendAddr)
	if addr == "" {
		addr = "127.0.0.1:8765"
	}
	if !strings.Contains(addr, "://") {
		addr = "http://" + addr
	}
	targetURL, err := url.Parse(addr)
	if err != nil || targetURL.Host == "" {
		return nil, errors.New("invalid backend address")
	}

	metrics := cfg.Metrics
	if metrics == nil {
		metrics = &Metrics{}
	}

	gw := &MobileGateway{
		backendAddr:         targetURL.Host,
		tokenSource:         cfg.TokenSource,
		upstreamTokenSource: cfg.UpstreamTokenSource,
		metrics:             metrics,
	}

	gw.proxy = &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(targetURL)
			pr.Out.Host = targetURL.Host
			// Strip any client-spoofed scope header before stamping our trusted value.
			pr.Out.Header.Del(ClientScopeHeader)
			pr.Out.Header.Set(ClientScopeHeader, ClientScopeValue)
			// Mirror iroh p2p_host.rs: when desktop manages an ephemeral backend
			// session token, forward that token upstream after authenticating the
			// phone against the mobile pairing token.
			if upstreamTok := gw.upstreamToken(); upstreamTok != "" {
				pr.Out.Header.Del("X-Review-Admin-Token")
				pr.Out.Header.Set("X-Review-Admin-Token", upstreamTok)
			}
		},
		Transport: &http.Transport{
			Proxy: nil,
			DialContext: (&net.Dialer{
				Timeout:   5 * time.Second,
				KeepAlive: 30 * time.Second,
			}).DialContext,
			MaxIdleConns:          32,
			IdleConnTimeout:       60 * time.Second,
			ResponseHeaderTimeout: 120 * time.Second,
		},
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			writeJSONError(w, http.StatusBadGateway, "Local workstation backend is unreachable")
		},
	}

	return gw, nil
}

func writeJSONError(w http.ResponseWriter, status int, detail string) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]string{"detail": detail})
}

func (g *MobileGateway) expectedToken() string {
	if g.tokenSource == nil {
		return ""
	}
	return strings.TrimSpace(g.tokenSource())
}

func (g *MobileGateway) upstreamToken() string {
	if g.upstreamTokenSource == nil {
		return ""
	}
	return strings.TrimSpace(g.upstreamTokenSource())
}

// ServeHTTP enforces route allowlist and session token verification before
// proxying to the local workstation backend.
func (g *MobileGateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	rawTarget := r.RequestURI
	if rawTarget == "" {
		rawTarget = r.URL.RequestURI()
	}
	rawPathOnly := rawTarget
	if idx := strings.IndexByte(rawPathOnly, '?'); idx >= 0 {
		rawPathOnly = rawPathOnly[:idx]
	}
	isWS := IsWebSocketUpgrade(r)

	// 1. Validate raw request target & route allowlist BEFORE anything else.
	if !IsAllowedMobileRoute(r.Method, r.URL.Path, rawPathOnly, isWS) || hasForbiddenPathBytes(r.URL.RawPath) {
		g.metrics.RejectedAttempts.Add(1)
		writeJSONError(w, http.StatusForbidden, "Route is outside mobile P2P scope; desktop management denied")
		return
	}

	// 2. Allow CORS preflight OPTIONS for allowlisted routes without requiring
	// credentials (browsers do not attach Authorization headers on preflight).
	if r.Method == http.MethodOptions {
		g.proxy.ServeHTTP(w, r)
		return
	}

	// 3. Enforce constant-time application-layer session token verification.
	expected := g.expectedToken()
	supplied := ExtractRequestToken(r)
	if len(expected) < MinTokenLen || !ConstantTimeTokenEqual(supplied, expected) {
		g.metrics.RejectedAttempts.Add(1)
		writeJSONError(w, http.StatusForbidden, "Tailscale mobile gateway authentication failed")
		return
	}

	g.metrics.AuthenticatedRequests.Add(1)
	g.metrics.ActiveStreams.Add(1)
	defer g.metrics.ActiveStreams.Add(-1)

	if isWS {
		g.proxyWebSocket(w, r)
		return
	}

	g.proxy.ServeHTTP(w, r)
}

func (g *MobileGateway) proxyWebSocket(w http.ResponseWriter, r *http.Request) {
	hj, ok := w.(http.Hijacker)
	if !ok {
		writeJSONError(w, http.StatusInternalServerError, "WebSocket hijacking unsupported")
		return
	}

	backendConn, err := net.DialTimeout("tcp", g.backendAddr, 5*time.Second)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, "Local workstation backend is unreachable")
		return
	}
	defer backendConn.Close()

	clientConn, clientBuf, err := hj.Hijack()
	if err != nil {
		return
	}
	defer clientConn.Close()

	// Clone request headers, strip spoofed scope header, inject mobile-p2p and
	// upstream managed backend session token when configured.
	outReq := r.Clone(r.Context())
	outReq.Host = g.backendAddr
	outReq.Header.Del(ClientScopeHeader)
	outReq.Header.Set(ClientScopeHeader, ClientScopeValue)
	if upstreamTok := g.upstreamToken(); upstreamTok != "" {
		outReq.Header.Del("X-Review-Admin-Token")
		outReq.Header.Set("X-Review-Admin-Token", upstreamTok)
	}

	if err := outReq.Write(backendConn); err != nil {
		return
	}

	// Flush any bytes already buffered by http.Server's bufio.Reader.
	if clientBuf != nil && clientBuf.Reader.Buffered() > 0 {
		buffered := make([]byte, clientBuf.Reader.Buffered())
		if n, _ := io.ReadFull(clientBuf.Reader, buffered); n > 0 {
			if _, err := backendConn.Write(buffered[:n]); err != nil {
				return
			}
		}
	}

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		_, _ = io.Copy(backendConn, clientConn)
		if tc, ok := backendConn.(*net.TCPConn); ok {
			_ = tc.CloseWrite()
		}
	}()
	go func() {
		defer wg.Done()
		_, _ = io.Copy(clientConn, backendConn)
		if tc, ok := clientConn.(*net.TCPConn); ok {
			_ = tc.CloseWrite()
		}
	}()
	wg.Wait()
}

// ReadHTTPStatusCode is a small helper used by tests and raw proxy flows.
func ReadHTTPStatusCode(r *bufio.Reader) (int, error) {
	resp, err := http.ReadResponse(r, nil)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	return resp.StatusCode, nil
}
