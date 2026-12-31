package policy

import (
	"bufio"
	"bytes"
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

func hasHeaderToken(values []string, target string) bool {
	for _, raw := range values {
		for _, tok := range strings.Split(raw, ",") {
			if strings.EqualFold(strings.TrimSpace(tok), target) {
				return true
			}
		}
	}
	return false
}

// validateWebSocketUpgrade inspects whether a request attempts an HTTP Upgrade
// and verifies strict RFC 6455 framing to prevent HTTP request smuggling.
func validateWebSocketUpgrade(r *http.Request) (isUpgrade bool, malformed bool) {
	rawUpgrades := r.Header.Values("Upgrade")
	var upgradeTokens []string
	for _, raw := range rawUpgrades {
		for _, tok := range strings.Split(raw, ",") {
			trimmed := strings.TrimSpace(tok)
			if trimmed != "" {
				upgradeTokens = append(upgradeTokens, trimmed)
			}
		}
	}
	if len(upgradeTokens) == 0 {
		return false, false
	}
	if r.ProtoMajor != 1 || r.ProtoMinor != 1 {
		return true, true
	}
	if r.Method != http.MethodGet {
		return true, true
	}
	if len(upgradeTokens) != 1 || !strings.EqualFold(upgradeTokens[0], "websocket") {
		return true, true
	}
	if !hasHeaderToken(r.Header.Values("Connection"), "upgrade") {
		return true, true
	}
	wsKeys := r.Header.Values("Sec-WebSocket-Key")
	if len(wsKeys) != 1 || strings.TrimSpace(wsKeys[0]) == "" {
		return true, true
	}
	wsVersions := r.Header.Values("Sec-WebSocket-Version")
	if len(wsVersions) != 1 || strings.TrimSpace(wsVersions[0]) != "13" {
		return true, true
	}
	if len(r.Header.Values("Content-Length")) > 0 ||
		len(r.Header.Values("Transfer-Encoding")) > 0 ||
		r.ContentLength > 0 ||
		len(r.TransferEncoding) > 0 {
		return true, true
	}
	return true, false
}

// IsWebSocketUpgrade reports whether the request is a valid RFC 6455 WebSocket upgrade.
func IsWebSocketUpgrade(r *http.Request) bool {
	isWS, malformed := validateWebSocketUpgrade(r)
	return isWS && !malformed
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
	BackendAddrSource   func() string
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
	defaultTargetURL    *url.URL
	backendAddrSource   func() string
	tokenSource         func() string
	upstreamTokenSource func() string
	metrics             *Metrics
	transport           *http.Transport
	proxy               *httputil.ReverseProxy
}

func parseBackendTarget(raw string) (*url.URL, error) {
	addr := strings.TrimSpace(raw)
	if addr == "" {
		return nil, errors.New("empty backend address")
	}
	if !strings.Contains(addr, "://") {
		addr = "http://" + addr
	}
	targetURL, err := url.Parse(addr)
	if err != nil || targetURL.Host == "" {
		return nil, errors.New("invalid backend address")
	}
	return targetURL, nil
}

// NewMobileGateway constructs a hardened mobile reverse proxy targeting
// backendAddr (e.g. "127.0.0.1:8765").
func NewMobileGateway(cfg GatewayConfig) (*MobileGateway, error) {
	addr := strings.TrimSpace(cfg.BackendAddr)
	if addr == "" {
		addr = "127.0.0.1:8765"
	}
	targetURL, err := parseBackendTarget(addr)
	if err != nil {
		return nil, err
	}

	metrics := cfg.Metrics
	if metrics == nil {
		metrics = &Metrics{}
	}

	transport := &http.Transport{
		Proxy: nil,
		DialContext: (&net.Dialer{
			Timeout:   5 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		MaxIdleConns:          32,
		IdleConnTimeout:       60 * time.Second,
		ResponseHeaderTimeout: 120 * time.Second,
	}

	gw := &MobileGateway{
		backendAddr:         targetURL.Host,
		defaultTargetURL:    targetURL,
		backendAddrSource:   cfg.BackendAddrSource,
		tokenSource:         cfg.TokenSource,
		upstreamTokenSource: cfg.UpstreamTokenSource,
		metrics:             metrics,
		transport:           transport,
	}

	gw.proxy = &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			liveURL, liveHost := gw.currentBackendTarget()
			pr.SetURL(liveURL)
			pr.Out.Host = liveHost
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
		Transport: transport,
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			writeJSONError(w, http.StatusBadGateway, "Local workstation backend is unreachable")
		},
	}

	return gw, nil
}

func (g *MobileGateway) currentBackendTarget() (*url.URL, string) {
	if g.backendAddrSource != nil {
		if dynamicAddr := strings.TrimSpace(g.backendAddrSource()); dynamicAddr != "" {
			if parsed, err := parseBackendTarget(dynamicAddr); err == nil {
				return parsed, parsed.Host
			}
		}
	}
	return g.defaultTargetURL, g.backendAddr
}

// CloseIdleConnections drops pooled upstream HTTP connections (e.g. after a local backend restart).
func (g *MobileGateway) CloseIdleConnections() {
	if g.transport != nil {
		g.transport.CloseIdleConnections()
	}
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

const maxHTTPHeaderBytes = 64 * 1024

func isHTTP101ResponseHead(head []byte) bool {
	idx := bytes.Index(head, []byte("\r\n"))
	if idx < 0 {
		return false
	}
	parts := strings.Split(string(head[:idx]), " ")
	return len(parts) >= 2 && strings.EqualFold(parts[0], "HTTP/1.1") && parts[1] == "101"
}

func readHTTPHeadFromConn(conn net.Conn) (head []byte, trailing []byte, err error) {
	if err := conn.SetReadDeadline(time.Now().Add(10 * time.Second)); err != nil {
		return nil, nil, err
	}
	defer func() { _ = conn.SetReadDeadline(time.Time{}) }()

	buf := make([]byte, 0, 512)
	chunk := make([]byte, 2048)
	for {
		if idx := bytes.Index(buf, []byte("\r\n\r\n")); idx >= 0 {
			end := idx + 4
			return buf[:end], buf[end:], nil
		}
		if len(buf) >= maxHTTPHeaderBytes {
			return nil, nil, errors.New("backend response header exceeds limit")
		}
		n, readErr := conn.Read(chunk)
		if n > 0 {
			buf = append(buf, chunk[:n]...)
			if idx := bytes.Index(buf, []byte("\r\n\r\n")); idx >= 0 {
				end := idx + 4
				return buf[:end], buf[end:], nil
			}
			if len(buf) >= maxHTTPHeaderBytes {
				return nil, nil, errors.New("backend response header exceeds limit")
			}
		}
		if readErr != nil {
			return nil, nil, readErr
		}
	}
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
	isWS, malformedWS := validateWebSocketUpgrade(r)
	if malformedWS {
		g.metrics.RejectedAttempts.Add(1)
		writeJSONError(w, http.StatusBadRequest, "Malformed WebSocket upgrade request")
		return
	}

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

	clientConn, clientBuf, err := hj.Hijack()
	if err != nil {
		return
	}
	defer clientConn.Close()

	// Reject any client-pipelined bytes queued before backend confirms HTTP/1.1 101
	// Switching Protocols (blocks WebSocket-upgrade HTTP request smuggling).
	if clientBuf != nil && clientBuf.Reader.Buffered() > 0 {
		_, _ = io.WriteString(
			clientConn,
			"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{\"detail\":\"Pipelined bytes before WebSocket 101 handshake are forbidden\"}\n",
		)
		return
	}

	_, liveBackendAddr := g.currentBackendTarget()
	backendConn, err := net.DialTimeout("tcp", liveBackendAddr, 5*time.Second)
	if err != nil {
		_, _ = io.WriteString(
			clientConn,
			"HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{\"detail\":\"Local workstation backend is unreachable\"}\n",
		)
		return
	}
	defer backendConn.Close()

	// Clone request headers, canonicalize Upgrade/Connection, strip spoofed scope
	// header, inject mobile-p2p and upstream managed backend session token.
	outReq := r.Clone(r.Context())
	outReq.Host = liveBackendAddr
	outReq.Header.Del("Upgrade")
	outReq.Header.Set("Upgrade", "websocket")
	outReq.Header.Del("Connection")
	outReq.Header.Set("Connection", "Upgrade")
	outReq.Header.Del(ClientScopeHeader)
	outReq.Header.Set(ClientScopeHeader, ClientScopeValue)
	if upstreamTok := g.upstreamToken(); upstreamTok != "" {
		outReq.Header.Del("X-Review-Admin-Token")
		outReq.Header.Set("X-Review-Admin-Token", upstreamTok)
	}

	if err := outReq.Write(backendConn); err != nil {
		return
	}

	// Verify backend actually upgraded (HTTP/1.1 101 Switching Protocols) before
	// forwarding any client bytes to the loopback backend connection.
	respHead, respTrailing, err := readHTTPHeadFromConn(backendConn)
	if err != nil {
		_, _ = io.WriteString(
			clientConn,
			"HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{\"detail\":\"Backend failed WebSocket upgrade handshake\"}\n",
		)
		return
	}
	if _, err := clientConn.Write(respHead); err != nil {
		return
	}
	if len(respTrailing) > 0 {
		if _, err := clientConn.Write(respTrailing); err != nil {
			return
		}
	}
	if !isHTTP101ResponseHead(respHead) {
		closeWriteOrClose(backendConn)
		_, _ = io.Copy(clientConn, backendConn)
		return
	}

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		_, _ = io.Copy(backendConn, clientConn)
		closeWriteOrClose(backendConn)
		_ = backendConn.SetReadDeadline(time.Now().Add(5 * time.Second))
	}()
	go func() {
		defer wg.Done()
		_, _ = io.Copy(clientConn, backendConn)
		closeWriteOrClose(clientConn)
		_ = clientConn.SetReadDeadline(time.Now().Add(5 * time.Second))
	}()
	wg.Wait()
}

type closeWriter interface {
	CloseWrite() error
}

func closeWriteOrClose(conn net.Conn) {
	if cw, ok := conn.(closeWriter); ok {
		if err := cw.CloseWrite(); err == nil {
			return
		}
	}
	_ = conn.Close()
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
