package policy

import (
	"bufio"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestIsAllowedMobileRoute(t *testing.T) {
	allowed := []struct {
		method string
		path   string
		ws     bool
	}{
		{"GET", "/health", false},
		{"GET", "/api/remote/node-info", false},
		{"GET", "/api/remote/presets/v2", false},
		{"OPTIONS", "/api/remote/presets/v2", false},
		{"POST", "/api/remote/upload", false},
		{"POST", "/api/remote/upload/init", false},
		{"PUT", "/api/remote/upload/up_abc123-01/chunk", false},
		{"POST", "/api/remote/upload/up_abc123-01/complete", false},
		{"POST", "/api/remote/preview-webp", false},
		{"POST", "/api/remote/render-download", false},
		{"POST", "/api/remote/tether/start", false},
		{"POST", "/api/remote/projects/sync", false},
		{"POST", "/api/remote/projects/0123456789abcdef/ingest", false},
		{"OPTIONS", "/api/remote/projects/sync", false},
		{"OPTIONS", "/api/remote/projects/0123456789abcdef/ingest", false},
		{"POST", "/inspect", false},
		{"DELETE", "/api/remote/tether/sessions/live_9f8a12", false},
		{"OPTIONS", "/api/remote/upload/init", false},
		{"OPTIONS", "/api/remote/upload/up_abc123/chunk", false},
		{"OPTIONS", "/api/remote/upload/up_abc123/complete", false},
		{"GET", "/ws/tether/sess_01", true},
	}

	for _, tc := range allowed {
		if !IsAllowedMobileRoute(tc.method, tc.path, tc.path, tc.ws) {
			t.Errorf("expected route %s %s (ws=%v) to be ALLOWED", tc.method, tc.path, tc.ws)
		}
	}

	denied := []struct {
		method string
		path   string
		raw    string
		ws     bool
	}{
		{"POST", "/editor/open", "/editor/open", false},
		{"GET", "/api/remote/pairing-info", "/api/remote/pairing-info", false},
		{"GET", "/ws/agent", "/ws/agent", true},
		{"POST", "/batch", "/batch", false},
		{"GET", "/projects", "/projects", false},
		{"POST", "/projects", "/projects", false},
		{"DELETE", "/projects/0123456789abcdef", "/projects/0123456789abcdef", false},
		{"POST", "/api/remote/projects/../../etc/ingest", "/api/remote/projects/../../etc/ingest", false},
		{"GET", "/collaboration/sessions", "/collaboration/sessions", false},
		{"GET", "/presets", "/presets", false},
		{"POST", "/api/presets/v2", "/api/presets/v2", false},
		{"DELETE", "/api/presets/v2/user:scene:demo", "/api/presets/v2/user:scene:demo", false},
		{"POST", "/api/presets/import", "/api/presets/import", false},
		{"GET", "/api/remote/../editor/open", "/api/remote/../editor/open", false},
		{"GET", "/api/remote/node-info", "/api/remote/%2e%2e/editor/open", false},
		{"DELETE", "/api/remote/tether/sessions/../../etc", "/api/remote/tether/sessions/../../etc", false},
		{"PUT", "/api/remote/upload/bad%2fid/chunk", "/api/remote/upload/bad%2fid/chunk", false},
		{"POST", "/api/remote/upload//complete", "/api/remote/upload//complete", false},
		{"GET", "/ws/tether/sess_01", "/ws/tether/sess_01", false}, // non-WS GET to ws endpoint rejected
		{"POST", "/ws/tether/sess_01", "/ws/tether/sess_01", true}, // WS must be GET
	}

	for _, tc := range denied {
		if IsAllowedMobileRoute(tc.method, tc.path, tc.raw, tc.ws) {
			t.Errorf("expected route %s %s (raw=%s ws=%v) to be DENIED", tc.method, tc.path, tc.raw, tc.ws)
		}
	}
}

func TestMobileGatewayAuthAllowlistAndScopeHeader(t *testing.T) {
	const validToken = "portrait_craft_secret_session_token_0123456789ab"

	var lastScopeHeader string
	var lastPath string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		lastScopeHeader = r.Header.Get(ClientScopeHeader)
		lastPath = r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer backend.Close()

	metrics := &Metrics{}
	gw, err := NewMobileGateway(GatewayConfig{
		BackendAddr: backend.Listener.Addr().String(),
		TokenSource: func() string { return validToken },
		Metrics:     metrics,
	})
	if err != nil {
		t.Fatalf("NewMobileGateway failed: %v", err)
	}

	gatewaySrv := httptest.NewServer(gw)
	defer gatewaySrv.Close()

	// 1. Valid token + allowed route + spoofed scope header -> 200 OK & header overwritten.
	req, _ := http.NewRequest(http.MethodGet, gatewaySrv.URL+"/api/remote/node-info", nil)
	req.Header.Set("X-Review-Admin-Token", validToken)
	req.Header.Set(ClientScopeHeader, "desktop-admin-spoof")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("valid request failed: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d", resp.StatusCode)
	}
	if lastScopeHeader != ClientScopeValue {
		t.Fatalf("expected %s=%q, got %q", ClientScopeHeader, ClientScopeValue, lastScopeHeader)
	}
	if lastPath != "/api/remote/node-info" {
		t.Fatalf("unexpected backend path %q", lastPath)
	}

	// 2. Bearer token + chunked upload route -> 200 OK.
	req2, _ := http.NewRequest(http.MethodPut, gatewaySrv.URL+"/api/remote/upload/up_12345/chunk?index=0", strings.NewReader("rawbytes"))
	req2.Header.Set("Authorization", "Bearer "+validToken)
	resp2, err := http.DefaultClient.Do(req2)
	if err != nil {
		t.Fatalf("chunk upload request failed: %v", err)
	}
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 OK on chunk upload, got %d", resp2.StatusCode)
	}

	// 3. Missing token -> 403 Forbidden.
	resp3, err := http.Get(gatewaySrv.URL + "/health")
	if err != nil {
		t.Fatalf("missing-token request failed: %v", err)
	}
	resp3.Body.Close()
	if resp3.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 for missing token, got %d", resp3.StatusCode)
	}

	// 4. Wrong token -> 403 Forbidden.
	req4, _ := http.NewRequest(http.MethodGet, gatewaySrv.URL+"/health", nil)
	req4.Header.Set("X-Review-Admin-Token", "wrong_token_00000000000000000000000000000000000")
	resp4, err := http.DefaultClient.Do(req4)
	if err != nil {
		t.Fatalf("wrong-token request failed: %v", err)
	}
	resp4.Body.Close()
	if resp4.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 for wrong token, got %d", resp4.StatusCode)
	}

	// 5. Valid token + forbidden desktop routes -> 403 Forbidden (never hits backend).
	forbiddenTargets := []struct {
		method string
		path   string
	}{
		{http.MethodPost, "/editor/open"},
		{http.MethodGet, "/api/remote/pairing-info"},
		{http.MethodPost, "/batch"},
		{http.MethodGet, "/collaboration/sessions"},
	}
	for _, ft := range forbiddenTargets {
		r, _ := http.NewRequest(ft.method, gatewaySrv.URL+ft.path, nil)
		r.Header.Set("X-Review-Admin-Token", validToken)
		res, err := http.DefaultClient.Do(r)
		if err != nil {
			t.Fatalf("forbidden route request %s failed: %v", ft.path, err)
		}
		res.Body.Close()
		if res.StatusCode != http.StatusForbidden {
			t.Fatalf("expected 403 for %s %s, got %d", ft.method, ft.path, res.StatusCode)
		}
	}

	snap := metrics.Snapshot()
	if snap.AuthenticatedRequests != 2 {
		t.Fatalf("expected 2 authenticated requests, got %d", snap.AuthenticatedRequests)
	}
	if snap.RejectedAttempts != 6 {
		t.Fatalf("expected 6 rejected attempts, got %d", snap.RejectedAttempts)
	}
}

func TestMobileGatewayWebSocketPassthroughAndDenyAgentWS(t *testing.T) {
	const validToken = "portrait_craft_ws_secret_token_0123456789abcdef"

	// Raw TCP echo server simulating WebSocket handshake + bidirectional frames.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen mock ws backend: %v", err)
	}
	defer ln.Close()

	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			go func(c net.Conn) {
				defer c.Close()
				br := bufio.NewReader(c)
				req, err := http.ReadRequest(br)
				if err != nil {
					return
				}
				scope := req.Header.Get(ClientScopeHeader)
				_, _ = io.WriteString(c, "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nX-Seen-Scope: "+scope+"\r\n\r\n")
				_, _ = io.Copy(c, br)
			}(conn)
		}
	}()

	gw, err := NewMobileGateway(GatewayConfig{
		BackendAddr: ln.Addr().String(),
		TokenSource: func() string { return validToken },
	})
	if err != nil {
		t.Fatalf("NewMobileGateway: %v", err)
	}
	srv := httptest.NewServer(gw)
	defer srv.Close()

	// 1. Allowed /ws/tether/<id> with query admin_token -> 101 + echo frame.
	conn, err := net.Dial("tcp", srv.Listener.Addr().String())
	if err != nil {
		t.Fatalf("dial gateway: %v", err)
	}
	defer conn.Close()

	_, _ = io.WriteString(conn, "GET /ws/tether/live_01?admin_token="+validToken+" HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n")
	br := bufio.NewReader(conn)
	resp, err := http.ReadResponse(br, nil)
	if err != nil {
		t.Fatalf("read ws handshake response: %v", err)
	}
	if resp.StatusCode != http.StatusSwitchingProtocols {
		t.Fatalf("expected 101 Switching Protocols, got %d", resp.StatusCode)
	}
	if got := resp.Header.Get("X-Seen-Scope"); got != ClientScopeValue {
		t.Fatalf("expected X-Seen-Scope=%q, got %q", ClientScopeValue, got)
	}
	_, _ = io.WriteString(conn, "ping-frame")
	buf := make([]byte, len("ping-frame"))
	if _, err := io.ReadFull(br, buf); err != nil {
		t.Fatalf("read echoed ws bytes: %v", err)
	}
	if string(buf) != "ping-frame" {
		t.Fatalf("unexpected echoed payload %q", string(buf))
	}

	// 2. Denied /ws/agent even with valid token -> 403 Forbidden.
	badConn, err := net.Dial("tcp", srv.Listener.Addr().String())
	if err != nil {
		t.Fatalf("dial gateway for /ws/agent: %v", err)
	}
	defer badConn.Close()
	_, _ = io.WriteString(badConn, "GET /ws/agent?admin_token="+validToken+" HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n")
	badStatus, err := ReadHTTPStatusCode(bufio.NewReader(badConn))
	if err != nil {
		t.Fatalf("read /ws/agent response: %v", err)
	}
	if badStatus != http.StatusForbidden {
		t.Fatalf("expected 403 on /ws/agent, got %d", badStatus)
	}
}

func TestMobileGatewayUpstreamAdminTokenRewrite(t *testing.T) {
	const phoneEnvToken = "phone_env_pairing_token_0123456789abcdef"
	const managedSessionToken = "managed_ephemeral_backend_session_token_9876543210"

	// 1. HTTP upstream rewrite check: phone authenticates with phoneEnvToken,
	// backend must receive managedSessionToken in X-Review-Admin-Token.
	httpBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Upstream-Token", r.Header.Get("X-Review-Admin-Token"))
		w.Header().Set("X-Upstream-Scope", r.Header.Get(ClientScopeHeader))
		w.WriteHeader(http.StatusOK)
	}))
	defer httpBackend.Close()

	httpGw, err := NewMobileGateway(GatewayConfig{
		BackendAddr:         httpBackend.Listener.Addr().String(),
		TokenSource:         func() string { return phoneEnvToken },
		UpstreamTokenSource: func() string { return managedSessionToken },
	})
	if err != nil {
		t.Fatalf("NewMobileGateway http: %v", err)
	}
	httpSrv := httptest.NewServer(httpGw)
	defer httpSrv.Close()

	req, _ := http.NewRequest(http.MethodGet, httpSrv.URL+"/health", nil)
	req.Header.Set("X-Review-Admin-Token", phoneEnvToken)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("http request through gateway failed: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d", resp.StatusCode)
	}
	if got := resp.Header.Get("X-Upstream-Token"); got != managedSessionToken {
		t.Fatalf("expected upstream X-Review-Admin-Token=%q, got %q", managedSessionToken, got)
	}
	if got := resp.Header.Get("X-Upstream-Scope"); got != ClientScopeValue {
		t.Fatalf("expected upstream scope=%q, got %q", ClientScopeValue, got)
	}

	// 2. WebSocket upstream rewrite check.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen ws backend: %v", err)
	}
	defer ln.Close()
	go func() {
		conn, err := ln.Accept()
		if err != nil {
			return
		}
		defer conn.Close()
		br := bufio.NewReader(conn)
		r, err := http.ReadRequest(br)
		if err != nil {
			return
		}
		_, _ = io.WriteString(conn, "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nX-Upstream-Token: "+r.Header.Get("X-Review-Admin-Token")+"\r\n\r\n")
	}()

	wsGw, err := NewMobileGateway(GatewayConfig{
		BackendAddr:         ln.Addr().String(),
		TokenSource:         func() string { return phoneEnvToken },
		UpstreamTokenSource: func() string { return managedSessionToken },
	})
	if err != nil {
		t.Fatalf("NewMobileGateway ws: %v", err)
	}
	wsSrv := httptest.NewServer(wsGw)
	defer wsSrv.Close()

	conn, err := net.Dial("tcp", wsSrv.Listener.Addr().String())
	if err != nil {
		t.Fatalf("dial ws gateway: %v", err)
	}
	defer conn.Close()
	_, _ = io.WriteString(conn, "GET /ws/tether/live_02?admin_token="+phoneEnvToken+" HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n")
	wsResp, err := http.ReadResponse(bufio.NewReader(conn), nil)
	if err != nil {
		t.Fatalf("read ws response: %v", err)
	}
	if wsResp.StatusCode != http.StatusSwitchingProtocols {
		t.Fatalf("expected 101, got %d", wsResp.StatusCode)
	}
	if got := wsResp.Header.Get("X-Upstream-Token"); got != managedSessionToken {
		t.Fatalf("expected ws upstream X-Review-Admin-Token=%q, got %q", managedSessionToken, got)
	}
}

func TestMobileGatewayBlocksWebSocketSmuggling(t *testing.T) {
	const validToken = "portrait_craft_smuggle_guard_token_0123456789"

	var smuggledSeen atomic.Bool
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen backend: %v", err)
	}
	defer ln.Close()
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			go func(conn net.Conn) {
				defer conn.Close()
				br := bufio.NewReader(conn)
				req1, err := http.ReadRequest(br)
				if err != nil {
					return
				}
				_ = req1.Body.Close()
				// Backend rejects upgrade with 400 (non-101) while keeping connection open.
				_, _ = io.WriteString(conn, "HTTP/1.1 400 Bad Request\r\nContent-Length: 4\r\n\r\nnope")
				// If the gateway still forwarded a second HTTP request, flag smuggling!
				_ = conn.SetReadDeadline(time.Now().Add(200 * time.Millisecond))
				if req2, err := http.ReadRequest(br); err == nil {
					if req2.URL.Path == "/editor/open" {
						smuggledSeen.Store(true)
					}
					_ = req2.Body.Close()
				}
			}(c)
		}
	}()

	gw, err := NewMobileGateway(GatewayConfig{
		BackendAddr: ln.Addr().String(),
		TokenSource: func() string { return validToken },
	})
	if err != nil {
		t.Fatalf("NewMobileGateway: %v", err)
	}
	srv := httptest.NewServer(gw)
	defer srv.Close()

	// 1. Malformed upgrade (Connection: keep-alive, missing Sec-WebSocket-Key) -> 400 before backend.
	c1, err := net.Dial("tcp", srv.Listener.Addr().String())
	if err != nil {
		t.Fatalf("dial c1: %v", err)
	}
	defer c1.Close()
	_, _ = io.WriteString(c1,
		"GET /ws/tether/s1 HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Review-Admin-Token: "+validToken+
			"\r\nUpgrade: websocket\r\nConnection: keep-alive\r\n\r\n"+
			"POST /editor/open HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n")
	code1, err := ReadHTTPStatusCode(bufio.NewReader(c1))
	if err != nil {
		t.Fatalf("read c1 status: %v", err)
	}
	if code1 != http.StatusBadRequest {
		t.Fatalf("expected 400 for malformed WS upgrade, got %d", code1)
	}

	// 2. Valid WS headers + pipelined smuggled request in same packet -> 400 before backend.
	c2, err := net.Dial("tcp", srv.Listener.Addr().String())
	if err != nil {
		t.Fatalf("dial c2: %v", err)
	}
	defer c2.Close()
	_, _ = io.WriteString(c2,
		"GET /ws/tether/s2 HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Review-Admin-Token: "+validToken+
			"\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"+
			"POST /editor/open HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n")
	code2, err := ReadHTTPStatusCode(bufio.NewReader(c2))
	if err != nil {
		t.Fatalf("read c2 status: %v", err)
	}
	if code2 != http.StatusBadRequest {
		t.Fatalf("expected 400 for pipelined pre-101 bytes, got %d", code2)
	}

	// 3. Valid WS headers, backend returns non-101 (400), client then sends smuggled HTTP request
	//    -> gateway must NOT forward post-400 client bytes to backend.
	c3, err := net.Dial("tcp", srv.Listener.Addr().String())
	if err != nil {
		t.Fatalf("dial c3: %v", err)
	}
	defer c3.Close()
	_, _ = io.WriteString(c3,
		"GET /ws/tether/s3 HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Review-Admin-Token: "+validToken+
			"\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n")
	code3, err := ReadHTTPStatusCode(bufio.NewReader(c3))
	if err != nil {
		t.Fatalf("read c3 status: %v", err)
	}
	if code3 != http.StatusBadRequest {
		t.Fatalf("expected proxied 400 from backend, got %d", code3)
	}
	_, _ = io.WriteString(c3, "POST /editor/open HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n")
	time.Sleep(150 * time.Millisecond)

	if smuggledSeen.Load() {
		t.Fatalf("smuggled /editor/open request reached backend through rejected WebSocket upgrade")
	}
}

func TestMobileGatewayDynamicBackendAndTokenHotSwap(t *testing.T) {
	const mobileToken = "mobile_pairing_secret_token_0123456789abcdef"

	backend1 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Review-Admin-Token") != "upstream_tok_v1" {
			http.Error(w, "bad token v1", http.StatusForbidden)
			return
		}
		_, _ = io.WriteString(w, `{"backend":"v1"}`)
	}))
	defer backend1.Close()

	backend2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Review-Admin-Token") != "upstream_tok_v2" {
			http.Error(w, "bad token v2", http.StatusForbidden)
			return
		}
		_, _ = io.WriteString(w, `{"backend":"v2"}`)
	}))
	defer backend2.Close()

	var currentAddr atomic.Value
	var currentUpstream atomic.Value
	currentAddr.Store(backend1.Listener.Addr().String())
	currentUpstream.Store("upstream_tok_v1")

	gw, err := NewMobileGateway(GatewayConfig{
		BackendAddr: backend1.Listener.Addr().String(),
		BackendAddrSource: func() string {
			return currentAddr.Load().(string)
		},
		TokenSource: func() string { return mobileToken },
		UpstreamTokenSource: func() string {
			return currentUpstream.Load().(string)
		},
	})
	if err != nil {
		t.Fatalf("NewMobileGateway: %v", err)
	}
	srv := httptest.NewServer(gw)
	defer srv.Close()

	req1, _ := http.NewRequest(http.MethodGet, srv.URL+"/health", nil)
	req1.Header.Set("X-Review-Admin-Token", mobileToken)
	res1, err := http.DefaultClient.Do(req1)
	if err != nil {
		t.Fatalf("req1 failed: %v", err)
	}
	b1, _ := io.ReadAll(res1.Body)
	res1.Body.Close()
	if res1.StatusCode != http.StatusOK || !strings.Contains(string(b1), `"v1"`) {
		t.Fatalf("expected v1 200 OK, got %d %s", res1.StatusCode, string(b1))
	}

	// Simulate managed desktop backend restart on a brand-new port & ephemeral token.
	currentAddr.Store(backend2.Listener.Addr().String())
	currentUpstream.Store("upstream_tok_v2")
	gw.CloseIdleConnections()

	req2, _ := http.NewRequest(http.MethodGet, srv.URL+"/health", nil)
	req2.Header.Set("X-Review-Admin-Token", mobileToken)
	res2, err := http.DefaultClient.Do(req2)
	if err != nil {
		t.Fatalf("req2 failed: %v", err)
	}
	b2, _ := io.ReadAll(res2.Body)
	res2.Body.Close()
	if res2.StatusCode != http.StatusOK || !strings.Contains(string(b2), `"v2"`) {
		t.Fatalf("expected v2 200 OK after hot-swap, got %d %s", res2.StatusCode, string(b2))
	}
}
