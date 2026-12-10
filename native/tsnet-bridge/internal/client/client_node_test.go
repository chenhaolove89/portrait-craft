package client

import (
	"bufio"
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"testing"

	"github.com/chenhaolove89/portrait-craft/native/tsnet-bridge/internal/policy"
	"tailscale.com/ipn/ipnstate"
	"tailscale.com/types/key"
)

func TestValidateTarget(t *testing.T) {
	h, p, err := ValidateTarget("100.88.12.34", 8765)
	if err != nil || h != "100.88.12.34" || p != 8765 {
		t.Fatalf("unexpected result: host=%q port=%d err=%v", h, p, err)
	}
	h2, p2, err := ValidateTarget("http://portrait-pc.tail123.ts.net:9000/", 0)
	if err != nil || h2 != "portrait-pc.tail123.ts.net" || p2 != 9000 {
		t.Fatalf("unexpected url parse: host=%q port=%d err=%v", h2, p2, err)
	}
	if _, _, err := ValidateTarget("", 8765); err == nil {
		t.Fatalf("expected error for empty target host")
	}
}

func TestFindTargetPeerAndClassifyRoute(t *testing.T) {
	ip := netip.MustParseAddr("100.90.10.22")
	directPeer := &ipnstate.PeerStatus{
		HostName:     "studio-pc",
		DNSName:      "studio-pc.tail99.ts.net.",
		TailscaleIPs: []netip.Addr{ip},
		CurAddr:      "114.22.10.5:41641",
		Relay:        "hkg",
	}
	derpPeer := &ipnstate.PeerStatus{
		HostName:     "studio-pc",
		DNSName:      "studio-pc.tail99.ts.net.",
		TailscaleIPs: []netip.Addr{ip},
		CurAddr:      "",
		Relay:        "hkg",
	}

	st := &ipnstate.Status{
		Peer: map[key.NodePublic]*ipnstate.PeerStatus{
			key.NewNode().Public(): directPeer,
		},
	}

	found, foundIP := FindTargetPeer(st, "100.90.10.22")
	if found == nil || foundIP != ip {
		t.Fatalf("expected peer lookup by IP to succeed")
	}
	mode, derp, remote := ClassifyPeerRoute(found)
	if mode != "tailscale_p2p" || remote != "114.22.10.5:41641" || derp != "" {
		t.Fatalf("expected tailscale_p2p, got mode=%q derp=%q remote=%q", mode, derp, remote)
	}

	mode2, derp2, remote2 := ClassifyPeerRoute(derpPeer)
	if mode2 != "tailscale_derp" || derp2 != "HKG" || remote2 != "" {
		t.Fatalf("expected tailscale_derp HKG, got mode=%q derp=%q remote=%q", mode2, derp2, remote2)
	}

	foundByDNS, _ := FindTargetPeer(st, "studio-pc.tail99.ts.net")
	if foundByDNS == nil {
		t.Fatalf("expected peer lookup by MagicDNS to succeed")
	}
}

func TestLoopbackProxyEndToEndWithMobileGateway(t *testing.T) {
	const token = "portrait_craft_e2e_tsnet_token_0123456789abcdef"

	// Mock Python workstation backend.
	pyBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get(policy.ClientScopeHeader) != policy.ClientScopeValue {
			http.Error(w, "missing mobile-p2p scope", http.StatusForbidden)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"hostname":"Studio-RTX4090"}`))
	}))
	defer pyBackend.Close()

	// Mock Desktop tsnet MobileGateway.
	gw, err := policy.NewMobileGateway(policy.GatewayConfig{
		BackendAddr: pyBackend.Listener.Addr().String(),
		TokenSource: func() string { return token },
	})
	if err != nil {
		t.Fatalf("NewMobileGateway: %v", err)
	}
	desktopGateway := httptest.NewServer(gw)
	defer desktopGateway.Close()

	// Mobile loopback proxy dialing the desktop gateway via custom DialFunc.
	dialFn := func(ctx context.Context, network, _ string) (net.Conn, error) {
		var d net.Dialer
		return d.DialContext(ctx, network, desktopGateway.Listener.Addr().String())
	}
	proxyHandler, err := NewLoopbackProxyHandler("100.88.12.34:8765", token, dialFn)
	if err != nil {
		t.Fatalf("NewLoopbackProxyHandler: %v", err)
	}
	mobileProxy := httptest.NewServer(proxyHandler)
	defer mobileProxy.Close()

	// 1. Mobile WebView hits allowed route without even manually sending token -> proxy injects it -> 200 OK.
	resp, err := http.Get(mobileProxy.URL + "/api/remote/node-info")
	if err != nil {
		t.Fatalf("GET through mobile proxy: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d body=%s", resp.StatusCode, string(body))
	}

	// 2. Mobile WebView attempts out-of-scope desktop management route -> desktop gateway rejects 403!
	badResp, err := http.Post(mobileProxy.URL+"/editor/open", "application/json", nil)
	if err != nil {
		t.Fatalf("POST /editor/open through proxy: %v", err)
	}
	badResp.Body.Close()
	if badResp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 Forbidden for /editor/open, got %d", badResp.StatusCode)
	}

	// 3. WebSocket passthrough sanity check.
	wsBackendLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen mock ws: %v", err)
	}
	defer wsBackendLn.Close()
	go func() {
		conn, err := wsBackendLn.Accept()
		if err != nil {
			return
		}
		defer conn.Close()
		br := bufio.NewReader(conn)
		req, err := http.ReadRequest(br)
		if err != nil {
			return
		}
		if req.Header.Get("X-Review-Admin-Token") != token {
			_, _ = io.WriteString(conn, "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
			return
		}
		_, _ = io.WriteString(conn, "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
		_, _ = io.Copy(conn, br)
	}()

	wsProxyHandler, err := NewLoopbackProxyHandler("100.88.12.34:8765", token, func(ctx context.Context, network, _ string) (net.Conn, error) {
		var d net.Dialer
		return d.DialContext(ctx, network, wsBackendLn.Addr().String())
	})
	if err != nil {
		t.Fatalf("ws proxy handler: %v", err)
	}
	wsProxy := httptest.NewServer(wsProxyHandler)
	defer wsProxy.Close()

	c, err := net.Dial("tcp", wsProxy.Listener.Addr().String())
	if err != nil {
		t.Fatalf("dial ws proxy: %v", err)
	}
	defer c.Close()
	_, _ = io.WriteString(c, "GET /ws/tether/s1 HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
	br := bufio.NewReader(c)
	wsResp, err := http.ReadResponse(br, nil)
	if err != nil {
		t.Fatalf("read ws handshake: %v", err)
	}
	if wsResp.StatusCode != http.StatusSwitchingProtocols {
		t.Fatalf("expected 101, got %d", wsResp.StatusCode)
	}
}
