package host

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadOrCreateConfigPersistsAndRotatesToken(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "host.json")

	node, err := NewHostNode(Options{
		StateDir:      dir,
		ConfigPath:    cfgPath,
		BackendAddr:   "127.0.0.1:8765",
		ControlSecret: "local_ipc_secret_0123456789",
	})
	if err != nil {
		t.Fatalf("NewHostNode failed: %v", err)
	}

	st1 := node.Status(context.Background())
	if len(st1.AccessToken) != 48 {
		t.Fatalf("expected 48-char access token, got len=%d", len(st1.AccessToken))
	}
	if st1.Running {
		t.Fatalf("expected idle node before Start")
	}

	// Reload from disk -> same token preserved.
	reloaded, err := LoadOrCreateConfig(cfgPath)
	if err != nil {
		t.Fatalf("reload config failed: %v", err)
	}
	if reloaded.AccessToken != st1.AccessToken {
		t.Fatalf("expected persisted token %q, got %q", st1.AccessToken, reloaded.AccessToken)
	}

	// Rotate token -> new 48-char token persisted.
	st2, err := node.RotateToken(context.Background())
	if err != nil {
		t.Fatalf("RotateToken failed: %v", err)
	}
	if st2.AccessToken == st1.AccessToken || len(st2.AccessToken) != 48 {
		t.Fatalf("expected rotated 48-char token distinct from previous")
	}
}

func TestControlHandlerEnforcesLocalSecret(t *testing.T) {
	dir := t.TempDir()
	const secret = "super_secret_local_ipc_control_token_999"

	node, err := NewHostNode(Options{
		StateDir:      dir,
		BackendAddr:   "127.0.0.1:8765",
		ControlSecret: secret,
	})
	if err != nil {
		t.Fatalf("NewHostNode failed: %v", err)
	}

	srv := httptest.NewServer(node.ControlHandler())
	defer srv.Close()

	// 1. No secret -> 403 Forbidden.
	resNoAuth, err := http.Get(srv.URL + "/control/status")
	if err != nil {
		t.Fatalf("GET status without secret: %v", err)
	}
	resNoAuth.Body.Close()
	if resNoAuth.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 without secret, got %d", resNoAuth.StatusCode)
	}

	// 2. Wrong secret -> 403 Forbidden.
	reqBad, _ := http.NewRequest(http.MethodGet, srv.URL+"/control/status", nil)
	reqBad.Header.Set(ControlSecretHdr, "wrong-secret")
	resBad, err := http.DefaultClient.Do(reqBad)
	if err != nil {
		t.Fatalf("GET status with bad secret: %v", err)
	}
	resBad.Body.Close()
	if resBad.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 with wrong secret, got %d", resBad.StatusCode)
	}

	// 3. Valid secret -> 200 OK with valid HostStatus JSON.
	reqOK, _ := http.NewRequest(http.MethodGet, srv.URL+"/control/status", nil)
	reqOK.Header.Set(ControlSecretHdr, secret)
	resOK, err := http.DefaultClient.Do(reqOK)
	if err != nil {
		t.Fatalf("GET status with valid secret: %v", err)
	}
	defer resOK.Body.Close()
	if resOK.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 with valid secret, got %d", resOK.StatusCode)
	}
	var st HostStatus
	if err := json.NewDecoder(resOK.Body).Decode(&st); err != nil {
		t.Fatalf("decode HostStatus: %v", err)
	}
	if st.BackendState != "Stopped" || st.ListenPort != DefaultListenPort {
		t.Fatalf("unexpected status snapshot: %+v", st)
	}
}

func TestValidateControlURLAndSanitizeHostname(t *testing.T) {
	if got, err := ValidateControlURL(""); err != nil || got != "" {
		t.Fatalf("empty control URL should map to Tailscale cloud: got=%q err=%v", got, err)
	}
	if got, err := ValidateControlURL("https://hs.studio.example.com/"); err != nil || got != "https://hs.studio.example.com" {
		t.Fatalf("valid Headscale URL failed: got=%q err=%v", got, err)
	}
	if _, err := ValidateControlURL("ftp://bad.example.com"); err == nil {
		t.Fatalf("expected ftp scheme to be rejected")
	}
	if got := SanitizeHostname("Studio RTX_4090.local"); got != "studio-rtx-4090-local" {
		t.Fatalf("unexpected sanitized hostname: %q", got)
	}
}

func TestControlUpdateBackendInPlace(t *testing.T) {
	dir := t.TempDir()
	const secret = "control_update_backend_secret_123456"

	node, err := NewHostNode(Options{
		StateDir:           dir,
		BackendAddr:        "127.0.0.1:8765",
		UpstreamAdminToken: "initial_ephemeral_token",
		ControlSecret:      secret,
	})
	if err != nil {
		t.Fatalf("NewHostNode failed: %v", err)
	}
	srv := httptest.NewServer(node.ControlHandler())
	defer srv.Close()

	// Update backend address & upstream admin token via POST /control/update-backend.
	req, _ := http.NewRequest(
		http.MethodPost,
		srv.URL+"/control/update-backend",
		strings.NewReader(`{"backendAddr":"127.0.0.1:19876","upstreamAdminToken":"rotated_ephemeral_token"}`),
	)
	req.Header.Set(ControlSecretHdr, secret)
	req.Header.Set("Content-Type", "application/json")
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST /control/update-backend failed: %v", err)
	}
	var st HostStatus
	if err := json.NewDecoder(res.Body).Decode(&st); err != nil {
		res.Body.Close()
		t.Fatalf("decode response: %v", err)
	}
	res.Body.Close()
	if res.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d", res.StatusCode)
	}
	if st.BackendAddr != "127.0.0.1:19876" {
		t.Fatalf("expected updated BackendAddr 127.0.0.1:19876, got %q", st.BackendAddr)
	}
	if got := node.currentUpstreamToken(); got != "rotated_ephemeral_token" {
		t.Fatalf("expected rotated_ephemeral_token, got %q", got)
	}

	// Clearing upstream token explicitly resets it to empty string.
	clearReq, _ := http.NewRequest(
		http.MethodPost,
		srv.URL+"/control/update-backend",
		strings.NewReader(`{"backendAddr":"127.0.0.1:8765","clearUpstreamToken":true}`),
	)
	clearReq.Header.Set(ControlSecretHdr, secret)
	clearRes, err := http.DefaultClient.Do(clearReq)
	if err != nil {
		t.Fatalf("clear request failed: %v", err)
	}
	clearRes.Body.Close()
	if clearRes.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 OK on clear, got %d", clearRes.StatusCode)
	}
	if got := node.currentUpstreamToken(); got != "" {
		t.Fatalf("expected empty upstream token after clear, got %q", got)
	}

	// Invalid backendAddr must return 400 Bad Request.
	badReq, _ := http.NewRequest(
		http.MethodPost,
		srv.URL+"/control/update-backend",
		strings.NewReader(`{"backendAddr":"not-a-host-port"}`),
	)
	badReq.Header.Set(ControlSecretHdr, secret)
	badRes, err := http.DefaultClient.Do(badReq)
	if err != nil {
		t.Fatalf("bad request failed: %v", err)
	}
	badRes.Body.Close()
	if badRes.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected 400 Bad Request for malformed backendAddr, got %d", badRes.StatusCode)
	}
}

