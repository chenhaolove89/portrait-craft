// Package tsnetbridge exports a flat, gomobile-compatible API compiled into
// `portrait_tsnet.aar` for Portrait Craft Mobile (Android arm64-v8a).
package tsnetbridge

import (
	"context"
	"encoding/json"
	"sync"
	"time"

	"github.com/chenhaolove89/portrait-craft/native/tsnet-bridge/internal/client"
)

const bridgeVersion = "0.4.1-beta.6"

var (
	globalMu   sync.Mutex
	globalNode = client.NewClientNode()
)

func marshalStatus(st client.ClientStatus, err error) string {
	if err != nil && st.LastError == "" {
		st.LastError = err.Error()
	}
	st.Available = true
	raw, mErr := json.Marshal(st)
	if mErr != nil {
		return `{"available":true,"active":false,"routeMode":"disconnected","lastError":"marshal status failed"}`
	}
	return string(raw)
}

// Version returns the embedded tsnet bridge version string.
func Version() string {
	return bridgeVersion
}

// StartClient starts the mobile embedded tsnet node and loopback HTTP/WS proxy
// from a JSON-encoded client.StartConfig payload. Returns a JSON ClientStatus.
func StartClient(configJSON string) string {
	var cfg client.StartConfig
	if err := json.Unmarshal([]byte(configJSON), &cfg); err != nil {
		return marshalStatus(client.ClientStatus{
			Available:    true,
			Active:       false,
			BackendState: "Error",
			RouteMode:    "disconnected",
			TailscaleIPs: []string{},
		}, err)
	}

	globalMu.Lock()
	node := globalNode
	globalMu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	st, err := node.Start(ctx, cfg)
	return marshalStatus(st, err)
}

// StopClient cleanly shuts down the active mobile tsnet node and loopback proxy.
func StopClient() string {
	globalMu.Lock()
	node := globalNode
	globalMu.Unlock()

	node.Stop()
	return marshalStatus(node.Status(context.Background()), nil)
}

// StatusJSON returns the current real-time status & path telemetry as JSON.
func StatusJSON() string {
	globalMu.Lock()
	node := globalNode
	globalMu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	return marshalStatus(node.Status(ctx), nil)
}

// NotifyNetworkChange notifies tsnet's netmon that Android switched networks
// (e.g. Wi-Fi <-> 4G/5G) so WireGuard endpoints and DERP links refresh promptly.
func NotifyNetworkChange() string {
	globalMu.Lock()
	node := globalNode
	globalMu.Unlock()

	node.NotifyNetworkChange()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	return marshalStatus(node.Status(ctx), nil)
}

// Logout logs out the current Tailscale identity and deletes stored node state.
func Logout() string {
	globalMu.Lock()
	node := globalNode
	globalMu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), 6*time.Second)
	defer cancel()
	return marshalStatus(node.Logout(ctx), nil)
}
