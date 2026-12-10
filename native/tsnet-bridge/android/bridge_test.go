package tsnetbridge

import (
	"encoding/json"
	"testing"

	"github.com/chenhaolove89/portrait-craft/native/tsnet-bridge/internal/client"
)

func TestAndroidBridgeStatusAndValidation(t *testing.T) {
	if Version() == "" {
		t.Fatalf("expected non-empty Version")
	}

	raw := StatusJSON()
	var st client.ClientStatus
	if err := json.Unmarshal([]byte(raw), &st); err != nil {
		t.Fatalf("unmarshal StatusJSON: %v (raw=%s)", err, raw)
	}
	if !st.Available || st.Active || st.RouteMode != "disconnected" {
		t.Fatalf("unexpected initial android bridge status: %+v", st)
	}

	bad := StartClient(`{"targetHost":"","token":"short"}`)
	var badSt client.ClientStatus
	if err := json.Unmarshal([]byte(bad), &badSt); err != nil {
		t.Fatalf("unmarshal invalid StartClient status: %v", err)
	}
	if badSt.Active || badSt.LastError == "" {
		t.Fatalf("expected validation error on invalid StartClient config: %+v", badSt)
	}

	// NotifyNetworkChange while idle must be safe and non-panicking.
	afterNotify := NotifyNetworkChange()
	if afterNotify == "" {
		t.Fatalf("expected JSON status from NotifyNetworkChange")
	}
}
