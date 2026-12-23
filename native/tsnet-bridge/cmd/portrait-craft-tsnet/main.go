package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/chenhaolove89/portrait-craft/native/tsnet-bridge/internal/host"
	"github.com/chenhaolove89/portrait-craft/native/tsnet-bridge/internal/policy"
)

const sidecarVersion = "0.4.1-beta.6"

type readyHandshake struct {
	ControlURL string `json:"controlUrl"`
	PID        int    `json:"pid"`
	Version    string `json:"version"`
}

func main() {
	var (
		stateDir      = flag.String("state-dir", "", "Directory for persistent tsnet state and config")
		configPath    = flag.String("config-path", "", "Explicit path to portrait-tsnet-host.json")
		backendAddr   = flag.String("backend-addr", "127.0.0.1:8765", "Local loopback Python backend host:port")
		controlSecret = flag.String("control-secret", "", "Shared secret required in X-Control-Secret (or PORTRAIT_CRAFT_TSNET_SECRET env)")
		watchStdin    = flag.Bool("watch-stdin", true, "Exit cleanly if parent process closes stdin pipe")
		selfTest      = flag.Bool("self-test", false, "Run non-network smoke self-test and exit")
	)
	flag.Parse()

	secret := strings.TrimSpace(*controlSecret)
	if secret == "" {
		secret = strings.TrimSpace(os.Getenv("PORTRAIT_CRAFT_TSNET_SECRET"))
	}

	if *selfTest {
		if err := runSelfTest(*stateDir, *backendAddr); err != nil {
			fmt.Fprintf(os.Stderr, "self-test failed: %v\n", err)
			os.Exit(1)
		}
		fmt.Println(`{"ok":true,"version":"` + sidecarVersion + `"}`)
		return
	}

	node, err := host.NewHostNode(host.Options{
		StateDir:      *stateDir,
		ConfigPath:    *configPath,
		BackendAddr:   *backendAddr,
		ControlSecret: secret,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to initialize tsnet host node: %v\n", err)
		os.Exit(1)
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to bind local control port: %v\n", err)
		os.Exit(1)
	}

	shutdownCh := make(chan struct{}, 1)
	baseHandler := node.ControlHandler()
	wrappedHandler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rec := &statusRecorder{ResponseWriter: w, status: http.StatusOK}
		baseHandler.ServeHTTP(rec, r)
		if r.URL.Path == "/control/shutdown" && r.Method == http.MethodPost && rec.status == http.StatusOK {
			select {
			case shutdownCh <- struct{}{}:
			default:
			}
		}
	})

	ctrlSrv := &http.Server{
		Handler:           wrappedHandler,
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		_ = ctrlSrv.Serve(ln)
	}()

	handshake := readyHandshake{
		ControlURL: "http://" + ln.Addr().String(),
		PID:        os.Getpid(),
		Version:    sidecarVersion,
	}
	line, _ := json.Marshal(handshake)
	fmt.Println(string(line))
	_ = os.Stdout.Sync()

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)

	if *watchStdin {
		go func() {
			_, _ = io.Copy(io.Discard, os.Stdin)
			select {
			case shutdownCh <- struct{}{}:
			default:
			}
		}()
	}

	select {
	case <-sigCh:
	case <-shutdownCh:
	}

	node.Stop()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	_ = ctrlSrv.Shutdown(ctx)
	cancel()
}

func runSelfTest(stateDir, backendAddr string) error {
	dir := stateDir
	if dir == "" {
		tmp, err := os.MkdirTemp("", "pc-tsnet-selftest-*")
		if err != nil {
			return err
		}
		defer os.RemoveAll(tmp)
		dir = tmp
	}
	node, err := host.NewHostNode(host.Options{
		StateDir:      dir,
		BackendAddr:   backendAddr,
		ControlSecret: "selftest_secret_0123456789",
	})
	if err != nil {
		return err
	}
	st := node.Status(context.Background())
	if len(st.AccessToken) < policy.MinTokenLen {
		return fmt.Errorf("unexpected short token length %d", len(st.AccessToken))
	}
	if !policy.IsAllowedMobileRoute(http.MethodPost, "/api/remote/upload/init", "/api/remote/upload/init", false) {
		return fmt.Errorf("chunked upload init route should be allowed")
	}
	if policy.IsAllowedMobileRoute(http.MethodPost, "/editor/open", "/editor/open", false) {
		return fmt.Errorf("desktop /editor/open route must be denied")
	}
	return nil
}

type statusRecorder struct {
	http.ResponseWriter
	status int
}

func (r *statusRecorder) WriteHeader(code int) {
	r.status = code
	r.ResponseWriter.WriteHeader(code)
}

func (r *statusRecorder) Unwrap() http.ResponseWriter {
	return r.ResponseWriter
}

