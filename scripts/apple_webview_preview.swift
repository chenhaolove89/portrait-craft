// CI only. Exercise WebKit's own fetch timeout, CORS and image decoder using the
// desktop scheme. The caller uses a temporary engine and the repository portrait.
import AppKit
import WebKit

private func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

final class PreviewProbe: NSObject, WKURLSchemeHandler, WKNavigationDelegate {
    func webView(_ webView: WKWebView, start task: WKURLSchemeTask) {
        let data = Data("<!doctype html><body></body>".utf8)
        task.didReceive(URLResponse(url: task.request.url!, mimeType: "text/html",
                                    expectedContentLength: data.count, textEncodingName: "utf-8"))
        task.didReceive(data)
        task.didFinish()
    }

    func webView(_ webView: WKWebView, stop task: WKURLSchemeTask) {}

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        fail("Preview WebKit process exited")
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        fail(error.localizedDescription)
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        fail(error.localizedDescription)
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        let data = FileHandle.standardInput.readDataToEndOfFile()
        guard let args = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            fail("Invalid preview request")
        }
        // Use the same TypeScript module that the desktop client imports.
        let file = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
            .appendingPathComponent("macPreviewTransport.js")
        guard let transport = try? String(contentsOf: file, encoding: .utf8) else {
            fail("Missing compiled desktop transport")
        }
        let script = """
        const exports = {};
        \(transport)
        const start = performance.now();
        const base = "http://127.0.0.1:" + port;
        const url = base + route;
        const headers = {"Content-Type": "application/json"};
        if (typeof sessionHeader === "string") headers["X-Review-Admin-Token"] = sessionHeader;
        const init = {method: "POST", headers, body: JSON.stringify(payload)};
        if (!exports.usesMacPreviewTransport(url, init)) throw Error("Desktop transport was not selected");
        if (typeof compareIdle !== "undefined" && compareIdle) {
          const run = async fn => {
            try {
              const data = await (await fn(url, init)).json();
              return {completed: data.ok === true, milliseconds: performance.now() - start};
            } catch (error) {
              return {completed: false, error: String(error), milliseconds: performance.now() - start};
            }
          };
          const [control, candidate] = await Promise.all([run(fetch), run(exports.fetchEngineResponse)]);
          return {control, candidate};
        }
        const response = await exports.fetchEngineResponse(url, init);
        if (!response.ok) throw Error("Preview HTTP " + response.status);
        const {source_size, before, after, faces, roi_box, framed_size, full_resolution_roi} = await response.json();
        const sizes = await Promise.all([before, after].map(async path => {
          if (!path.startsWith("/api/preview/frame/")) throw Error("Invalid preview URL");
          const img = new Image();
          img.src = base + path;
          document.body.appendChild(img);
          await img.decode();
          return [img.naturalWidth, img.naturalHeight];
        }));
        return {source_size, before, after, faces, roi_box, framed_size, full_resolution_roi,
          webkit: {page: location.href, sizes, milliseconds: performance.now() - start, transport: "desktop"}};
        """
        webView.callAsyncJavaScript(script, arguments: args, in: nil, in: .page) { result in
            do {
                let data = try JSONSerialization.data(withJSONObject: result.get())
                FileHandle.standardOutput.write(data)
                exit(0)
            } catch {
                let reason = (error as NSError).userInfo["WKJavaScriptExceptionMessage"] as? String
                fail("WebKit preview failed: " + (reason ?? error.localizedDescription))
            }
        }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
let probe = PreviewProbe()
let config = WKWebViewConfiguration()
config.websiteDataStore = .nonPersistent()
config.setURLSchemeHandler(probe, forURLScheme: "tauri")
let view = WKWebView(frame: NSRect(x: 0, y: 0, width: 1440, height: 900), configuration: config)
view.navigationDelegate = probe
view.load(URLRequest(url: URL(string: "tauri://localhost/")!))
app.run()
