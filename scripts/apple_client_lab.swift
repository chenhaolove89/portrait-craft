// Run a bundled TypeScript scenario in the same origin and JS engine as the desktop UI.
import AppKit
import WebKit

private func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

final class ClientProbe: NSObject, WKURLSchemeHandler, WKNavigationDelegate {
    func webView(_ webView: WKWebView, start task: WKURLSchemeTask) {
        let body = Data("<!doctype html><body></body>".utf8)
        task.didReceive(URLResponse(url: task.request.url!, mimeType: "text/html",
                                    expectedContentLength: body.count, textEncodingName: "utf-8"))
        task.didReceive(body)
        task.didFinish()
    }

    func webView(_ webView: WKWebView, stop task: WKURLSchemeTask) {}

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        fail("Client WebKit process exited")
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        fail("Client navigation failed")
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        fail("Client navigation failed")
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        let data = FileHandle.standardInput.readDataToEndOfFile()
        let script = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
            .appendingPathComponent("client.js")
        guard let args = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let js = try? String(contentsOf: script, encoding: .utf8) else {
            fail("Missing client script or trial")
        }
        webView.callAsyncJavaScript(js + "\nreturn await EditorLab.measure(trial);",
                                     arguments: ["trial": args], in: nil, in: .page) { result in
            do {
                let data = try JSONSerialization.data(withJSONObject: result.get())
                FileHandle.standardOutput.write(data)
                exit(0)
            } catch {
                let reason = (error as NSError).userInfo["WKJavaScriptExceptionMessage"] as? String
                fail("Desktop client scenario failed: " + (reason ?? error.localizedDescription))
            }
        }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
let probe = ClientProbe()
let config = WKWebViewConfiguration()
config.websiteDataStore = .nonPersistent()
config.setURLSchemeHandler(probe, forURLScheme: "tauri")
let view = WKWebView(frame: NSRect(x: 0, y: 0, width: 1440, height: 900), configuration: config)
view.navigationDelegate = probe
view.load(URLRequest(url: URL(string: "tauri://localhost/")!))
app.run()
