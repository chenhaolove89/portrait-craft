// Render a production build in a private WKWebView. Only the Tauri IPC boundary
// is substituted. Capture our own view, never the Mac desktop or other windows.
import AppKit
import WebKit

private func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

private final class LabWindow: NSWindow {
    override var canBecomeKey: Bool { true }
}

final class Workbench: NSObject, WKURLSchemeHandler, WKNavigationDelegate, WKScriptMessageHandlerWithReply {
    let site: URL
    let output: URL
    var started = false
    let types = ["html": "text/html", "js": "text/javascript", "css": "text/css",
                 "json": "application/json", "svg": "image/svg+xml", "png": "image/png",
                 "webp": "image/webp", "jpg": "image/jpeg", "woff2": "font/woff2"]
    let shots = Set(["first", "settings", "ready", "gallery", "source", "preview", "failure",
                     "denoise-0", "denoise-100", "skin-0", "skin-100", "color-0", "color-100",
                     "brush-small", "brush-large", "expanded", "removed", "applied", "cleared",
                     "portrait-base", "white-low", "white-high", "smooth-low", "smooth-high", "white-final", "white-auto"])
    private typealias Reply = (Any?, String?) -> Void
    private var releaseHeld: ((@escaping Reply) -> Void)?
    private var dragging = false
    private let heldShots = Set(["white", "smooth", "gray", "texture", "warmth", "highlight", "shadow", "unify", "repeat", "auto"]
        .flatMap { [$0 + "-low-held", $0 + "-high-held"] })

    init(site: URL, output: URL) {
        self.site = site.resolvingSymlinksInPath()
        self.output = output
    }

    func webView(_ webView: WKWebView, start task: WKURLSchemeTask) {
        guard let url = task.request.url, url.host == "localhost" else {
            task.didFailWithError(URLError(.badURL))
            return
        }
        let rel = url.path == "/" ? "index.html" : String(url.path.dropFirst())
        let file = site.appendingPathComponent(rel).standardizedFileURL.resolvingSymlinksInPath()
        guard file.path.hasPrefix(site.path + "/"),
              let type = types[file.pathExtension],
              let data = try? Data(contentsOf: file),
              let response = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: [
                "Content-Type": type, "Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"
              ]) else {
            task.didFailWithError(URLError(.fileDoesNotExist))
            return
        }
        task.didReceive(response)
        task.didReceive(data)
        task.didFinish()
    }

    func webView(_ webView: WKWebView, stop task: WKURLSchemeTask) {}

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        fail("Workbench WebKit process exited")
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        fail("Workbench navigation failed")
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        fail("Workbench navigation failed")
    }

    // Route mouse events through the lab window only. Never move the system
    // pointer, post global events or ask the runner for accessibility access.
    private func drag(_ webView: WKWebView, _ body: Any, hold: Bool, reply: @escaping Reply) {
        guard !dragging, let window = webView.window, window.contentView === webView,
              let xy = body as? [Double], xy.count == 4,
              xy.allSatisfy({ $0.isFinite && $0 >= 0 }),
              xy[0] < webView.bounds.width, xy[2] < webView.bounds.width,
              xy[1] < webView.bounds.height, xy[3] < webView.bounds.height else {
            reply(nil, "Invalid drag")
            return
        }
        if !NSApp.isActive { NSApp.activate() }
        if !window.isKeyWindow {
            window.makeKeyAndOrderFront(nil)
            window.makeFirstResponder(webView)
        }
        dragging = true
        func send(_ i: Int, _ complete: @escaping Reply) {
            let t = min(1, Double(i) / 8)
            let x = xy[0] + (xy[2] - xy[0]) * t, y = xy[1] + (xy[3] - xy[1]) * t
            let local = NSPoint(x: x, y: webView.isFlipped ? y : webView.bounds.height - y)
            let type: NSEvent.EventType = i == 0 ? .leftMouseDown : i == 9 ? .leftMouseUp : .leftMouseDragged
            guard let event = NSEvent.mouseEvent(with: type, location: webView.convert(local, to: nil),
                     modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime,
                     windowNumber: window.windowNumber, context: nil, eventNumber: i + 1,
                     clickCount: 1, pressure: i == 9 ? 0 : 1) else {
                self.dragging = false
                complete(nil, "Cannot create drag event")
                return
            }
            // NSWindow can discard a click that activates an accessory app.
            // Deliver the original AppKit event directly to this view's responder.
            switch type {
            case .leftMouseDown: webView.mouseDown(with: event)
            case .leftMouseDragged: webView.mouseDragged(with: event)
            default: webView.mouseUp(with: event)
            }
            if hold && i == 8 {
                // The caller waits for the final trusted input and the snapshot before releasing.
                self.releaseHeld = { done in send(9, done) }
                complete(true, nil)
            } else if i < 9 {
                DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(24)) { send(i + 1, complete) }
            } else {
                self.dragging = false
                complete(true, nil)
            }
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(100)) { send(0, reply) }
    }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage,
                               replyHandler: @escaping (Any?, String?) -> Void) {
        guard message.frameInfo.isMainFrame, let webView = message.webView,
              webView.url?.absoluteString == "tauri://localhost/" else {
            replyHandler(nil, "Wrong lab page")
            return
        }
        if message.name == "drag" || message.name == "hold" {
            drag(webView, message.body, hold: message.name == "hold", reply: replyHandler)
            return
        }
        if message.name == "release", let release = releaseHeld {
            releaseHeld = nil
            release(replyHandler)
            return
        }
        guard message.name == "snapshot", let name = message.body as? String,
              shots.contains(name) || (releaseHeld != nil && heldShots.contains(name)) else {
            replyHandler(nil, "Invalid lab request")
            return
        }
        FileHandle.standardError.write(Data(("Rendering " + name + "\n").utf8))
        let config = WKSnapshotConfiguration()
        config.afterScreenUpdates = true
        webView.takeSnapshot(with: config) { image, _ in
            guard let tiff = image?.tiffRepresentation,
                  let rep = NSBitmapImageRep(data: tiff),
                  let png = rep.representation(using: .png, properties: [:]) else {
                replyHandler(nil, "Empty lab snapshot")
                return
            }
            do {
                try png.write(to: self.output.appendingPathComponent(name + ".png"), options: .atomic)
                replyHandler(true, nil)
            } catch {
                replyHandler(nil, "Cannot save lab snapshot")
            }
        }
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        if started { fail("Unexpected navigation") }
        started = true
        webView.callAsyncJavaScript("return await window.runWorkbenchLab();", arguments: [:], in: nil, in: .page) {
            result in
            do {
                let data = try JSONSerialization.data(withJSONObject: result.get())
                FileHandle.standardOutput.write(data)
                exit(0)
            } catch {
                fail("Workbench scenario execution failed")
            }
        }
    }
}

guard CommandLine.arguments.count == 4 else { fail("Expected UI assets, lab JS and result directory") }
let input = FileHandle.standardInput.readDataToEndOfFile()
guard let spec = String(data: input, encoding: .utf8),
      let js = try? String(contentsOfFile: CommandLine.arguments[2], encoding: .utf8) else {
    fail("Missing workbench scenario")
}
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let probe = Workbench(site: URL(fileURLWithPath: CommandLine.arguments[1]),
                      output: URL(fileURLWithPath: CommandLine.arguments[3]))
let config = WKWebViewConfiguration()
config.websiteDataStore = .nonPersistent()
config.setURLSchemeHandler(probe, forURLScheme: "tauri")
config.userContentController.addScriptMessageHandler(probe, contentWorld: .page, name: "snapshot")
for handler in ["drag", "hold", "release"] {
    config.userContentController.addScriptMessageHandler(probe, contentWorld: .page, name: handler)
}
config.userContentController.addUserScript(WKUserScript(
    source: "(\(js))(\(spec));", injectionTime: .atDocumentStart, forMainFrameOnly: true))
let rect = NSRect(x: 0, y: 0, width: 1440, height: 900)
private let window = LabWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
let view = WKWebView(frame: rect, configuration: config)
window.contentView = view
window.orderFrontRegardless()
view.navigationDelegate = probe
view.load(URLRequest(url: URL(string: "tauri://localhost/")!))
app.run()
