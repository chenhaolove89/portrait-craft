package dev.portraitcraft.mobile

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.net.Uri
import android.os.Build
import android.provider.Settings
import android.view.WindowManager
import android.webkit.JavascriptInterface
import android.webkit.WebView
import androidx.core.content.FileProvider
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URL
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Native Android bridge exposed to WebView as `window.__PORTRAIT_CRAFT_ANDROID__`:
 * 1. Controls the native USB OTG PTP camera driver (Sony PC Remote Live View + shutter + auto RAW capture,
 *    plus standard PTP auto-capture for Canon/Nikon/Fujifilm/etc.) and serves live JPEG frames / full RAW
 *    captures over a Keep-Alive pooled localhost loopback HTTP server.
 * 2. Controls screen wake lock (`FLAG_KEEP_SCREEN_ON`) during active tethering / live monitoring.
 * 3. Performs in-app signed APK downloads with live progress and launches the system package
 *    installer via Tauri's existing `${packageName}.fileprovider` FileProvider.
 */
class PortraitCraftAndroidBridge(private val activity: Activity) {

    private val sonyDriver = SonyPtpUsbDriver(activity)
    private val ftpReceiver = EmbeddedFtpReceiver(
        captureDir = sonyDriver.captureDir,
        shouldKeepByFilter = { isRaw -> sonyDriver.shouldKeepCaptureByFilter(isRaw) },
        onCaptureReceived = { cap -> sonyDriver.enqueueExternalCapture(cap) },
    )
    private val updateDir = File(activity.cacheDir, "updates").apply { mkdirs() }
    private val tsnetStateDir = File(activity.filesDir, "tsnet-mobile").apply { mkdirs() }
    private val httpRunning = AtomicBoolean(false)
    private val workerIdCounter = AtomicInteger(1)
    private val httpExecutor: ExecutorService = Executors.newCachedThreadPool { r ->
        Thread(r, "PC-Loopback-Worker-${workerIdCounter.getAndIncrement()}").apply {
            isDaemon = true
        }
    }
    private var serverSocket: ServerSocket? = null
    private var httpThread: Thread? = null
    @Volatile private var attachedWebView: WebView? = null
    private var networkCallback: ConnectivityManager.NetworkCallback? = null
    @Volatile private var lastNetworkNotifyMs: Long = 0L

    @Volatile private var localHttpPort: Int = 0
    @Volatile private var updateState: String = "idle"
    @Volatile private var updateDownloadedBytes: Long = 0L
    @Volatile private var updateTotalBytes: Long = 0L
    @Volatile private var updatePercent: Int = 0
    @Volatile private var updateFilePath: String = ""
    @Volatile private var updateError = BridgeNotice()
    private val updateBusy = AtomicBoolean(false)

    init {
        startLoopbackHttpServer()
        registerNetworkChangeCallback()
    }

    fun attachWebView(webView: WebView) {
        attachedWebView = webView
        webView.addJavascriptInterface(this, "__PORTRAIT_CRAFT_ANDROID__")
    }

    private fun resolveTsnetBridgeClass(): Class<*>? {
        return try {
            Class.forName("tsnetbridge.Tsnetbridge")
        } catch (_: Throwable) {
            null
        }
    }

    private fun invokeTsnetStatic(methodName: String, arg: String? = null): String {
        val cls = resolveTsnetBridgeClass()
            ?: return JSONObject().apply {
                put("available", false)
                put("active", false)
                put("backendState", "Unavailable")
                put("routeMode", "disconnected")
            }.toString()
        return try {
            val res = if (arg != null) {
                cls.getMethod(methodName, String::class.java).invoke(null, arg)
            } else {
                cls.getMethod(methodName).invoke(null)
            }
            (res as? String) ?: JSONObject().apply {
                put("available", true)
                put("active", false)
                put("routeMode", "disconnected")
            }.toString()
        } catch (ex: Throwable) {
            val msg = ex.cause?.message ?: ex.message ?: "调用内嵌 Tailscale 桥接失败"
            JSONObject().apply {
                put("available", true)
                put("active", false)
                put("backendState", "Error")
                put("routeMode", "disconnected")
                put("lastError", msg)
                put("errorCode", "tsnetFailed")
            }.toString()
        }
    }

    private fun registerNetworkChangeCallback() {
        try {
            val cm = activity.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager ?: return
            val callback = object : ConnectivityManager.NetworkCallback() {
                private fun dispatchChange(reason: String) {
                    val now = System.currentTimeMillis()
                    if (now - lastNetworkNotifyMs < 800L) return
                    lastNetworkNotifyMs = now
                    httpExecutor.execute {
                        try {
                            invokeTsnetStatic("notifyNetworkChange")
                        } catch (_: Throwable) {
                        }
                    }
                    val wv = attachedWebView ?: return
                    activity.runOnUiThread {
                        try {
                            val js = "window.dispatchEvent(new CustomEvent('portraitcraft:network-changed',{detail:{reason:'$reason',ts:$now}}));"
                            wv.evaluateJavascript(js, null)
                        } catch (_: Throwable) {
                        }
                    }
                }

                override fun onAvailable(network: Network) {
                    dispatchChange("available")
                }

                override fun onLost(network: Network) {
                    dispatchChange("lost")
                }

                override fun onCapabilitiesChanged(network: Network, caps: NetworkCapabilities) {
                    dispatchChange("capabilities")
                }
            }
            val request = NetworkRequest.Builder()
                .addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
                .build()
            cm.registerNetworkCallback(request, callback)
            networkCallback = callback
        } catch (_: Throwable) {
            networkCallback = null
        }
    }

    private fun unregisterNetworkChangeCallback() {
        val cb = networkCallback ?: return
        networkCallback = null
        try {
            val cm = activity.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
            cm?.unregisterNetworkCallback(cb)
        } catch (_: Throwable) {
        }
    }

    fun handleIntent(intent: Intent?) {
        sonyDriver.handleIntent(intent)
    }

    fun shutdown() {
        unregisterNetworkChangeCallback()
        attachedWebView = null
        try {
            if (resolveTsnetBridgeClass() != null) {
                invokeTsnetStatic("stopClient")
            }
        } catch (_: Throwable) {
        }
        httpRunning.set(false)
        try {
            serverSocket?.close()
        } catch (_: Exception) {
        }
        serverSocket = null
        httpThread?.interrupt()
        httpThread = null
        try {
            httpExecutor.shutdownNow()
        } catch (_: Exception) {
        }
        try {
            activity.runOnUiThread {
                try {
                    activity.window?.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                } catch (_: Exception) {
                }
            }
        } catch (_: Exception) {
        }
        // Stop FTP first so no late upload races into captureDir while sonyDriver clears stale cache.
        ftpReceiver.stop()
        sonyDriver.shutdown()
    }

    private fun startLoopbackHttpServer() {
        try {
            val ss = ServerSocket(0, 32, InetAddress.getByName("127.0.0.1"))
            serverSocket = ss
            localHttpPort = ss.localPort
            httpRunning.set(true)
            val t = Thread(
                {
                    while (httpRunning.get()) {
                        val client = try {
                            ss.accept()
                        } catch (_: Exception) {
                            break
                        }
                        try {
                            httpExecutor.execute { handleHttpClient(client) }
                        } catch (_: Exception) {
                            try {
                                client.close()
                            } catch (_: Exception) {
                            }
                        }
                    }
                },
                "PC-Android-LoopbackHTTP",
            ).apply { isDaemon = true }
            httpThread = t
            t.start()
        } catch (_: Exception) {
            localHttpPort = 0
        }
    }

    private fun readHttpLine(input: BufferedInputStream): String? {
        val sb = StringBuilder(128)
        var gotAny = false
        while (true) {
            val b = input.read()
            if (b == -1) {
                return if (gotAny) sb.toString() else null
            }
            gotAny = true
            if (b == '\n'.code) {
                break
            }
            if (b != '\r'.code) {
                sb.append(b.toChar())
            }
            if (sb.length > 8192) {
                return null
            }
        }
        return sb.toString()
    }

    private fun handleHttpClient(socket: Socket) {
        socket.use { sock ->
            try {
                sock.tcpNoDelay = true
                sock.soTimeout = 15000
                val input = BufferedInputStream(sock.getInputStream(), 8192)
                val out = BufferedOutputStream(sock.getOutputStream(), 65536)

                // Reuse the same TCP connection across up to 500 Keep-Alive requests (30fps live frames
                // without socket/TIME_WAIT churn or per-frame thread creation).
                for (reqIdx in 0 until 500) {
                    if (!httpRunning.get()) break
                    val requestLine = readHttpLine(input) ?: break
                    if (requestLine.isEmpty()) continue

                    var clientWantsClose = false
                    while (true) {
                        val line = readHttpLine(input) ?: return
                        if (line.isEmpty()) break
                        val colon = line.indexOf(':')
                        if (colon > 0) {
                            val name = line.substring(0, colon).trim().lowercase(Locale.US)
                            if (name == "connection") {
                                val v = line.substring(colon + 1).trim().lowercase(Locale.US)
                                if (v.contains("close")) clientWantsClose = true
                            }
                        }
                    }

                    val parts = requestLine.split(' ')
                    if (parts.size < 2) break
                    val method = parts[0].uppercase(Locale.US)
                    val pathOnly = parts[1].substringBefore('?')
                    val keepAlive = !clientWantsClose && httpRunning.get()

                    if (method == "OPTIONS") {
                        writeHttpEmpty(out, 204, "No Content", keepAlive)
                        if (!keepAlive) break
                        continue
                    }

                    if (method == "GET" && (pathOnly == "/sony/live.jpg" || pathOnly == "/camera/live.jpg")) {
                        val frame = sonyDriver.getLatestLiveJpeg()
                        if (frame == null || frame.isEmpty()) {
                            writeHttpEmpty(out, 204, "No Content", keepAlive)
                        } else {
                            val seq = sonyDriver.getFrameSeq()
                            val header = buildString {
                                append("HTTP/1.1 200 OK\r\n")
                                append("Access-Control-Allow-Origin: *\r\n")
                                append("Access-Control-Allow-Private-Network: true\r\n")
                                append("Access-Control-Expose-Headers: X-Frame-Seq\r\n")
                                append("Cache-Control: no-store, no-cache\r\n")
                                append("X-Frame-Seq: $seq\r\n")
                                append("Content-Type: image/jpeg\r\n")
                                append("Content-Length: ${frame.size}\r\n")
                                append("Connection: ${if (keepAlive) "keep-alive" else "close"}\r\n\r\n")
                            }
                            out.write(header.toByteArray(Charsets.US_ASCII))
                            out.write(frame)
                            out.flush()
                        }
                        if (!keepAlive) break
                        continue
                    }

                    if (method == "GET" && (pathOnly.startsWith("/sony/capture/") || pathOnly.startsWith("/camera/capture/"))) {
                        sock.soTimeout = 30000
                        val captureId = pathOnly
                            .removePrefix("/sony/capture/")
                            .removePrefix("/camera/capture/")
                            .trim()
                        val cap = sonyDriver.getCaptureFile(captureId)
                        if (cap == null || !cap.file.exists()) {
                            writeHttpEmpty(out, 404, "Not Found", keepAlive)
                            if (!keepAlive) break
                            continue
                        }
                        val mime = if (cap.isRaw) "application/octet-stream" else "image/jpeg"
                        val fileLen = cap.file.length()
                        val header = buildString {
                            append("HTTP/1.1 200 OK\r\n")
                            append("Access-Control-Allow-Origin: *\r\n")
                            append("Access-Control-Allow-Private-Network: true\r\n")
                            append("Cache-Control: no-store\r\n")
                            append("Content-Type: $mime\r\n")
                            append("Content-Length: $fileLen\r\n")
                            append("Connection: close\r\n\r\n")
                        }
                        out.write(header.toByteArray(Charsets.US_ASCII))
                        FileInputStream(cap.file).use { fis ->
                            val buf = ByteArray(65536)
                            var remaining = fileLen
                            while (remaining > 0L) {
                                val n = fis.read(buf, 0, minOf(buf.size.toLong(), remaining).toInt())
                                if (n <= 0) break
                                out.write(buf, 0, n)
                                remaining -= n.toLong()
                            }
                        }
                        out.flush()
                        break
                    }

                    writeHttpEmpty(out, 404, "Not Found", keepAlive)
                    if (!keepAlive) break
                }
            } catch (_: Exception) {
                // Client closed idle Keep-Alive socket or transient read failure.
            }
        }
    }

    private fun writeHttpEmpty(out: OutputStream, status: Int, reason: String, keepAlive: Boolean) {
        val header = buildString {
            append("HTTP/1.1 $status $reason\r\n")
            append("Access-Control-Allow-Origin: *\r\n")
            append("Access-Control-Allow-Methods: GET, OPTIONS\r\n")
            append("Access-Control-Allow-Headers: *\r\n")
            append("Access-Control-Allow-Private-Network: true\r\n")
            append("Cache-Control: no-store\r\n")
            append("Content-Length: 0\r\n")
            append("Connection: ${if (keepAlive) "keep-alive" else "close"}\r\n\r\n")
        }
        out.write(header.toByteArray(Charsets.US_ASCII))
        out.flush()
    }

    @Suppress("DEPRECATION")
    private fun getAppVersionName(): String {
        return try {
            activity.packageManager.getPackageInfo(activity.packageName, 0).versionName ?: "0.4.2-beta.2"
        } catch (_: Exception) {
            "0.4.2-beta.2"
        }
    }

    private fun canInstallPackages(): Boolean {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            activity.packageManager.canRequestPackageInstalls()
        } else {
            true
        }
    }

    @JavascriptInterface
    fun getBridgeInfo(): String {
        return JSONObject().apply {
            put("bridgeVersion", 4)
            put("localHttpPort", localHttpPort)
            put("appVersionName", getAppVersionName())
            put("canInstallPackages", canInstallPackages())
            put("tsnetAvailable", resolveTsnetBridgeClass() != null)
            put("tsnetAsyncBridge", true)
            put("multiBrandUsb", true)
            put("ftpReceiverAvailable", true)
        }.toString()
    }

    private fun dispatchTsnetAsyncResult(callbackId: String, resultJson: String) {
        val wv = attachedWebView ?: return
        val quotedId = JSONObject.quote(callbackId)
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
        val quotedPayload = JSONObject.quote(resultJson)
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
        activity.runOnUiThread {
            try {
                val js = "window.__PORTRAIT_CRAFT_TSNET_RESOLVE__ && window.__PORTRAIT_CRAFT_TSNET_RESOLVE__($quotedId, $quotedPayload);"
                wv.evaluateJavascript(js, null)
            } catch (_: Throwable) {
            }
        }
    }

    @JavascriptInterface
    fun getTsnetStatus(): String {
        return invokeTsnetStatic("statusJSON")
    }

    @JavascriptInterface
    fun startTsnetClient(configJson: String): String {
        return try {
            val obj = JSONObject(configJson)
            if (obj.optString("stateDir").isNullOrBlank()) {
                obj.put("stateDir", tsnetStateDir.absolutePath)
            }
            invokeTsnetStatic("startClient", obj.toString())
        } catch (ex: Throwable) {
            JSONObject().apply {
                put("available", resolveTsnetBridgeClass() != null)
                put("active", false)
                put("routeMode", "disconnected")
                put("lastError", ex.message ?: "启动内嵌 Tailscale 配置解析失败")
                put("errorCode", "tsnetFailed")
            }.toString()
        }
    }

    @JavascriptInterface
    fun startTsnetClientAsync(configJson: String, callbackId: String) {
        val safeId = callbackId.trim()
        if (safeId.isEmpty()) return
        try {
            httpExecutor.execute {
                val result = startTsnetClient(configJson)
                dispatchTsnetAsyncResult(safeId, result)
            }
        } catch (ex: Throwable) {
            val errJson = JSONObject().apply {
                put("available", resolveTsnetBridgeClass() != null)
                put("active", false)
                put("backendState", "Error")
                put("routeMode", "disconnected")
                put("lastError", ex.message ?: "后台线程调度启动内嵌 Tailscale 失败")
                put("errorCode", "tsnetFailed")
            }.toString()
            dispatchTsnetAsyncResult(safeId, errJson)
        }
    }

    @JavascriptInterface
    fun stopTsnetClient(): String {
        return invokeTsnetStatic("stopClient")
    }

    @JavascriptInterface
    fun logoutTsnetClient(): String {
        return invokeTsnetStatic("logout")
    }

    @JavascriptInterface
    fun logoutTsnetClientAsync(callbackId: String) {
        val safeId = callbackId.trim()
        if (safeId.isEmpty()) return
        try {
            httpExecutor.execute {
                val result = logoutTsnetClient()
                dispatchTsnetAsyncResult(safeId, result)
            }
        } catch (ex: Throwable) {
            val errJson = JSONObject().apply {
                put("available", resolveTsnetBridgeClass() != null)
                put("active", false)
                put("backendState", "Error")
                put("routeMode", "disconnected")
                put("lastError", ex.message ?: "后台线程调度退出 Tailscale 失败")
                put("errorCode", "tsnetFailed")
            }.toString()
            dispatchTsnetAsyncResult(safeId, errJson)
        }
    }

    @JavascriptInterface
    fun notifyTsnetNetworkChange(): String {
        return invokeTsnetStatic("notifyNetworkChange")
    }

    @JavascriptInterface
    fun getUsbStatus(): String {
        return sonyDriver.buildStatusJson().toString()
    }

    @JavascriptInterface
    fun getLiveFrameSeq(): String {
        return sonyDriver.getFrameSeq().toString()
    }

    @JavascriptInterface
    fun connectUsbCamera(): String {
        return sonyDriver.connectUsbCamera(forceReconnect = false).toString()
    }

    @JavascriptInterface
    fun reconnectUsbCamera(): String {
        return sonyDriver.connectUsbCamera(forceReconnect = true).toString()
    }

    @JavascriptInterface
    fun disconnectUsbCamera(): String {
        return sonyDriver.disconnectUsbCamera().toString()
    }

    @JavascriptInterface
    fun setLiveViewEnabled(enabled: Boolean): String {
        return sonyDriver.setLiveViewEnabled(enabled).toString()
    }

    @JavascriptInterface
    fun setCaptureFormatFilter(mode: String): String {
        return sonyDriver.setCaptureFormatFilter(mode).toString()
    }

    @JavascriptInterface
    fun setKeepScreenOn(enabled: Boolean): String {
        val out = JSONObject()
        return try {
            activity.runOnUiThread {
                try {
                    if (enabled) {
                        activity.window?.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    } else {
                        activity.window?.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    }
                } catch (_: Exception) {
                }
            }
            out.put("ok", true)
            out.toString()
        } catch (ex: Exception) {
            out.put("ok", false)
            out.put("error", ex.message ?: "设置屏幕常亮失败")
            out.put("errorCode", "screenFailed")
            out.toString()
        }
    }

    @JavascriptInterface
    fun triggerCameraShutter(): String {
        return sonyDriver.triggerShutter().toString()
    }

    @JavascriptInterface
    fun ackCapture(captureId: String): String {
        val ok = sonyDriver.ackCapture(captureId)
        return JSONObject().apply { put("ok", ok) }.toString()
    }

    @JavascriptInterface
    fun getCameraDiagnostics(): String {
        return sonyDriver.buildDiagnosticsJson().toString()
    }

    private fun serializeFtpStatus(st: EmbeddedFtpReceiver.FtpStatus): String {
        return JSONObject().apply {
            put("running", st.running)
            put("port", st.port)
            put("hostIps", org.json.JSONArray(st.hostIps))
            put("username", st.username)
            put("password", st.password)
            put("receivedCount", st.receivedCount)
            put("lastFilename", st.lastFilename)
            put("lastError", st.lastError)
            if (st.lastError.isNotBlank()) put("errorCode", "ftpFailed")
        }.toString()
    }

    @JavascriptInterface
    fun getFtpReceiverStatus(): String {
        return serializeFtpStatus(ftpReceiver.getStatus())
    }

    @JavascriptInterface
    fun startFtpReceiver(configJson: String): String {
        return try {
            val obj = if (configJson.isBlank()) JSONObject() else JSONObject(configJson)
            val port = obj.optInt("port", EmbeddedFtpReceiver.DEFAULT_FTP_PORT)
            val user = obj.optString("username", "").ifBlank { null }
            val pass = obj.optString("password", "").ifBlank { null }
            serializeFtpStatus(ftpReceiver.start(preferredPort = port, customUsername = user, customPassword = pass))
        } catch (ex: Exception) {
            val st = ftpReceiver.getStatus()
            serializeFtpStatus(st.copy(lastError = ex.message ?: "启动无线 FTP 失败"))
        }
    }

    @JavascriptInterface
    fun stopFtpReceiver(): String {
        return serializeFtpStatus(ftpReceiver.stop())
    }

    private fun isAllowedApkDownloadUrl(rawUrl: String): Boolean {
        return try {
            val u = URL(rawUrl.trim())
            if (!u.protocol.equals("https", ignoreCase = true)) return false
            val host = u.host.lowercase(Locale.US)
            host == "github.com" ||
                host.endsWith(".githubusercontent.com") ||
                host == "chenhaolove89.github.io"
        } catch (_: Exception) {
            false
        }
    }

    @JavascriptInterface
    fun startApkUpdateDownload(apkUrl: String): String {
        val cleaned = apkUrl.trim()
        if (!isAllowedApkDownloadUrl(cleaned)) {
            updateState = "error"
            updateError = BridgeNotice("downloadSource", "拒绝非官方 GitHub HTTPS 下载源")
            return getApkUpdateStatus()
        }
        if (!updateBusy.compareAndSet(false, true)) {
            return getApkUpdateStatus()
        }

        updateState = "downloading"
        updateDownloadedBytes = 0L
        updateTotalBytes = 0L
        updatePercent = 0
        updateFilePath = ""
        updateError = BridgeNotice()

        Thread(
            {
                val destFile = File(updateDir, "Portrait-Craft-Mobile-update.apk")
                val partFile = File(updateDir, "Portrait-Craft-Mobile-update.apk.part")
                try {
                    if (partFile.exists()) partFile.delete()
                    val conn = openRedirectedHttpsConnection(cleaned, maxRedirects = 6)
                    val code = conn.responseCode
                    if (code !in 200..299) {
                        throw IllegalStateException("服务器返回 HTTP $code")
                    }
                    val total = conn.contentLengthLong
                    updateTotalBytes = if (total > 0L) total else 0L

                    conn.inputStream.use { input ->
                        FileOutputStream(partFile).use { output ->
                            val buf = ByteArray(32768)
                            var downloaded = 0L
                            while (true) {
                                val n = input.read(buf)
                                if (n <= 0) break
                                output.write(buf, 0, n)
                                downloaded += n
                                updateDownloadedBytes = downloaded
                                if (total > 0L) {
                                    updatePercent = minOf(99, ((downloaded * 100L) / total).toInt())
                                }
                            }
                            output.flush()
                        }
                    }
                    conn.disconnect()

                    if (!partFile.exists() || partFile.length() < 1024L * 100L) {
                        throw IllegalStateException("下载的安装包不完整，请重试或使用浏览器下载")
                    }
                    if (destFile.exists()) destFile.delete()
                    if (!partFile.renameTo(destFile)) {
                        partFile.copyTo(destFile, overwrite = true)
                        partFile.delete()
                    }
                    updateFilePath = destFile.absolutePath
                    updateDownloadedBytes = destFile.length()
                    updateTotalBytes = destFile.length()
                    updatePercent = 100
                    updateState = "ready"
                } catch (ex: Exception) {
                    try {
                        if (partFile.exists()) partFile.delete()
                    } catch (_: Exception) {
                    }
                    updateState = "error"
                    updateError = BridgeNotice("downloadFailed", "下载更新包失败，请改用浏览器下载")
                } finally {
                    updateBusy.set(false)
                }
            },
            "PC-Android-ApkUpdater",
        ).apply { isDaemon = true }.start()

        return getApkUpdateStatus()
    }

    private fun openRedirectedHttpsConnection(startUrl: String, maxRedirects: Int): HttpURLConnection {
        var current = startUrl
        for (hop in 0..maxRedirects) {
            if (!isAllowedApkDownloadUrl(current)) {
                throw IllegalStateException("重定向目标域名不受信任：$current")
            }
            val conn = (URL(current).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 20000
                readTimeout = 30000
                requestMethod = "GET"
                setRequestProperty("User-Agent", "PortraitCraftMobile/${getAppVersionName()}")
            }
            val code = conn.responseCode
            if (code == HttpURLConnection.HTTP_MOVED_PERM ||
                code == HttpURLConnection.HTTP_MOVED_TEMP ||
                code == HttpURLConnection.HTTP_SEE_OTHER ||
                code == 307 ||
                code == 308
            ) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) {
                    throw IllegalStateException("重定向缺少 Location 头")
                }
                current = URL(URL(current), loc).toString()
                continue
            }
            return conn
        }
        throw IllegalStateException("下载重定向次数过多")
    }

    @JavascriptInterface
    fun getApkUpdateStatus(): String {
        return JSONObject().apply {
            put("state", updateState)
            put("downloadedBytes", updateDownloadedBytes)
            put("totalBytes", updateTotalBytes)
            put("percent", updatePercent)
            put("filePath", updateFilePath)
            val notice = updateError
            put("error", notice.text)
            put("errorCode", notice.code)
            put("canInstallPackages", canInstallPackages())
        }.toString()
    }

    @JavascriptInterface
    fun installDownloadedApk(): String {
        val out = JSONObject()
        val path = updateFilePath
        if (path.isBlank()) {
            out.put("status", "missing_file")
            out.put("error", "尚未下载更新包。")
            out.put("errorCode", "installMissing")
            return out.toString()
        }
        val apkFile = File(path)
        if (!apkFile.exists() || apkFile.length() <= 0L) {
            out.put("status", "missing_file")
            out.put("error", "更新安装包文件不存在，请重新下载。")
            out.put("errorCode", "installMissing")
            return out.toString()
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && !activity.packageManager.canRequestPackageInstalls()) {
            activity.runOnUiThread {
                try {
                    val permIntent = Intent(
                        Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                        Uri.parse("package:${activity.packageName}"),
                    ).apply {
                        addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    }
                    activity.startActivity(permIntent)
                } catch (_: Exception) {
                }
            }
            out.put("status", "need_install_permission")
            out.put("message", "请在系统设置中允许 Portrait Craft 安装更新应用，授权后返回点击「立即安装」。")
            out.put("hintCode", "installPermission")
            return out.toString()
        }

        return try {
            val contentUri = FileProvider.getUriForFile(
                activity,
                "${activity.packageName}.fileprovider",
                apkFile,
            )
            activity.runOnUiThread {
                val installIntent = Intent(Intent.ACTION_VIEW).apply {
                    setDataAndType(contentUri, "application/vnd.android.package-archive")
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                activity.startActivity(installIntent)
            }
            out.put("status", "installer_launched")
            out.toString()
        } catch (ex: Exception) {
            out.put("status", "error")
            out.put("error", "唤起系统安装器失败：${ex.message}")
            out.put("errorCode", "installFailed")
            out.toString()
        }
    }

    @JavascriptInterface
    fun openExternalBrowser(url: String): String {
        val cleaned = url.trim()
        val out = JSONObject()
        if (!cleaned.startsWith("https://")) {
            out.put("ok", false)
            return out.toString()
        }
        return try {
            activity.runOnUiThread {
                val intent = Intent(Intent.ACTION_VIEW, Uri.parse(cleaned)).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                activity.startActivity(intent)
            }
            out.put("ok", true)
            out.toString()
        } catch (ex: Exception) {
            out.put("ok", false)
            out.put("error", ex.message ?: "无法打开外部浏览器")
            out.put("errorCode", "browserFailed")
            out.toString()
        }
    }
}
