package dev.portraitcraft.mobile

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.provider.Settings
import android.webkit.JavascriptInterface
import android.webkit.WebView
import androidx.core.content.FileProvider
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URL
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Native Android bridge exposed to WebView as `window.__PORTRAIT_CRAFT_ANDROID__`:
 * 1. Controls the native Sony PTP ("PC Remote") USB driver (Live View + shutter + auto RAW capture)
 *    and serves raw JPEG live frames / full RAW captures over a localhost loopback HTTP server
 *    so multi-megabyte .ARW files never cross the WebView JS string IPC boundary.
 * 2. Performs in-app signed APK downloads with live progress and launches the system package
 *    installer via Tauri's existing `${packageName}.fileprovider` FileProvider.
 */
class PortraitCraftAndroidBridge(private val activity: Activity) {

    private val sonyDriver = SonyPtpUsbDriver(activity)
    private val updateDir = File(activity.cacheDir, "updates").apply { mkdirs() }
    private val httpRunning = AtomicBoolean(false)
    private var serverSocket: ServerSocket? = null
    private var httpThread: Thread? = null

    @Volatile private var localHttpPort: Int = 0
    @Volatile private var updateState: String = "idle"
    @Volatile private var updateDownloadedBytes: Long = 0L
    @Volatile private var updateTotalBytes: Long = 0L
    @Volatile private var updatePercent: Int = 0
    @Volatile private var updateFilePath: String = ""
    @Volatile private var updateError: String = ""
    private val updateBusy = AtomicBoolean(false)

    init {
        startLoopbackHttpServer()
    }

    fun attachWebView(webView: WebView) {
        webView.addJavascriptInterface(this, "__PORTRAIT_CRAFT_ANDROID__")
    }

    fun handleIntent(intent: Intent?) {
        sonyDriver.handleIntent(intent)
    }

    fun shutdown() {
        httpRunning.set(false)
        try {
            serverSocket?.close()
        } catch (_: Exception) {
        }
        serverSocket = null
        httpThread?.interrupt()
        httpThread = null
        sonyDriver.shutdown()
    }

    private fun startLoopbackHttpServer() {
        try {
            val ss = ServerSocket(0, 16, InetAddress.getByName("127.0.0.1"))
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
                        Thread { handleHttpClient(client) }.apply { isDaemon = true }.start()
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

    private fun handleHttpClient(socket: Socket) {
        socket.use { sock ->
            try {
                sock.soTimeout = 5000
                val reader = BufferedReader(InputStreamReader(sock.getInputStream()))
                val requestLine = reader.readLine() ?: return
                // Drain remaining request headers cleanly.
                while (true) {
                    val line = reader.readLine()
                    if (line.isNullOrEmpty()) break
                }

                val parts = requestLine.split(' ')
                if (parts.size < 2) return
                val method = parts[0].uppercase(Locale.US)
                val pathOnly = parts[1].substringBefore('?')
                val out = sock.getOutputStream()

                if (method == "OPTIONS") {
                    writeHttpEmpty(out, 204, "No Content")
                    return
                }

                if (method == "GET" && pathOnly == "/sony/live.jpg") {
                    val frame = sonyDriver.getLatestLiveJpeg()
                    if (frame == null || frame.isEmpty()) {
                        writeHttpEmpty(out, 204, "No Content")
                    } else {
                        val header = buildString {
                            append("HTTP/1.1 200 OK\r\n")
                            append("Access-Control-Allow-Origin: *\r\n")
                            append("Cache-Control: no-store, no-cache\r\n")
                            append("Content-Type: image/jpeg\r\n")
                            append("Content-Length: ${frame.size}\r\n")
                            append("Connection: close\r\n\r\n")
                        }
                        out.write(header.toByteArray(Charsets.US_ASCII))
                        out.write(frame)
                        out.flush()
                    }
                    return
                }

                if (method == "GET" && pathOnly.startsWith("/sony/capture/")) {
                    val captureId = pathOnly.removePrefix("/sony/capture/").trim()
                    val cap = sonyDriver.getCaptureFile(captureId)
                    if (cap == null || !cap.file.exists()) {
                        writeHttpEmpty(out, 404, "Not Found")
                        return
                    }
                    val mime = if (cap.isRaw) "application/octet-stream" else "image/jpeg"
                    val header = buildString {
                        append("HTTP/1.1 200 OK\r\n")
                        append("Access-Control-Allow-Origin: *\r\n")
                        append("Cache-Control: no-store\r\n")
                        append("Content-Type: $mime\r\n")
                        append("Content-Length: ${cap.file.length()}\r\n")
                        append("Connection: close\r\n\r\n")
                    }
                    out.write(header.toByteArray(Charsets.US_ASCII))
                    FileInputStream(cap.file).use { fis ->
                        val buf = ByteArray(65536)
                        while (true) {
                            val n = fis.read(buf)
                            if (n <= 0) break
                            out.write(buf, 0, n)
                        }
                    }
                    out.flush()
                    return
                }

                writeHttpEmpty(out, 404, "Not Found")
            } catch (_: Exception) {
                // Client closed early or transient read failure.
            }
        }
    }

    private fun writeHttpEmpty(out: java.io.OutputStream, status: Int, reason: String) {
        val header = buildString {
            append("HTTP/1.1 $status $reason\r\n")
            append("Access-Control-Allow-Origin: *\r\n")
            append("Access-Control-Allow-Methods: GET, OPTIONS\r\n")
            append("Cache-Control: no-store\r\n")
            append("Content-Length: 0\r\n")
            append("Connection: close\r\n\r\n")
        }
        out.write(header.toByteArray(Charsets.US_ASCII))
        out.flush()
    }

    @Suppress("DEPRECATION")
    private fun getAppVersionName(): String {
        return try {
            activity.packageManager.getPackageInfo(activity.packageName, 0).versionName ?: "0.2.0"
        } catch (_: Exception) {
            "0.2.0"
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
            put("bridgeVersion", 1)
            put("localHttpPort", localHttpPort)
            put("appVersionName", getAppVersionName())
            put("canInstallPackages", canInstallPackages())
        }.toString()
    }

    @JavascriptInterface
    fun getUsbStatus(): String {
        return sonyDriver.buildStatusJson().toString()
    }

    @JavascriptInterface
    fun connectUsbCamera(): String {
        return sonyDriver.connectUsbCamera().toString()
    }

    @JavascriptInterface
    fun disconnectUsbCamera(): String {
        return sonyDriver.disconnectUsbCamera().toString()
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
            updateError = "拒绝非官方 GitHub HTTPS 下载源：$cleaned"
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
        updateError = ""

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
                    updateError = ex.message ?: "下载更新包失败，请改用浏览器下载"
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
            put("error", updateError)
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
            return out.toString()
        }
        val apkFile = File(path)
        if (!apkFile.exists() || apkFile.length() <= 0L) {
            out.put("status", "missing_file")
            out.put("error", "更新安装包文件不存在，请重新下载。")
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
            out.toString()
        }
    }
}
