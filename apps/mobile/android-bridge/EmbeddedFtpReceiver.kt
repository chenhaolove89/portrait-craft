package dev.portraitcraft.mobile

import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.net.Inet4Address
import java.net.InetAddress
import java.net.NetworkInterface
import java.net.ServerSocket
import java.net.Socket
import java.security.MessageDigest
import java.security.SecureRandom
import java.util.Locale
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Embedded write-only wireless FTP photo receiver for Android & JVM:
 * - Allows Canon R5/R6 II/R3, Nikon Z8/Z9/Z6 III, Sony A7M4/A7R5/A1/FX3, Fujifilm X-H2S/GFX100 II,
 *   Panasonic S5 IIX, and Leica SL3 cameras to push newly shot RAW/JPEG photos over phone hotspot / Wi-Fi.
 * - Strict security hardening:
 *     * Off by default; starts only on explicit user toggle and closes sockets immediately on stop.
 *     * Mandatory username + password authentication (constant-time comparison + brute-force cooldown).
 *     * Write-only command allowlist: RETR/DELE/RMD/RNFR/RNTO are strictly refused (550).
 *     * LIST/NLST return empty virtual directories so phone storage is never exposed.
 *     * Active PORT strictly requires target IP == control peer IP (prevents FTP bounce attacks).
 *     * Path traversal (`..`) and non-image extensions are rejected; 256MB per-file size cap enforced.
 */
class EmbeddedFtpReceiver(
    private val captureDir: File,
    private val shouldKeepByFilter: (Boolean) -> Boolean,
    private val onCaptureReceived: (PendingCapture) -> Unit,
) {
    data class FtpStatus(
        val running: Boolean,
        val port: Int,
        val hostIps: List<String>,
        val username: String,
        val password: String,
        val receivedCount: Int,
        val lastFilename: String,
        val lastError: String,
    )

    private val running = AtomicBoolean(false)
    private val receivedCount = AtomicInteger(0)
    private val workerSeq = AtomicInteger(1)
    private val random = SecureRandom()

    @Volatile private var bindPort: Int = 2121
    @Volatile private var username: String = "pc"
    @Volatile private var password: String = generateSixDigitPin()
    @Volatile private var lastFilename: String = ""
    @Volatile private var lastError: String = ""

    private var controlServer: ServerSocket? = null
    private var acceptThread: Thread? = null
    private var executor: ExecutorService? = null
    private val failedAuthMap = ConcurrentHashMap<String, Pair<Int, Long>>()
    private val activeSockets = ConcurrentHashMap.newKeySet<Socket>()

    companion object {
        const val DEFAULT_FTP_PORT = 2121
        const val MAX_FTP_PORT_PROBE = 2129
        const val MAX_UPLOAD_BYTES = 256L * 1024L * 1024L
        private const val AUTH_MAX_FAILURES = 5
        private const val AUTH_COOLDOWN_MS = 10_000L

        fun isValidImageFilename(rawName: String): Boolean {
            if (rawName.contains("..") || rawName.contains('\u0000')) return false
            val base = rawName.substringAfterLast('/').substringAfterLast('\\').trim()
            if (base.isEmpty() || base.startsWith('.')) return false
            val lower = base.lowercase(Locale.US)
            return PtpConstants.RAW_EXTENSIONS.any { lower.endsWith(it) } ||
                PtpConstants.RASTER_EXTENSIONS.any { lower.endsWith(it) }
        }

        fun isRawFilename(name: String): Boolean {
            val lower = name.lowercase(Locale.US)
            return PtpConstants.RAW_EXTENSIONS.any { lower.endsWith(it) }
        }

        fun sanitizeUploadFilename(rawName: String): String {
            val base = rawName.substringAfterLast('/').substringAfterLast('\\').trim()
            return base.replace(Regex("[^A-Za-z0-9._-]"), "_")
                .ifEmpty { "FTP_${System.currentTimeMillis()}.JPG" }
        }

        fun discoverLocalLanIps(): List<String> {
            val ranked = ArrayList<Pair<Int, String>>()
            try {
                val interfaces = NetworkInterface.getNetworkInterfaces() ?: return emptyList()
                while (interfaces.hasMoreElements()) {
                    val nif = interfaces.nextElement()
                    if (!nif.isUp || nif.isLoopback || nif.isVirtual) continue
                    val nameLower = (nif.name ?: "").lowercase(Locale.US)
                    val addrs = nif.inetAddresses
                    while (addrs.hasMoreElements()) {
                        val addr = addrs.nextElement()
                        if (addr !is Inet4Address || addr.isLoopbackAddress || addr.isLinkLocalAddress) continue
                        val ip = addr.hostAddress ?: continue
                        val octets = ip.split('.')
                        if (octets.size != 4) continue
                        val o1 = octets[0].toIntOrNull() ?: continue
                        val o2 = octets[1].toIntOrNull() ?: continue
                        // Exclude Tailscale / CGNAT overlay (100.64.0.0/10)
                        if (o1 == 100 && o2 in 64..127) continue
                        if (!addr.isSiteLocalAddress) continue
                        val priority = when {
                            nameLower.startsWith("ap") || nameLower.startsWith("swlan") || nameLower.startsWith("wlan") -> 0
                            ip.startsWith("192.168.") -> 1
                            else -> 2
                        }
                        ranked.add(priority to ip)
                    }
                }
            } catch (_: Exception) {
            }
            return ranked.sortedWith(compareBy({ it.first }, { it.second })).map { it.second }.distinct()
        }

        fun constantTimeEquals(a: String, b: String): Boolean {
            val ab = a.toByteArray(Charsets.UTF_8)
            val bb = b.toByteArray(Charsets.UTF_8)
            return ab.isNotEmpty() && ab.size == bb.size && MessageDigest.isEqual(ab, bb)
        }
    }

    private fun generateSixDigitPin(): String {
        val n = 100000 + random.nextInt(900000)
        return n.toString()
    }

    @Synchronized
    fun start(
        preferredPort: Int = DEFAULT_FTP_PORT,
        customUsername: String? = null,
        customPassword: String? = null,
        bindAddress: InetAddress? = null,
    ): FtpStatus {
        val cleanUser = customUsername?.trim().orEmpty().ifEmpty { "pc" }.take(32)
        val cleanPass = customPassword?.trim().orEmpty().let {
            if (it.length >= 4) it.take(32) else password
        }
        username = cleanUser
        password = cleanPass

        if (running.get() && controlServer?.isClosed == false) {
            return getStatus()
        }

        captureDir.mkdirs()
        lastError = ""
        val server = openServerSocket(preferredPort, bindAddress)
        if (server == null) {
            lastError = "无法绑定无线 FTP 端口（$preferredPort–$MAX_FTP_PORT_PROBE 均被占用）"
            return getStatus()
        }

        controlServer = server
        bindPort = server.localPort
        running.set(true)
        val pool = Executors.newCachedThreadPool { r ->
            Thread(r, "PC-FTP-Session-${workerSeq.getAndIncrement()}").apply { isDaemon = true }
        }
        executor = pool

        val t = Thread(
            {
                while (running.get()) {
                    val client = try {
                        server.accept()
                    } catch (_: Exception) {
                        break
                    }
                    try {
                        pool.execute { handleFtpClient(client) }
                    } catch (_: Exception) {
                        try {
                            client.close()
                        } catch (_: Exception) {
                        }
                    }
                }
            },
            "PC-FTP-Accept",
        ).apply { isDaemon = true }
        acceptThread = t
        t.start()
        return getStatus()
    }

    @Synchronized
    fun stop(): FtpStatus {
        running.set(false)
        try {
            controlServer?.close()
        } catch (_: Exception) {
        }
        controlServer = null
        // Force-close all live control/data sockets immediately so blocking read() exits at once.
        for (sock in activeSockets.toList()) {
            try {
                sock.close()
            } catch (_: Exception) {
            }
        }
        activeSockets.clear()
        acceptThread?.interrupt()
        acceptThread = null
        try {
            executor?.shutdownNow()
        } catch (_: Exception) {
        }
        executor = null
        return getStatus()
    }

    fun getStatus(): FtpStatus {
        val ips = discoverLocalLanIps()
        return FtpStatus(
            running = running.get() && controlServer?.isClosed == false,
            port = bindPort,
            hostIps = ips,
            username = username,
            password = password,
            receivedCount = receivedCount.get(),
            lastFilename = lastFilename,
            lastError = lastError,
        )
    }

    private fun openServerSocket(preferredPort: Int, bindAddr: InetAddress?): ServerSocket? {
        if (preferredPort == 0) {
            return try {
                ServerSocket(0, 16, bindAddr)
            } catch (_: Exception) {
                null
            }
        }
        val start = preferredPort.coerceIn(1024, 65000)
        val end = minOf(65535, maxOf(start, MAX_FTP_PORT_PROBE))
        for (port in start..end) {
            try {
                return ServerSocket(port, 16, bindAddr)
            } catch (_: Exception) {
            }
        }
        return null
    }

    private fun handleFtpClient(socket: Socket) {
        var passiveServer: ServerSocket? = null
        var activeTarget: Pair<String, Int>? = null
        var pendingUser: String? = null
        var authenticated = false
        var virtualCwd = "/"
        val peerIp = socket.inetAddress?.hostAddress ?: "unknown"

        fun closePassive() {
            try {
                passiveServer?.close()
            } catch (_: Exception) {
            }
            passiveServer = null
        }

        activeSockets.add(socket)
        socket.use { sock ->
            try {
                sock.soTimeout = 60_000
                val input = BufferedInputStream(sock.getInputStream(), 8192)
                val out = BufferedOutputStream(sock.getOutputStream(), 8192)

                fun reply(code: Int, msg: String) {
                    out.write("$code $msg\r\n".toByteArray(Charsets.UTF_8))
                    out.flush()
                }

                reply(220, "Portrait Craft Wireless Camera FTP Ready")

                while (running.get()) {
                    val line = readFtpLine(input) ?: break
                    if (line.isBlank()) continue
                    val spaceIdx = line.indexOf(' ')
                    val cmd = (if (spaceIdx > 0) line.substring(0, spaceIdx) else line).uppercase(Locale.US)
                    val arg = if (spaceIdx > 0) line.substring(spaceIdx + 1).trim() else ""

                    when (cmd) {
                        "USER" -> {
                            pendingUser = arg
                            authenticated = false
                            reply(331, "Username ok, need password")
                        }
                        "PASS" -> {
                            val now = System.currentTimeMillis()
                            val failState = failedAuthMap[peerIp]
                            if (failState != null && failState.first >= AUTH_MAX_FAILURES && now < failState.second) {
                                reply(421, "Too many failed logins, retry later")
                                break
                            }
                            val userOk = constantTimeEquals(pendingUser.orEmpty(), username)
                            val passOk = constantTimeEquals(arg, password)
                            if (userOk && passOk) {
                                authenticated = true
                                failedAuthMap.remove(peerIp)
                                reply(230, "Logged in")
                            } else {
                                authenticated = false
                                val prevCount = if (failState != null && now < failState.second) failState.first else 0
                                failedAuthMap[peerIp] = (prevCount + 1) to (now + AUTH_COOLDOWN_MS)
                                reply(530, "Login incorrect")
                            }
                        }
                        "QUIT" -> {
                            reply(221, "Bye")
                            break
                        }
                        "NOOP" -> reply(200, "OK")
                        "SYST" -> reply(215, "UNIX Type: L8")
                        "FEAT" -> {
                            out.write("211-Features:\r\n UTF8\r\n PASV\r\n EPSV\r\n211 End\r\n".toByteArray(Charsets.UTF_8))
                            out.flush()
                        }
                        "OPTS" -> reply(200, "OK")
                        else -> {
                            if (!authenticated) {
                                reply(530, "Please login with USER and PASS")
                                continue
                            }
                            when (cmd) {
                                "TYPE" -> reply(200, "Type set to ${arg.ifEmpty { "I" }}")
                                "PWD", "XPWD" -> reply(257, "\"$virtualCwd\" is current directory")
                                "CWD", "XCWD" -> {
                                    if (arg.contains("..")) {
                                        reply(550, "Invalid path")
                                    } else {
                                        virtualCwd = "/" + arg.trim().trim('/').replace('\\', '/')
                                        if (virtualCwd != "/" && !virtualCwd.startsWith("/")) {
                                            virtualCwd = "/$virtualCwd"
                                        }
                                        reply(250, "CWD command successful")
                                    }
                                }
                                "MKD", "XMKD" -> {
                                    if (arg.contains("..")) {
                                        reply(550, "Invalid directory name")
                                    } else {
                                        reply(257, "\"/${arg.trim().trim('/')}\" created")
                                    }
                                }
                                "PASV" -> {
                                    closePassive()
                                    activeTarget = null
                                    val dataServer = ServerSocket(0, 4, sock.localAddress)
                                    dataServer.soTimeout = 20_000
                                    passiveServer = dataServer
                                    val ipBytes = sock.localAddress.address
                                    val port = dataServer.localPort
                                    val h1 = ipBytes[0].toInt() and 0xFF
                                    val h2 = ipBytes[1].toInt() and 0xFF
                                    val h3 = ipBytes[2].toInt() and 0xFF
                                    val h4 = ipBytes[3].toInt() and 0xFF
                                    val p1 = (port ushr 8) and 0xFF
                                    val p2 = port and 0xFF
                                    reply(227, "Entering Passive Mode ($h1,$h2,$h3,$h4,$p1,$p2)")
                                }
                                "EPSV" -> {
                                    closePassive()
                                    activeTarget = null
                                    val dataServer = ServerSocket(0, 4, sock.localAddress)
                                    dataServer.soTimeout = 20_000
                                    passiveServer = dataServer
                                    reply(229, "Entering Extended Passive Mode (|||${dataServer.localPort}|)")
                                }
                                "PORT" -> {
                                    closePassive()
                                    val parsed = parseActivePort(arg)
                                    if (parsed == null) {
                                        reply(501, "Invalid PORT parameters")
                                    } else if (parsed.first != peerIp) {
                                        // Prevent FTP bounce attacks to third-party hosts/ports
                                        reply(504, "Active PORT target must match control peer")
                                    } else {
                                        activeTarget = parsed
                                        reply(200, "PORT command successful")
                                    }
                                }
                                "LIST", "NLST" -> {
                                    if (passiveServer == null && activeTarget == null) {
                                        reply(425, "Use PASV or PORT first")
                                    } else {
                                        reply(150, "Opening virtual directory listing")
                                        val dataSock = openDataSocket(passiveServer, activeTarget, peerIp)
                                        closePassive()
                                        activeTarget = null
                                        if (dataSock == null) {
                                            reply(425, "Can't open data connection")
                                        } else {
                                            dataSock.use { /* Empty virtual listing; never expose phone storage */ }
                                            reply(226, "Transfer complete")
                                        }
                                    }
                                }
                                "STOR" -> {
                                    if (!isValidImageFilename(arg)) {
                                        closePassive()
                                        activeTarget = null
                                        reply(553, "Filename rejected (only RAW/JPEG/HEIF images allowed)")
                                        continue
                                    }
                                    if (passiveServer == null && activeTarget == null) {
                                        reply(425, "Use PASV, EPSV, or PORT first")
                                        continue
                                    }
                                    val safeName = sanitizeUploadFilename(arg)
                                    val isRaw = isRawFilename(safeName)
                                    val keep = shouldKeepByFilter(isRaw)
                                    val captureId = UUID.randomUUID().toString().replace("-", "").take(16)
                                    val tempFile = File(captureDir, ".ftp_tmp_${captureId}_$safeName")
                                    val finalFile = File(captureDir, "${captureId}_$safeName")

                                    reply(150, "Opening binary connection for $safeName")
                                    val dataSock = openDataSocket(passiveServer, activeTarget, peerIp)
                                    closePassive()
                                    activeTarget = null
                                    if (dataSock == null) {
                                        reply(425, "Can't open data connection")
                                        continue
                                    }
                                    activeSockets.add(dataSock)
                                    var totalBytes = 0L
                                    var overflow = false
                                    try {
                                        dataSock.use { ds ->
                                            ds.soTimeout = 30_000
                                            val dataIn = ds.getInputStream()
                                            val buf = ByteArray(65536)
                                            if (keep) {
                                                FileOutputStream(tempFile).use { fos ->
                                                    while (running.get()) {
                                                        val n = dataIn.read(buf)
                                                        if (n < 0) break
                                                        totalBytes += n.toLong()
                                                        if (totalBytes > MAX_UPLOAD_BYTES) {
                                                            overflow = true
                                                            break
                                                        }
                                                        fos.write(buf, 0, n)
                                                    }
                                                }
                                            } else {
                                                // Drain skipped format cleanly so camera does not retry endlessly
                                                while (running.get()) {
                                                    val n = dataIn.read(buf)
                                                    if (n < 0) break
                                                    totalBytes += n.toLong()
                                                    if (totalBytes > MAX_UPLOAD_BYTES) {
                                                        overflow = true
                                                        break
                                                    }
                                                }
                                            }
                                        }
                                        if (overflow) {
                                            tempFile.delete()
                                            reply(552, "File exceeds 256MB limit")
                                        } else if (totalBytes <= 0L) {
                                            tempFile.delete()
                                            reply(426, "Empty file transfer aborted")
                                        } else if (!keep) {
                                            tempFile.delete()
                                            reply(226, "Transfer complete (filtered out by format mode)")
                                        } else if (tempFile.renameTo(finalFile) && finalFile.exists()) {
                                            receivedCount.incrementAndGet()
                                            lastFilename = safeName
                                            onCaptureReceived(
                                                PendingCapture(
                                                    captureId = captureId,
                                                    filename = safeName,
                                                    file = finalFile,
                                                    sizeBytes = finalFile.length(),
                                                    isRaw = isRaw,
                                                    createdAtMs = System.currentTimeMillis(),
                                                    source = "ftp",
                                                ),
                                            )
                                            reply(226, "Transfer complete")
                                        } else {
                                            tempFile.delete()
                                            reply(451, "Failed to commit uploaded photo")
                                        }
                                    } catch (ex: Exception) {
                                        tempFile.delete()
                                        finalFile.delete()
                                        reply(426, "Connection closed: ${ex.message ?: "transfer error"}")
                                    } finally {
                                        activeSockets.remove(dataSock)
                                    }
                                }
                                "RETR", "DELE", "RMD", "XRMD", "RNFR", "RNTO", "APPE", "STOU" -> {
                                    reply(550, "Write-only camera ingest: command not permitted")
                                }
                                else -> reply(502, "Command not implemented")
                            }
                        }
                    }
                }
            } catch (_: Exception) {
            } finally {
                closePassive()
                activeSockets.remove(socket)
            }
        }
    }

    private fun openDataSocket(
        passive: ServerSocket?,
        active: Pair<String, Int>?,
        expectedPeerIp: String,
    ): Socket? {
        return try {
            when {
                passive != null -> {
                    // Accept up to 3 connections to discard any rogue third-party LAN hijacker while matching peerIp.
                    for (attempt in 0 until 3) {
                        val accepted = passive.accept()
                        val dataIp = accepted.inetAddress?.hostAddress ?: ""
                        val samePeer = expectedPeerIp.isEmpty() ||
                            dataIp == expectedPeerIp ||
                            (dataIp.startsWith("127.") && expectedPeerIp.startsWith("127."))
                        if (samePeer) {
                            return accepted
                        }
                        try {
                            accepted.close()
                        } catch (_: Exception) {
                        }
                    }
                    null
                }
                active != null -> Socket(active.first, active.second)
                else -> null
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun parseActivePort(arg: String): Pair<String, Int>? {
        val parts = arg.split(',').map { it.trim().toIntOrNull() ?: return null }
        if (parts.size != 6) return null
        if (parts.any { it !in 0..255 }) return null
        val ip = "${parts[0]}.${parts[1]}.${parts[2]}.${parts[3]}"
        val port = (parts[4] shl 8) or parts[5]
        if (port !in 1024..65535) return null
        return ip to port
    }

    private fun readFtpLine(input: BufferedInputStream): String? {
        val sb = StringBuilder(128)
        var gotAny = false
        while (true) {
            val b = input.read()
            if (b == -1) return if (gotAny) sb.toString() else null
            gotAny = true
            if (b == '\n'.code) break
            if (b != '\r'.code) sb.append(b.toChar())
            if (sb.length > 1024) return null
        }
        return sb.toString()
    }
}
