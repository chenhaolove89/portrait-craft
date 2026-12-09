package dev.portraitcraft.mobile

import android.app.Activity
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbDeviceConnection
import android.hardware.usb.UsbEndpoint
import android.hardware.usb.UsbInterface
import android.hardware.usb.UsbManager
import android.os.Build
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.util.Locale
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ConcurrentLinkedDeque
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * Native Android USB Host (OTG) camera driver supporting:
 * 1. Sony Alpha / ZV-E10 PC Remote (PTP SDIO extension):
 *    - On-demand Live View streaming via virtual object handle 0xFFFFC002 (~28-30fps JPEG)
 *      that pauses automatically when the monitor UI is closed so full USB bandwidth goes to capture transfer.
 *    - Dual Sony protocol v2.00 (0x00C8) / v3.00 (0x012C) negotiation with deterministic 0x9209
 *      property unpacking + binary signature fallback so 0xD215 (ObjectInMemory) is never missed.
 *    - Remote soft-shutter (0x9207 / 0xD2C1 / 0xD2C2) with guaranteed shutter release in finally.
 *    - Native capture format filtering (RAW+JPEG / JPEG only / RAW only) draining skipped objects
 *      straight to NullOutputStream so camera SDRAM never blocks and phone disk/RAM stays lean.
 * 2. Generic standard PTP cameras (Canon / Nikon / Fujifilm / Panasonic / Olympus / Ricoh):
 *    - Auto-capture ("shoot & transfer") by snapshotting existing storage handles on attach and
 *      streaming newly captured RAW/JPEG objects as soon as they appear, plus standard InitiateCapture (0x100E).
 * 3. libgphoto2-grade USB Bulk PTP framing:
 *    - Exact endpoint maxPacketSize header reads + ZLP skipping + strict truncation verification
 *    - Adaptive 64KB / 16KB bulk chunks across Android API levels (256MB max file support)
 *    - Automatic PIMA 15740 Class Reset (0x66) + CLEAR_FEATURE(ENDPOINT_HALT) self-healing.
 */
class SonyPtpUsbDriver(private val activity: Activity) {

    data class PendingCapture(
        val captureId: String,
        val filename: String,
        val file: File,
        val sizeBytes: Long,
        val isRaw: Boolean,
        val createdAtMs: Long,
    )

    companion object {
        private const val SONY_VENDOR_ID = 1356 // 0x054C
        private val KNOWN_CAMERA_VENDOR_IDS = setOf(
            1356, // Sony 0x054C
            1193, // Canon 0x04A9
            1200, // Nikon 0x04B0
            1227, // Fujifilm 0x04CB
            1242, // Panasonic 0x04DA
            1972, // Olympus / OM 0x07B4
            1482, // Ricoh / Pentax 0x05CA
        )

        private const val BULK_DATA_CHUNK_HIGH_BYTES = 65536
        private const val BULK_DATA_CHUNK_SAFE_BYTES = 16384
        private const val MAX_PTP_PACKET_BYTES = 256L * 1024L * 1024L
        private const val MAX_PENDING_CAPTURES = 32
        private const val MAX_AUTO_RECONNECTS = 5
        private const val PERMISSION_DEDUP_WINDOW_MS = 4000L

        // PTP Container Types (ISO 15740)
        private const val PTP_TYPE_COMMAND = 1
        private const val PTP_TYPE_DATA = 2
        private const val PTP_TYPE_RESPONSE = 3

        // Standard PTP Operation Codes
        private const val OP_GET_DEVICE_INFO = 0x1001
        private const val OP_OPEN_SESSION = 0x1002
        private const val OP_CLOSE_SESSION = 0x1003
        private const val OP_GET_STORAGE_IDS = 0x1004
        private const val OP_GET_OBJECT_HANDLES = 0x1007
        private const val OP_GET_OBJECT_INFO = 0x1008
        private const val OP_GET_OBJECT = 0x1009
        private const val OP_INITIATE_CAPTURE = 0x100E

        // Sony Vendor Extension Operation Codes (libgphoto2 camlibs/ptp2/ptp.h)
        private const val OP_SONY_SDIO_CONNECT = 0x9201
        private const val OP_SONY_SDIO_GET_EXT_DEVICE_INFO = 0x9202
        private const val OP_SONY_SDIO_CONTROL_DEVICE = 0x9207
        private const val OP_SONY_SDIO_GET_ALL_EXT_PROP_INFO = 0x9209

        // Sony Protocol Versions
        private const val SONY_PROTOCOL_2_00 = 0x00C8
        private const val SONY_PROTOCOL_3_00 = 0x012C

        // Sony Virtual Object Handles
        private val HANDLE_CAPTURED_IMAGE: Int = 0xFFFFC001.toInt()
        private val HANDLE_LIVE_VIEW: Int = 0xFFFFC002.toInt()

        // Sony Properties & Controls
        private const val PROP_SONY_OBJECT_IN_MEMORY = 0xD215
        private const val PROP_SONY_LIVE_VIEW_STATUS = 0xD221
        private const val CTRL_SONY_SHUTTER_HALF = 0xD2C1
        private const val CTRL_SONY_SHUTTER_FULL = 0xD2C2

        // Response Codes
        private const val RC_OK = 0x2001
        private const val RC_INVALID_OBJECT_HANDLE = 0x2009
        private const val RC_ACCESS_DENIED = 0x200F
        private const val RC_DEVICE_BUSY = 0x2019
        private const val RC_SESSION_ALREADY_OPEN = 0x201E

        // Standard Object Format Codes
        private const val OFC_ASSOCIATION = 0x3001
        private const val OFC_EXIF_JPEG = 0x3801
        private const val OFC_TIFF_EP = 0x3802
        private const val OFC_BMP = 0x3804
        private const val OFC_PNG = 0x380B
        private const val OFC_TIFF = 0x380D
        private const val OFC_HEIF = 0x3812
        private const val OFC_SONY_ARW = 0xB101
        private const val OFC_CANON_CR2 = 0xB103
        private const val OFC_CANON_CR3 = 0xB108
        private const val OFC_NIKON_NEF = 0x3800

        private val RAW_EXTENSIONS = setOf(
            ".arw", ".srf", ".sr2", ".cr2", ".cr3", ".nef", ".nrw",
            ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw", ".3fr", ".iiq",
        )
        private val RASTER_EXTENSIONS = setOf(
            ".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif",
        )
    }

    private val actionUsbPermission = "${activity.packageName}.USB_CAMERA_PERMISSION"
    private val usbManager: UsbManager? =
        activity.getSystemService(Context.USB_SERVICE) as? UsbManager
    private val captureDir = File(activity.cacheDir, "sony_captures").apply { mkdirs() }

    private val workerRunning = AtomicBoolean(false)
    private val shutterRequested = AtomicBoolean(false)
    private val liveViewEnabled = AtomicBoolean(false)
    private var workerThread: Thread? = null
    private var receiverRegistered = false

    private val latestLiveJpeg = AtomicReference<ByteArray?>(null)
    private val frameSeq = AtomicLong(0L)

    private val captureOrder = ConcurrentLinkedDeque<String>()
    private val captureMap = ConcurrentHashMap<String, PendingCapture>()

    @Volatile private var state: String = "idle"
    @Volatile private var protocolMode: String = "none" // "none" | "sony_pc_remote" | "generic_ptp"
    @Volatile private var supportsLiveView: Boolean = false
    @Volatile private var captureFormatFilter: String = "raw_and_jpeg" // "raw_and_jpeg" | "jpeg_only" | "raw_only"
    @Volatile private var deviceModel: String = ""
    @Volatile private var vendorId: Int = 0
    @Volatile private var productId: Int = 0
    @Volatile private var activeDeviceId: Int = -1
    @Volatile private var lastPermissionRequestMs: Long = 0L
    @Volatile private var hasPermission: Boolean = false
    @Volatile private var pcRemoteActive: Boolean = false
    @Volatile private var liveViewReady: Boolean = false
    @Volatile private var currentFps: Int = 0
    @Volatile private var hintMessage: String = ""
    @Volatile private var lastError: String = ""
    @Volatile private var captureCounter: Int = 1

    private val usbReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            val action = intent?.action ?: return
            when (action) {
                actionUsbPermission -> {
                    val dev = extractUsbDevice(intent) ?: findCandidateDevice()
                    val granted = intent.getBooleanExtra(UsbManager.EXTRA_PERMISSION_GRANTED, false)
                    lastPermissionRequestMs = 0L
                    if (dev != null && granted && usbManager?.hasPermission(dev) == true) {
                        hasPermission = true
                        lastError = ""
                        startWorkerForDevice(dev, forceReset = false)
                    } else {
                        hasPermission = false
                        state = "permission_denied"
                        hintMessage = "未授予 USB 相机访问权限，请点击「连接相机」并在弹窗中允许。"
                    }
                }
                UsbManager.ACTION_USB_DEVICE_ATTACHED -> {
                    val dev = extractUsbDevice(intent) ?: findCandidateDevice()
                    if (dev != null && isCameraCandidate(dev)) {
                        connectDevice(dev, forceRestart = false)
                    }
                }
                UsbManager.ACTION_USB_DEVICE_DETACHED -> {
                    val dev = extractUsbDevice(intent)
                    if (dev == null || dev.deviceId == activeDeviceId || dev.vendorId == vendorId || findCandidateDevice() == null) {
                        activeDeviceId = -1
                        lastPermissionRequestMs = 0L
                        stopWorker("idle", "相机 USB 连接已断开")
                    }
                }
            }
        }
    }

    init {
        registerReceiverSafe()
        clearStaleCaptureFiles()
    }

    private fun registerReceiverSafe() {
        if (receiverRegistered) return
        val filter = IntentFilter().apply {
            addAction(actionUsbPermission)
            addAction(UsbManager.ACTION_USB_DEVICE_ATTACHED)
            addAction(UsbManager.ACTION_USB_DEVICE_DETACHED)
        }
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                // RECEIVER_EXPORTED ensures system USB permission & attach broadcasts reach the receiver on Android 13-15.
                activity.registerReceiver(usbReceiver, filter, Context.RECEIVER_EXPORTED)
            } else {
                activity.registerReceiver(usbReceiver, filter)
            }
            receiverRegistered = true
        } catch (ex: Exception) {
            lastError = "注册 USB 监听失败：${ex.message}"
        }
    }

    private fun clearStaleCaptureFiles() {
        try {
            captureDir.listFiles()?.forEach { file ->
                if (file.isFile) file.delete()
            }
        } catch (_: Exception) {
        }
    }

    @Suppress("DEPRECATION")
    private fun extractUsbDevice(intent: Intent?): UsbDevice? {
        if (intent == null) return null
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                intent.getParcelableExtra(UsbManager.EXTRA_DEVICE, UsbDevice::class.java)
            } else {
                intent.getParcelableExtra(UsbManager.EXTRA_DEVICE)
            }
        } catch (_: Exception) {
            null
        }
    }

    fun handleIntent(intent: Intent?) {
        if (intent?.action == UsbManager.ACTION_USB_DEVICE_ATTACHED) {
            val dev = extractUsbDevice(intent) ?: findCandidateDevice()
            if (dev != null && isCameraCandidate(dev)) {
                connectDevice(dev, forceRestart = false)
            }
        }
    }

    private fun isCameraCandidate(device: UsbDevice): Boolean {
        if (device.vendorId in KNOWN_CAMERA_VENDOR_IDS) return true
        if (device.deviceClass == UsbConstants.USB_CLASS_STILL_IMAGE) return true
        for (i in 0 until device.interfaceCount) {
            val intf = device.getInterface(i)
            if (intf.interfaceClass == UsbConstants.USB_CLASS_STILL_IMAGE) {
                return true
            }
        }
        return false
    }

    private fun findCandidateDevice(): UsbDevice? {
        val mgr = usbManager ?: return null
        val devices = mgr.deviceList?.values ?: return null
        devices.firstOrNull { it.vendorId == SONY_VENDOR_ID }?.let { return it }
        devices.firstOrNull { dev ->
            (0 until dev.interfaceCount).any { dev.getInterface(it).interfaceClass == UsbConstants.USB_CLASS_STILL_IMAGE }
        }?.let { return it }
        return devices.firstOrNull { isCameraCandidate(it) }
    }

    fun connectUsbCamera(forceReconnect: Boolean = false): JSONObject {
        val mgr = usbManager
        if (mgr == null) {
            state = "unsupported"
            lastError = "当前设备不支持 Android USB Host (OTG)。"
            return buildStatusJson()
        }
        val dev = findCandidateDevice()
        if (dev == null) {
            activeDeviceId = -1
            stopWorker("no_device", "未检测到外接 USB 相机。请开启手机 OTG 并使用支持数据传输的 Type-C 线连接相机。")
            return buildStatusJson()
        }
        connectDevice(dev, forceRestart = forceReconnect)
        return buildStatusJson()
    }

    @Synchronized
    private fun connectDevice(device: UsbDevice, forceRestart: Boolean) {
        val mgr = usbManager ?: return
        val sameDevice = (device.deviceId == activeDeviceId)
        val now = System.currentTimeMillis()

        // Idempotent guard: never kill an active handshake/session or spam duplicate permission dialogs
        // when USB_DEVICE_ATTACHED, onNewIntent, and frontend mount fire back-to-back.
        if (!forceRestart && sameDevice) {
            if (workerRunning.get() && (state == "connecting" || state == "connected" || state == "streaming")) {
                return
            }
            if (state == "awaiting_permission" && !mgr.hasPermission(device) && (now - lastPermissionRequestMs) < PERMISSION_DEDUP_WINDOW_MS) {
                return
            }
        }

        activeDeviceId = device.deviceId
        vendorId = device.vendorId
        productId = device.productId
        deviceModel = (device.productName ?: "").trim().ifEmpty {
            if (device.vendorId == SONY_VENDOR_ID) "Sony Alpha / ZV-E10" else "USB PTP Camera"
        }

        if (!mgr.hasPermission(device)) {
            hasPermission = false
            state = "awaiting_permission"
            hintMessage = "请在系统弹窗中点击「允许」授予 Portrait Craft 访问 ${deviceModel} 的 USB 权限。"
            lastError = ""
            lastPermissionRequestMs = now
            val permIntent = Intent(actionUsbPermission).apply {
                setPackage(activity.packageName)
            }
            val flags = PendingIntent.FLAG_UPDATE_CURRENT or
                (if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) PendingIntent.FLAG_MUTABLE else 0)
            val pendingIntent = PendingIntent.getBroadcast(activity, 0, permIntent, flags)
            mgr.requestPermission(device, pendingIntent)
            return
        }

        hasPermission = true
        lastPermissionRequestMs = 0L
        startWorkerForDevice(device, forceReset = forceRestart || state == "error")
    }

    fun disconnectUsbCamera(): JSONObject {
        activeDeviceId = -1
        lastPermissionRequestMs = 0L
        stopWorker("idle", "已主动断开 USB 相机连接")
        return buildStatusJson()
    }

    fun setLiveViewEnabled(enabled: Boolean): JSONObject {
        val prev = liveViewEnabled.getAndSet(enabled)
        if (prev && !enabled) {
            liveViewReady = false
            currentFps = 0
            latestLiveJpeg.set(null)
            if (state == "streaming" && pcRemoteActive) {
                state = "connected"
            }
        }
        return buildStatusJson()
    }

    fun setCaptureFormatFilter(mode: String): JSONObject {
        captureFormatFilter = when (mode.trim().lowercase(Locale.US)) {
            "jpeg_only" -> "jpeg_only"
            "raw_only" -> "raw_only"
            else -> "raw_and_jpeg"
        }
        return buildStatusJson()
    }

    fun triggerShutter(): JSONObject {
        val out = JSONObject()
        if (!workerRunning.get() || !pcRemoteActive) {
            out.put("ok", false)
            out.put("error", "相机尚未进入联机状态，无法触发远程快门。")
            return out
        }
        shutterRequested.set(true)
        out.put("ok", true)
        return out
    }

    fun getLatestLiveJpeg(): ByteArray? = latestLiveJpeg.get()

    fun getFrameSeq(): Long = frameSeq.get()

    fun getCaptureFile(captureId: String): PendingCapture? = captureMap[captureId]

    fun ackCapture(captureId: String): Boolean {
        val removed = captureMap.remove(captureId)
        captureOrder.remove(captureId)
        if (removed != null) {
            try {
                if (removed.file.exists()) removed.file.delete()
            } catch (_: Exception) {
            }
            return true
        }
        return false
    }

    fun buildStatusJson(): JSONObject {
        val captures = JSONArray()
        for (id in captureOrder) {
            val item = captureMap[id] ?: continue
            captures.put(
                JSONObject().apply {
                    put("captureId", item.captureId)
                    put("filename", item.filename)
                    put("sizeBytes", item.sizeBytes)
                    put("isRaw", item.isRaw)
                    put("createdAtMs", item.createdAtMs)
                },
            )
        }
        return JSONObject().apply {
            put("state", state)
            put("protocolMode", protocolMode)
            put("supportsLiveView", supportsLiveView)
            put("liveViewEnabled", liveViewEnabled.get())
            put("captureFormatFilter", captureFormatFilter)
            put("model", deviceModel)
            put("vendorId", vendorId)
            put("productId", productId)
            put("isSony", vendorId == SONY_VENDOR_ID)
            put("hasPermission", hasPermission)
            put("pcRemoteActive", pcRemoteActive)
            put("liveViewReady", liveViewReady)
            put("fps", currentFps)
            put("frameSeq", frameSeq.get())
            put("hintMessage", hintMessage)
            put("lastError", lastError)
            put("pendingCaptures", captures)
        }
    }

    fun shutdown() {
        stopWorker("idle", "")
        if (receiverRegistered) {
            try {
                activity.unregisterReceiver(usbReceiver)
            } catch (_: Exception) {
            }
            receiverRegistered = false
        }
        clearStaleCaptureFiles()
    }

    @Synchronized
    private fun stopWorker(nextState: String, nextHint: String) {
        workerRunning.set(false)
        shutterRequested.set(false)
        val t = workerThread
        workerThread = null
        if (t != null && t !== Thread.currentThread()) {
            t.interrupt()
            try {
                t.join(900)
            } catch (_: InterruptedException) {
            }
        }
        pcRemoteActive = false
        liveViewReady = false
        supportsLiveView = false
        protocolMode = "none"
        currentFps = 0
        latestLiveJpeg.set(null)
        state = nextState
        hintMessage = nextHint
    }

    @Synchronized
    private fun startWorkerForDevice(device: UsbDevice, forceReset: Boolean) {
        stopWorker("connecting", "正在握手连接 ${deviceModel}…")
        workerRunning.set(true)
        val t = Thread(
            { runAutoHealingSupervisor(device, initialForceReset = forceReset) },
            "Camera-PTP-Worker",
        ).apply { isDaemon = true }
        workerThread = t
        t.start()
    }

    private fun shouldKeepCaptureByFilter(isRaw: Boolean): Boolean {
        return when (captureFormatFilter) {
            "jpeg_only" -> !isRaw
            "raw_only" -> isRaw
            else -> true
        }
    }

    /**
     * Outer supervisor loop: automatically heals transient USB hiccups via PTP Class Reset (0x66)
     * and CLEAR_FEATURE(ENDPOINT_HALT) as long as the camera remains physically attached.
     */
    private fun runAutoHealingSupervisor(initialDevice: UsbDevice, initialForceReset: Boolean = false) {
        var consecutiveFailures = 0
        var activeDevice: UsbDevice? = initialDevice
        var forceResetNextAttempt = initialForceReset

        while (workerRunning.get()) {
            val dev = activeDevice ?: findCandidateDevice()
            if (dev == null) {
                activeDeviceId = -1
                state = "no_device"
                hintMessage = "相机 USB 连接已断开，请重新插好数据线。"
                break
            }
            if (usbManager?.hasPermission(dev) != true) {
                hasPermission = false
                state = "permission_denied"
                hintMessage = "USB 相机权限已失效，请点击重新连接。"
                break
            }

            val outcome = runSingleSession(dev, forceResetBeforeHandshake = forceResetNextAttempt)
            if (!workerRunning.get()) break

            when (outcome) {
                SessionOutcome.NEED_PC_REMOTE_MENU -> break
                SessionOutcome.STOPPED -> break
                SessionOutcome.RECOVERABLE_ERROR -> {
                    consecutiveFailures += 1
                    forceResetNextAttempt = true
                    if (consecutiveFailures >= MAX_AUTO_RECONNECTS) {
                        state = "error"
                        if (lastError.isBlank()) {
                            lastError = "USB 通信连续中断，请检查数据线后点击重连。"
                        }
                        break
                    }
                    state = "connecting"
                    hintMessage = "连接短暂波动，正在自动复位重连（第 $consecutiveFailures/$MAX_AUTO_RECONNECTS 次）…"
                    try {
                        Thread.sleep(450)
                    } catch (_: InterruptedException) {
                        break
                    }
                    activeDevice = findCandidateDevice()
                }
                SessionOutcome.HAD_ACTIVITY_THEN_DROPPED -> {
                    consecutiveFailures = 0
                    forceResetNextAttempt = true
                    state = "connecting"
                    hintMessage = "正在自动恢复相机 OTG 连接…"
                    try {
                        Thread.sleep(350)
                    } catch (_: InterruptedException) {
                        break
                    }
                    activeDevice = findCandidateDevice()
                }
            }
        }

        pcRemoteActive = false
        liveViewReady = false
        supportsLiveView = false
        protocolMode = "none"
        currentFps = 0
        workerRunning.set(false)
    }

    private enum class SessionOutcome {
        STOPPED,
        NEED_PC_REMOTE_MENU,
        RECOVERABLE_ERROR,
        HAD_ACTIVITY_THEN_DROPPED,
    }

    private fun runSingleSession(
        device: UsbDevice,
        forceResetBeforeHandshake: Boolean,
    ): SessionOutcome {
        val mgr = usbManager ?: return SessionOutcome.STOPPED
        var connection: UsbDeviceConnection? = null
        var claimedInterface: UsbInterface? = null
        var transport: PtpTransport? = null
        var hadStableActivity = false

        try {
            // 1. Locate Still Image PTP interface; detect Mass Storage misconfiguration cleanly.
            var ptpIntf: UsbInterface? = null
            var hasMassStorage = false
            for (i in 0 until device.interfaceCount) {
                val intf = device.getInterface(i)
                if (intf.interfaceClass == UsbConstants.USB_CLASS_STILL_IMAGE) {
                    ptpIntf = intf
                    break
                }
                if (intf.interfaceClass == UsbConstants.USB_CLASS_MASS_STORAGE) {
                    hasMassStorage = true
                }
            }
            if (ptpIntf == null && hasMassStorage) {
                state = "need_pc_remote_menu"
                hintMessage = if (device.vendorId == SONY_VENDOR_ID) {
                    "已检测到索尼相机（当前为 USB 海量存储模式）。请在相机 MENU → 网络 →【PC 遥控功能】设为【开】，保存目的地选【电脑+拍摄装置】。"
                } else {
                    "已检测到相机处于大容量存储（读卡器）模式。请将相机 USB 连接模式切换为【PTP / MTP / 电脑遥控】后重连。"
                }
                lastError = ""
                return SessionOutcome.NEED_PC_REMOTE_MENU
            }
            if (ptpIntf == null) {
                for (i in 0 until device.interfaceCount) {
                    val intf = device.getInterface(i)
                    var hasIn = false
                    var hasOut = false
                    for (e in 0 until intf.endpointCount) {
                        val ep = intf.getEndpoint(e)
                        if (ep.type == UsbConstants.USB_ENDPOINT_XFER_BULK) {
                            if (ep.direction == UsbConstants.USB_DIR_IN) hasIn = true
                            if (ep.direction == UsbConstants.USB_DIR_OUT) hasOut = true
                        }
                    }
                    if (hasIn && hasOut) {
                        ptpIntf = intf
                        break
                    }
                }
            }
            if (ptpIntf == null) {
                lastError = "未在 USB 设备上找到 PTP 相机通信接口。"
                return SessionOutcome.RECOVERABLE_ERROR
            }

            var epOut: UsbEndpoint? = null
            var epIn: UsbEndpoint? = null
            for (e in 0 until ptpIntf.endpointCount) {
                val ep = ptpIntf.getEndpoint(e)
                when {
                    ep.type == UsbConstants.USB_ENDPOINT_XFER_BULK && ep.direction == UsbConstants.USB_DIR_OUT -> epOut = ep
                    ep.type == UsbConstants.USB_ENDPOINT_XFER_BULK && ep.direction == UsbConstants.USB_DIR_IN -> epIn = ep
                }
            }
            if (epOut == null || epIn == null) {
                lastError = "USB 相机端点不完整（缺少 Bulk IN/OUT）。"
                return SessionOutcome.RECOVERABLE_ERROR
            }

            connection = mgr.openDevice(device)
            if (connection == null) {
                lastError = "无法打开 USB 相机连接，请检查数据线或重新授予权限。"
                return SessionOutcome.RECOVERABLE_ERROR
            }
            if (!connection.claimInterface(ptpIntf, true)) {
                lastError = "无法独占相机 USB 接口（可能被系统相册或其他 App 占用）。"
                return SessionOutcome.RECOVERABLE_ERROR
            }
            claimedInterface = ptpIntf
            transport = PtpTransport(connection, ptpIntf.id, epOut, epIn)

            if (forceResetBeforeHandshake) {
                transport.resetPtpInterface()
            } else {
                transport.clearEndpointHaltsAndDrain()
            }

            // 2. Standard PTP OpenSession with Class-Reset self-healing.
            var openRc = try {
                transport.commandNoData(OP_OPEN_SESSION, intArrayOf(1), timeoutMs = 1500)
            } catch (_: Exception) {
                -1
            }
            if (openRc != RC_OK && openRc != RC_SESSION_ALREADY_OPEN) {
                transport.resetPtpInterface()
                try {
                    transport.commandNoData(OP_CLOSE_SESSION, IntArray(0), timeoutMs = 800)
                } catch (_: Exception) {
                }
                transport.resetTransactionCounter()
                openRc = transport.commandNoData(OP_OPEN_SESSION, intArrayOf(1), timeoutMs = 2000)
            } else if (openRc == RC_SESSION_ALREADY_OPEN) {
                try {
                    transport.commandNoData(OP_CLOSE_SESSION, IntArray(0), timeoutMs = 800)
                } catch (_: Exception) {
                }
                transport.resetTransactionCounter()
                openRc = transport.commandNoData(OP_OPEN_SESSION, intArrayOf(1), timeoutMs = 2000)
            }
            if (openRc != RC_OK && openRc != RC_SESSION_ALREADY_OPEN) {
                lastError = "相机 OpenSession 失败（0x${openRc.toString(16)}）"
                return SessionOutcome.RECOVERABLE_ERROR
            }

            // 3. GetDeviceInfo: inspect model & determine Sony PC Remote vs Generic PTP auto-capture.
            val devInfoRes = transport.commandGetData(OP_GET_DEVICE_INFO, IntArray(0), timeoutMs = 2500)
            val parsedInfo = parseDeviceInfo(devInfoRes.data)
            if (parsedInfo.model.isNotEmpty()) {
                deviceModel = parsedInfo.model
            }

            if (parsedInfo.operations.contains(OP_SONY_SDIO_CONNECT)) {
                return runSonyPcRemoteSession(transport) { hadStableActivity = true }
            }

            // Sony camera in plain MTP mode cannot stream live view or push captures; guide user cleanly.
            if (device.vendorId == SONY_VENDOR_ID) {
                state = "need_pc_remote_menu"
                val displayName = deviceModel.ifEmpty { "索尼相机" }
                hintMessage =
                    "已识别到 $displayName（当前为普通文件传输/MTP模式）。请在相机 MENU → 网络 →【PC 遥控功能】设为【开】，保存目的地选【电脑+拍摄装置】。"
                lastError = ""
                return SessionOutcome.NEED_PC_REMOTE_MENU
            }

            // Non-Sony PTP camera (Canon / Nikon / Fujifilm / Panasonic / etc.): standard PTP auto-capture!
            if (parsedInfo.operations.contains(OP_GET_STORAGE_IDS) &&
                parsedInfo.operations.contains(OP_GET_OBJECT_HANDLES)
            ) {
                return runGenericPtpSession(transport, parsedInfo) { hadStableActivity = true }
            }

            state = "need_pc_remote_menu"
            hintMessage = "已识别到 ${deviceModel.ifEmpty { "USB 相机" }}，但当前 USB 模式不支持 PTP 联机读取，请在相机菜单中开启 PTP/电脑联机模式。"
            lastError = ""
            return SessionOutcome.NEED_PC_REMOTE_MENU
        } catch (_: InterruptedException) {
            return SessionOutcome.STOPPED
        } catch (ex: Exception) {
            if (!workerRunning.get()) return SessionOutcome.STOPPED
            lastError = ex.message ?: "USB PTP 会话发生异常"
            return if (hadStableActivity) {
                SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
            } else {
                SessionOutcome.RECOVERABLE_ERROR
            }
        } finally {
            try {
                transport?.commandNoData(OP_CLOSE_SESSION, IntArray(0), timeoutMs = 300)
            } catch (_: Exception) {
            }
            try {
                if (connection != null && claimedInterface != null) {
                    connection.releaseInterface(claimedInterface)
                }
            } catch (_: Exception) {
            }
            try {
                connection?.close()
            } catch (_: Exception) {
            }
            pcRemoteActive = false
            liveViewReady = false
            supportsLiveView = false
            protocolMode = "none"
            currentFps = 0
        }
    }

    /**
     * Sony PC Remote (SDIO) session:
     * - Full-speed 0xFFFFC002 Live View ONLY while `liveViewEnabled` is true
     * - Fast 200ms 0x9209 ObjectInMemory monitoring while monitor is closed (instant shoot & transfer)
     * - 450ms (150ms during shutter burst) 0x9209 monitoring while monitor is open.
     */
    private fun runSonyPcRemoteSession(
        transport: PtpTransport,
        markStable: () -> Unit,
    ): SessionOutcome {
        val c1 = transport.commandGetData(OP_SONY_SDIO_CONNECT, intArrayOf(1, 0, 0), timeoutMs = 2500)
        if (c1.responseCode != RC_OK) {
            throw IllegalStateException("Sony SDIO_Connect(1) 失败：0x${c1.responseCode.toString(16)}")
        }
        val c2 = transport.commandGetData(OP_SONY_SDIO_CONNECT, intArrayOf(2, 0, 0), timeoutMs = 2500)
        if (c2.responseCode != RC_OK) {
            throw IllegalStateException("Sony SDIO_Connect(2) 失败：0x${c2.responseCode.toString(16)}")
        }

        var negotiatedProtocol = SONY_PROTOCOL_2_00
        for (attempt in 0 until 8) {
            if (!workerRunning.get()) return SessionOutcome.STOPPED
            val ext3 = transport.commandGetData(
                OP_SONY_SDIO_GET_EXT_DEVICE_INFO,
                intArrayOf(SONY_PROTOCOL_3_00, 1),
                timeoutMs = 2500,
            )
            if (ext3.responseCode == RC_OK && ext3.data.size >= 4) {
                negotiatedProtocol = SONY_PROTOCOL_3_00
                break
            }
            val ext2 = transport.commandGetData(
                OP_SONY_SDIO_GET_EXT_DEVICE_INFO,
                intArrayOf(SONY_PROTOCOL_2_00),
                timeoutMs = 2500,
            )
            if (ext2.responseCode == RC_OK && ext2.data.size >= 4) {
                negotiatedProtocol = SONY_PROTOCOL_2_00
                break
            }
            Thread.sleep(100)
        }

        val c3 = transport.commandGetData(OP_SONY_SDIO_CONNECT, intArrayOf(3, 0, 0), timeoutMs = 2500)
        if (c3.responseCode != RC_OK) {
            throw IllegalStateException("Sony SDIO_Connect(3) 失败：0x${c3.responseCode.toString(16)}")
        }

        drainStalePreConnectCapture(transport, negotiatedProtocol)

        protocolMode = "sony_pc_remote"
        supportsLiveView = true
        pcRemoteActive = true
        state = "connected"
        hintMessage = "已连接 ${deviceModel.ifEmpty { "Sony 相机" }}（拍照自动导原片）"
        lastError = ""
        markStable()

        var lastPropPollMs = 0L
        var fastCapturePollUntilMs = 0L
        var checkCaptureNow = false
        var fpsWindowStart = System.currentTimeMillis()
        var fpsWindowFrames = 0
        var consecutiveIoErrors = 0
        var invalidLvCount = 0
        var streamedAnyFrame = false

        while (workerRunning.get()) {
            val now = System.currentTimeMillis()
            val wantLive = liveViewEnabled.get()

            // 1. Remote soft-shutter triggered from phone UI
            if (shutterRequested.getAndSet(false)) {
                try {
                    triggerSonySoftShutter(transport)
                    fastCapturePollUntilMs = System.currentTimeMillis() + 7000L
                    checkCaptureNow = true
                } catch (ex: Exception) {
                    lastError = "遥控快门执行失败：${ex.message}"
                }
            }

            // 2. Poll 0xD215 (ObjectInMemory) and pull any newly shot RAW/JPEG photos.
            val inFastCaptureWindow = now < fastCapturePollUntilMs
            val pollIntervalMs = when {
                inFastCaptureWindow -> 150L
                !wantLive -> 220L // Monitor closed: dedicated fast shoot-and-transfer polling.
                else -> 450L      // Monitor open: sub-half-second shutter response with ~28fps live view.
            }
            val shouldPollCapture = checkCaptureNow || (now - lastPropPollMs >= pollIntervalMs)
            if (shouldPollCapture) {
                lastPropPollMs = now
                val forcedCheck = checkCaptureNow
                checkCaptureNow = false
                try {
                    val result = pollAndPullSonyCapturedImages(transport, negotiatedProtocol, forcedCheck)
                    consecutiveIoErrors = 0
                    if (result.pulledCount > 0) {
                        // Keep fast polling briefly in case RAW+JPG second file is still flushing.
                        fastCapturePollUntilMs = System.currentTimeMillis() + 3000L
                    }
                    if (wantLive && !liveViewReady && result.liveViewStatus == 0) {
                        hintMessage = "相机实时取景暂未开启，请将相机切至拍照档并退出菜单/回放画面。"
                    }
                } catch (_: InterruptedException) {
                    return SessionOutcome.STOPPED
                } catch (ex: Exception) {
                    lastError = "同步相机状态波动：${ex.message}"
                    return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                }
            }

            // 3. When Live View monitor is closed, sleep briefly so CPU/USB stay idle until shutter or monitor open.
            if (!wantLive) {
                if (liveViewReady || currentFps > 0) {
                    liveViewReady = false
                    currentFps = 0
                    latestLiveJpeg.set(null)
                    if (state == "streaming") state = "connected"
                }
                Thread.sleep(35)
                continue
            }

            // 4. Pull LiveView frame from virtual object handle 0xFFFFC002 at full camera frame rate.
            try {
                val lv = transport.commandGetData(
                    OP_GET_OBJECT,
                    intArrayOf(HANDLE_LIVE_VIEW),
                    timeoutMs = 1500,
                )
                when (lv.responseCode) {
                    RC_OK -> {
                        consecutiveIoErrors = 0
                        invalidLvCount = 0
                        val jpeg = extractSonyLiveViewJpeg(lv.data)
                        if (jpeg != null) {
                            latestLiveJpeg.set(jpeg)
                            frameSeq.incrementAndGet()
                            liveViewReady = true
                            streamedAnyFrame = true
                            state = "streaming"
                            hintMessage = "已连接 ${deviceModel.ifEmpty { "Sony 相机" }}（拍照自动导原片）"
                            fpsWindowFrames += 1
                            val elapsed = System.currentTimeMillis() - fpsWindowStart
                            if (elapsed >= 1000L) {
                                currentFps = ((fpsWindowFrames * 1000L) / elapsed).toInt()
                                fpsWindowFrames = 0
                                fpsWindowStart = System.currentTimeMillis()
                            }
                        }
                    }
                    RC_ACCESS_DENIED, RC_DEVICE_BUSY -> {
                        // Sony cameras return AccessDenied/Busy on 0xFFFFC002 during physical shutter exposure/flush.
                        consecutiveIoErrors = 0
                        checkCaptureNow = true
                        fastCapturePollUntilMs = System.currentTimeMillis() + 5000L
                        Thread.sleep(25)
                    }
                    RC_INVALID_OBJECT_HANDLE -> {
                        consecutiveIoErrors = 0
                        invalidLvCount += 1
                        if (invalidLvCount == 3 && !streamedAnyFrame) {
                            // Some older Alpha firmware expects one GetObjectInfo(0xFFFFC002) probe first.
                            try {
                                transport.commandGetData(OP_GET_OBJECT_INFO, intArrayOf(HANDLE_LIVE_VIEW), timeoutMs = 1200)
                            } catch (_: Exception) {
                            }
                        }
                        if (invalidLvCount >= 12 && !liveViewReady) {
                            hintMessage = "相机暂未输出实时取景，请退出相机菜单或确认处于拍照档（按快门仍可自动传原片）。"
                        }
                        Thread.sleep(45)
                    }
                    else -> {
                        consecutiveIoErrors += 1
                        if (consecutiveIoErrors >= 10) {
                            lastError = "实时取景响应异常（0x${lv.responseCode.toString(16)}）"
                            return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                        }
                        Thread.sleep(30)
                    }
                }
            } catch (_: InterruptedException) {
                return SessionOutcome.STOPPED
            } catch (ex: Exception) {
                consecutiveIoErrors += 1
                if (!workerRunning.get()) return SessionOutcome.STOPPED
                lastError = "USB 传输波动：${ex.message ?: "正在自动恢复"}"
                if (consecutiveIoErrors >= 2) {
                    return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                }
                Thread.sleep(40)
            }
        }
        return SessionOutcome.STOPPED
    }

    /**
     * Standard ISO 15740 PTP session for non-Sony OTG cameras (Canon, Nikon, Fujifilm, etc.):
     * Snapshots existing SD card handles on connect, then polls storage handles every 350ms to
     * auto-transfer newly shot photos ("拍一张传一张") without importing historical archives.
     */
    private fun runGenericPtpSession(
        transport: PtpTransport,
        deviceInfo: ParsedDeviceInfo,
        markStable: () -> Unit,
    ): SessionOutcome {
        val knownHandles = HashSet<Int>(512)
        val initialHandles = enumerateStorageObjectHandles(transport)
        knownHandles.addAll(initialHandles)

        protocolMode = "generic_ptp"
        supportsLiveView = false
        pcRemoteActive = true
        liveViewReady = false
        state = "connected"
        val displayName = deviceModel.ifEmpty { "PTP 相机" }
        hintMessage = "已连接 $displayName（OTG 拍一张传一张模式；按机身快门自动导图）"
        lastError = ""
        markStable()

        val supportsCapture = deviceInfo.operations.contains(OP_INITIATE_CAPTURE)
        var consecutiveErrors = 0

        while (workerRunning.get()) {
            if (shutterRequested.getAndSet(false)) {
                if (supportsCapture) {
                    try {
                        val rc = transport.commandNoData(OP_INITIATE_CAPTURE, intArrayOf(0, 0), timeoutMs = 3000)
                        if (rc != RC_OK) {
                            lastError = "相机拒绝远程快门（0x${rc.toString(16)}），请直接按相机机身快门拍摄。"
                        }
                    } catch (ex: Exception) {
                        lastError = "触发快门失败：${ex.message}"
                    }
                } else {
                    lastError = "$displayName 当前模式不支持手机软快门，请直接按相机机身快门拍摄（会自动回传）。"
                }
            }

            try {
                val currentHandles = enumerateStorageObjectHandles(transport)
                consecutiveErrors = 0
                for (handle in currentHandles) {
                    if (!workerRunning.get()) return SessionOutcome.STOPPED
                    if (knownHandles.contains(handle)) continue

                    val infoRes = transport.commandGetData(
                        OP_GET_OBJECT_INFO,
                        intArrayOf(handle),
                        timeoutMs = 2500,
                    )
                    if (infoRes.responseCode == RC_DEVICE_BUSY) {
                        // Camera still flushing file to card; retry next tick without marking known.
                        continue
                    }
                    if (infoRes.responseCode != RC_OK || infoRes.data.size < 52) {
                        knownHandles.add(handle)
                        continue
                    }

                    val objectFormat = readU16Le(infoRes.data, 4)
                    val compressedSize = readU32Le(infoRes.data, 8).toLong() and 0xFFFFFFFFL
                    if (objectFormat == OFC_ASSOCIATION || objectFormat == 0) {
                        knownHandles.add(handle)
                        continue
                    }
                    if (compressedSize <= 0L) {
                        // File still being written; wait for next poll.
                        continue
                    }

                    val rawName = readPtpStringAt(infoRes.data, 52).trim()
                    val classified = classifyObjectFormatAndName(objectFormat, rawName, fallbackPrefix = "CAM")
                    if (!classified.supported) {
                        knownHandles.add(handle)
                        continue
                    }
                    if (!shouldKeepCaptureByFilter(classified.isRaw)) {
                        knownHandles.add(handle)
                        continue
                    }

                    val captureId = UUID.randomUUID().toString().replace("-", "").take(16)
                    val targetFile = File(captureDir, "${captureId}_${classified.safeName}")
                    val rc = FileOutputStream(targetFile).use { fos ->
                        transport.commandGetDataToStream(
                            OP_GET_OBJECT,
                            intArrayOf(handle),
                            fos,
                            timeoutMs = 30000,
                        )
                    }
                    if (rc == RC_OK && targetFile.exists() && targetFile.length() > 0L) {
                        knownHandles.add(handle)
                        enqueueCapture(
                            PendingCapture(
                                captureId = captureId,
                                filename = classified.safeName,
                                file = targetFile,
                                sizeBytes = targetFile.length(),
                                isRaw = classified.isRaw,
                                createdAtMs = System.currentTimeMillis(),
                            ),
                        )
                    } else {
                        targetFile.delete()
                        if (rc != RC_DEVICE_BUSY) {
                            knownHandles.add(handle)
                        }
                    }
                }
            } catch (_: InterruptedException) {
                return SessionOutcome.STOPPED
            } catch (ex: Exception) {
                consecutiveErrors += 1
                if (!workerRunning.get()) return SessionOutcome.STOPPED
                lastError = "PTP 监听波动：${ex.message}"
                if (consecutiveErrors >= 3) {
                    return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                }
            }

            Thread.sleep(350)
        }
        return SessionOutcome.STOPPED
    }

    private fun enumerateStorageObjectHandles(transport: PtpTransport): List<Int> {
        val out = ArrayList<Int>()
        val stRes = transport.commandGetData(OP_GET_STORAGE_IDS, IntArray(0), timeoutMs = 2000)
        if (stRes.responseCode != RC_OK || stRes.data.size < 4) return out
        val storageIds = readU32Array(stRes.data, 0)
        for (sid in storageIds) {
            if (!workerRunning.get()) break
            // StorageID = sid, ObjectFormatCode = 0 (all), Association = 0 (all objects in storage)
            val handlesRes = transport.commandGetData(
                OP_GET_OBJECT_HANDLES,
                intArrayOf(sid, 0, 0),
                timeoutMs = 3000,
            )
            if (handlesRes.responseCode == RC_OK && handlesRes.data.size >= 4) {
                val handles = readU32Array(handlesRes.data, 0)
                for (h in handles) {
                    out.add(h)
                }
            }
        }
        return out
    }

    private fun drainStalePreConnectCapture(transport: PtpTransport, negotiatedProtocol: Int) {
        for (i in 0 until 4) {
            val props = transport.commandGetData(OP_SONY_SDIO_GET_ALL_EXT_PROP_INFO, IntArray(0), timeoutMs = 1500)
            if (props.responseCode != RC_OK) break
            val inMem = findSonyUint16Prop(props.data, PROP_SONY_OBJECT_IN_MEMORY, negotiatedProtocol) ?: break
            if (inMem >= 0x8000) {
                val oi = transport.commandGetData(OP_GET_OBJECT_INFO, intArrayOf(HANDLE_CAPTURED_IMAGE), timeoutMs = 1500)
                if (oi.responseCode == RC_OK) {
                    transport.commandGetDataToStream(
                        OP_GET_OBJECT,
                        intArrayOf(HANDLE_CAPTURED_IMAGE),
                        NullOutputStream(),
                        timeoutMs = 10000,
                    )
                } else {
                    break
                }
            } else {
                break
            }
        }
    }

    private fun triggerSonySoftShutter(transport: PtpTransport) {
        val press = byteArrayOf(0x02, 0x00)
        val release = byteArrayOf(0x01, 0x00)
        var halfPressed = false
        var fullPressed = false
        try {
            transport.commandSendData(OP_SONY_SDIO_CONTROL_DEVICE, intArrayOf(CTRL_SONY_SHUTTER_HALF), press, timeoutMs = 1500)
            halfPressed = true
            // Give AF-S / Eye-AF lenses time to lock focus before full shutter press.
            Thread.sleep(180)
            transport.commandSendData(OP_SONY_SDIO_CONTROL_DEVICE, intArrayOf(CTRL_SONY_SHUTTER_FULL), press, timeoutMs = 1500)
            fullPressed = true
            Thread.sleep(150)
        } finally {
            if (fullPressed) {
                try {
                    transport.commandSendData(OP_SONY_SDIO_CONTROL_DEVICE, intArrayOf(CTRL_SONY_SHUTTER_FULL), release, timeoutMs = 1500)
                } catch (_: Exception) {
                }
            }
            if (halfPressed) {
                try {
                    transport.commandSendData(OP_SONY_SDIO_CONTROL_DEVICE, intArrayOf(CTRL_SONY_SHUTTER_HALF), release, timeoutMs = 1500)
                } catch (_: Exception) {
                }
            }
        }
    }

    private data class SonyPollResult(
        val pulledCount: Int,
        val liveViewStatus: Int?,
    )

    private data class ClassifiedPhoto(
        val supported: Boolean,
        val isRaw: Boolean,
        val safeName: String,
    )

    private fun classifyObjectFormatAndName(
        objectFormat: Int,
        rawName: String,
        fallbackPrefix: String,
    ): ClassifiedPhoto {
        val lower = rawName.lowercase(Locale.US)
        val isExplicitJpeg = objectFormat == OFC_EXIF_JPEG || lower.endsWith(".jpg") || lower.endsWith(".jpeg")
        val isExplicitRaster = isExplicitJpeg ||
            objectFormat == OFC_PNG ||
            objectFormat == OFC_BMP ||
            objectFormat == OFC_HEIF ||
            RASTER_EXTENSIONS.any { lower.endsWith(it) }
        val isExplicitRaw = !isExplicitRaster && (
            RAW_EXTENSIONS.any { lower.endsWith(it) } ||
                objectFormat == OFC_SONY_ARW ||
                objectFormat == OFC_CANON_CR2 ||
                objectFormat == OFC_CANON_CR3 ||
                objectFormat == OFC_TIFF_EP ||
                objectFormat == OFC_TIFF ||
                (objectFormat == OFC_NIKON_NEF && (lower.isEmpty() || lower.endsWith(".nef") || lower.endsWith(".arw") || lower.endsWith(".raf")))
            )

        if (!isExplicitRaster && !isExplicitRaw) {
            // For Sony virtual capture handle (0xFFFFC001), unknown non-zero format is treated as RAW.
            if (fallbackPrefix == "SONY") {
                val seq = captureCounter++
                val name = sanitizeFilename(
                    if (rawName.length >= 4) rawName else "SONY_${String.format(Locale.US, "%04d", seq)}.ARW",
                )
                return ClassifiedPhoto(supported = true, isRaw = true, safeName = name)
            }
            return ClassifiedPhoto(supported = false, isRaw = false, safeName = "")
        }

        val seq = captureCounter++
        val fallbackExt = if (isExplicitRaw) "ARW" else "JPG"
        val safeName = sanitizeFilename(
            if (rawName.length >= 4) rawName else "${fallbackPrefix}_${String.format(Locale.US, "%04d", seq)}.$fallbackExt",
        )
        return ClassifiedPhoto(supported = true, isRaw = isExplicitRaw, safeName = safeName)
    }

    private fun pollAndPullSonyCapturedImages(
        transport: PtpTransport,
        negotiatedProtocol: Int,
        probeEvenIfUnknown: Boolean,
    ): SonyPollResult {
        var pulled = 0
        var lastLvStatus: Int? = null
        for (round in 0 until 6) {
            if (!workerRunning.get()) break
            val propRes = transport.commandGetData(
                OP_SONY_SDIO_GET_ALL_EXT_PROP_INFO,
                IntArray(0),
                timeoutMs = 1500,
            )
            val objInMem = if (propRes.responseCode == RC_OK) {
                if (round == 0) {
                    lastLvStatus = findSonyUint16Prop(propRes.data, PROP_SONY_LIVE_VIEW_STATUS, negotiatedProtocol)
                }
                findSonyUint16Prop(propRes.data, PROP_SONY_OBJECT_IN_MEMORY, negotiatedProtocol)
            } else {
                null
            }
            val hasImage = if (objInMem != null) {
                objInMem >= 0x8000
            } else {
                probeEvenIfUnknown && round == 0
            }
            if (!hasImage) break

            val infoRes = transport.commandGetData(
                OP_GET_OBJECT_INFO,
                intArrayOf(HANDLE_CAPTURED_IMAGE),
                timeoutMs = 2000,
            )
            if (infoRes.responseCode != RC_OK || infoRes.data.size < 52) {
                break
            }
            val objectFormat = readU16Le(infoRes.data, 4)
            if (objectFormat == 0) break

            val rawName = readPtpStringAt(infoRes.data, 52).trim()
            val classified = classifyObjectFormatAndName(objectFormat, rawName, fallbackPrefix = "SONY")

            // If user filtered out this format (e.g. JPEG-only during RAW+JPEG shoot), drain camera SDRAM
            // into NullOutputStream without writing phone cache or transferring to WebView!
            if (!shouldKeepCaptureByFilter(classified.isRaw)) {
                val drainRc = transport.commandGetDataToStream(
                    OP_GET_OBJECT,
                    intArrayOf(HANDLE_CAPTURED_IMAGE),
                    NullOutputStream(),
                    timeoutMs = 25000,
                )
                if (drainRc != RC_OK) break
                continue
            }

            val captureId = UUID.randomUUID().toString().replace("-", "").take(16)
            val targetFile = File(captureDir, "${captureId}_${classified.safeName}")
            val rc = FileOutputStream(targetFile).use { fos ->
                transport.commandGetDataToStream(
                    OP_GET_OBJECT,
                    intArrayOf(HANDLE_CAPTURED_IMAGE),
                    fos,
                    timeoutMs = 30000,
                )
            }

            if (rc == RC_OK && targetFile.exists() && targetFile.length() > 0L) {
                enqueueCapture(
                    PendingCapture(
                        captureId = captureId,
                        filename = classified.safeName,
                        file = targetFile,
                        sizeBytes = targetFile.length(),
                        isRaw = classified.isRaw,
                        createdAtMs = System.currentTimeMillis(),
                    ),
                )
                pulled += 1
            } else {
                targetFile.delete()
                break
            }
        }
        return SonyPollResult(pulledCount = pulled, liveViewStatus = lastLvStatus)
    }

    private fun enqueueCapture(item: PendingCapture) {
        captureMap[item.captureId] = item
        captureOrder.addLast(item.captureId)
        while (captureOrder.size > MAX_PENDING_CAPTURES) {
            val oldestId = captureOrder.pollFirst() ?: break
            val old = captureMap.remove(oldestId)
            try {
                old?.file?.delete()
            } catch (_: Exception) {
            }
        }
    }

    private fun sanitizeFilename(name: String): String {
        val base = name.substringAfterLast('/').substringAfterLast('\\')
        val cleaned = base.replace(Regex("[^A-Za-z0-9._-]"), "_")
        return cleaned.ifEmpty { "CAM_${System.currentTimeMillis()}.JPG" }
    }

    private fun extractSonyLiveViewJpeg(data: ByteArray): ByteArray? {
        if (data.size < 16) return null
        val headerOffset = readU32Le(data, 0)
        val jpegSize = readU32Le(data, 4)
        if (headerOffset in 0 until (data.size - 2) &&
            (data[headerOffset].toInt() and 0xFF) == 0xFF &&
            (data[headerOffset + 1].toInt() and 0xFF) == 0xD8
        ) {
            val end = if (jpegSize > 128 && headerOffset.toLong() + jpegSize.toLong() <= data.size.toLong()) {
                headerOffset + jpegSize
            } else {
                data.size
            }
            return data.copyOfRange(headerOffset, end)
        }
        val scanLimit = minOf(data.size - 3, 1024)
        for (i in 0 until scanLimit) {
            if ((data[i].toInt() and 0xFF) == 0xFF &&
                (data[i + 1].toInt() and 0xFF) == 0xD8 &&
                (data[i + 2].toInt() and 0xFF) == 0xFF
            ) {
                return data.copyOfRange(i, data.size)
            }
        }
        return null
    }

    private data class ParsedDeviceInfo(
        val manufacturer: String,
        val model: String,
        val operations: Set<Int>,
    )

    private fun parseDeviceInfo(data: ByteArray): ParsedDeviceInfo {
        if (data.size < 12) return ParsedDeviceInfo("", "", emptySet())
        var off = 0
        try {
            off += 8
            off = skipPtpString(data, off)
            off += 2
            val ops = readU16Array(data, off)
            off = ops.nextOffset
            off = skipU16Array(data, off)
            off = skipU16Array(data, off)
            off = skipU16Array(data, off)
            off = skipU16Array(data, off)
            val manufacturer = readPtpStringWithOffset(data, off)
            off = manufacturer.nextOffset
            val model = readPtpStringWithOffset(data, off)
            return ParsedDeviceInfo(manufacturer.value, model.value, ops.values.toHashSet())
        } catch (_: Exception) {
            return ParsedDeviceInfo("", "", emptySet())
        }
    }

    /**
     * Unpack a UINT16 property from Sony 0x9209 (GetAllExtDevicePropInfo):
     * 1. Deterministic sequential DPD walk honoring negotiated protocol v2.00 (single enum) vs v3.00 (dual enum).
     * 2. Binary DPD signature fallback so newer firmware with unknown preceding props never breaks 0xD215 detection.
     */
    private fun findSonyUint16Prop(
        data: ByteArray,
        targetPropCode: Int,
        protocolVersion: Int,
    ): Int? {
        val sequential = walkSonyUint16Prop(data, targetPropCode, isProtocol3 = protocolVersion == SONY_PROTOCOL_3_00)
        if (sequential != null) return sequential
        return scanSonyUint16PropFallback(data, targetPropCode)
    }

    private fun walkSonyUint16Prop(
        data: ByteArray,
        targetPropCode: Int,
        isProtocol3: Boolean,
    ): Int? {
        if (data.size <= 12) return null
        var off = 8
        while (off + 6 <= data.size) {
            val propCode = readU16Le(data, off)
            val dataType = readU16Le(data, off + 2)
            off += 6

            val defNext = skipPtpValue(data, off, dataType) ?: break
            off = defNext
            if (dataType == 0xFFFF && off == data.size) break

            val curStart = off
            val curNext = skipPtpValue(data, off, dataType) ?: break
            if (propCode == targetPropCode && dataType == 0x0004 && curStart + 2 <= data.size) {
                return readU16Le(data, curStart)
            }
            off = curNext

            if (off >= data.size) break
            val formFlag = data[off].toInt() and 0xFF
            off += 1

            when (formFlag) {
                0 -> {}
                1 -> {
                    off = skipPtpValue(data, off, dataType) ?: break
                    off = skipPtpValue(data, off, dataType) ?: break
                    off = skipPtpValue(data, off, dataType) ?: break
                }
                2 -> {
                    if (off + 2 > data.size) break
                    val n1 = readU16Le(data, off)
                    off += 2
                    var ok = true
                    for (i in 0 until n1) {
                        val next = skipPtpValue(data, off, dataType)
                        if (next == null) {
                            ok = false
                            break
                        }
                        off = next
                    }
                    if (!ok) break
                    // Protocol 3.00 (0x012C) appends a second enum array (currently available values).
                    if (isProtocol3) {
                        if (off + 2 > data.size) break
                        val n2 = readU16Le(data, off)
                        off += 2
                        for (i in 0 until n2) {
                            val next = skipPtpValue(data, off, dataType)
                            if (next == null) {
                                ok = false
                                break
                            }
                            off = next
                        }
                        if (!ok) break
                    } else if (off + 2 <= data.size) {
                        // Defensive check for hybrid firmware returning dual enum even under 0x00C8.
                        val peek = readU16Le(data, off)
                        if (peek < 0x0200) {
                            off += 2
                            for (i in 0 until peek) {
                                val next = skipPtpValue(data, off, dataType)
                                if (next == null) {
                                    ok = false
                                    break
                                }
                                off = next
                            }
                            if (!ok) break
                        }
                    }
                }
                else -> break
            }
        }
        return null
    }

    /**
     * Strict byte-signature fallback for Sony read-only UINT16 status props (e.g. 0xD215 ObjectInMemory,
     * 0xD221 LiveViewStatus) in case an unrecognized future firmware property breaks the sequential walk.
     * Layout: [PropLo, PropHi, 0x04, 0x00, GetSet(0x00), IsEnable(0|1), DefLo, DefHi, CurLo, CurHi, FormFlag]
     */
    private fun scanSonyUint16PropFallback(data: ByteArray, targetPropCode: Int): Int? {
        if (data.size < 19) return null
        val targetLo = (targetPropCode and 0xFF).toByte()
        val targetHi = ((targetPropCode ushr 8) and 0xFF).toByte()
        val limit = data.size - 11
        var i = 8
        while (i <= limit) {
            if (data[i] == targetLo &&
                data[i + 1] == targetHi &&
                data[i + 2] == 0x04.toByte() &&
                data[i + 3] == 0x00.toByte() &&
                data[i + 4] == 0x00.toByte() &&
                (data[i + 5] == 0x00.toByte() || data[i + 5] == 0x01.toByte())
            ) {
                val defVal = readU16Le(data, i + 6)
                val curVal = readU16Le(data, i + 8)
                val formFlag = data[i + 10].toInt() and 0xFF
                if (targetPropCode == PROP_SONY_OBJECT_IN_MEMORY) {
                    if (defVal == 0 && formFlag == 0 && (curVal == 0 || curVal >= 0x8000)) {
                        return curVal
                    }
                } else if (targetPropCode == PROP_SONY_LIVE_VIEW_STATUS) {
                    if (defVal in 0..1 && curVal in 0..1 && (formFlag == 0 || formFlag == 2)) {
                        return curVal
                    }
                } else if (formFlag in 0..2) {
                    return curVal
                }
            }
            i += 1
        }
        return null
    }

    private fun skipPtpValue(data: ByteArray, offset: Int, dataType: Int): Int? {
        if (offset > data.size) return null
        val elemSize = when (dataType and 0x3FFF) {
            0x0001, 0x0002 -> 1
            0x0003, 0x0004 -> 2
            0x0005, 0x0006 -> 4
            0x0007, 0x0008 -> 8
            0x0009, 0x000A -> 16
            else -> -1
        }
        if ((dataType and 0x4000) != 0 && elemSize > 0) {
            if (offset + 4 > data.size) return null
            val count = readU32Le(data, offset)
            if (count < 0 || count > 65536) return null
            val end = offset + 4 + count * elemSize
            return if (end <= data.size) end else null
        }
        if (dataType == 0xFFFF) {
            val end = skipPtpString(data, offset)
            return if (end <= data.size) end else null
        }
        if (elemSize <= 0) return null
        val end = offset + elemSize
        return if (end <= data.size) end else null
    }

    private data class U16ArrayResult(val values: IntArray, val nextOffset: Int)
    private data class StringResult(val value: String, val nextOffset: Int)

    private fun readU16Array(data: ByteArray, offset: Int): U16ArrayResult {
        if (offset + 4 > data.size) return U16ArrayResult(IntArray(0), data.size)
        val count = readU32Le(data, offset)
        var off = offset + 4
        if (count <= 0 || off + count * 2 > data.size) {
            return U16ArrayResult(IntArray(0), minOf(data.size, off))
        }
        val arr = IntArray(count)
        for (i in 0 until count) {
            arr[i] = readU16Le(data, off)
            off += 2
        }
        return U16ArrayResult(arr, off)
    }

    private fun readU32Array(data: ByteArray, offset: Int): IntArray {
        if (offset + 4 > data.size) return IntArray(0)
        val count = readU32Le(data, offset)
        val start = offset + 4
        if (count <= 0 || count > 262144 || start + count.toLong() * 4L > data.size.toLong()) {
            return IntArray(0)
        }
        val arr = IntArray(count)
        var pos = start
        for (i in 0 until count) {
            arr[i] = readU32Le(data, pos)
            pos += 4
        }
        return arr
    }

    private fun skipU16Array(data: ByteArray, offset: Int): Int {
        if (offset + 4 > data.size) return data.size
        val count = readU32Le(data, offset)
        val next = offset + 4 + maxOf(0, count) * 2
        return minOf(data.size, next)
    }

    private fun skipPtpString(data: ByteArray, offset: Int): Int {
        if (offset >= data.size) return data.size
        val numChars = data[offset].toInt() and 0xFF
        return minOf(data.size, offset + 1 + numChars * 2)
    }

    private fun readPtpStringWithOffset(data: ByteArray, offset: Int): StringResult {
        if (offset >= data.size) return StringResult("", data.size)
        val numChars = data[offset].toInt() and 0xFF
        val start = offset + 1
        val end = minOf(data.size, start + numChars * 2)
        if (numChars <= 0) return StringResult("", end)
        val sb = StringBuilder(numChars)
        var pos = start
        while (pos + 1 < end) {
            val ch = readU16Le(data, pos)
            if (ch != 0) sb.append(ch.toChar())
            pos += 2
        }
        return StringResult(sb.toString(), end)
    }

    private fun readPtpStringAt(data: ByteArray, offset: Int): String {
        return readPtpStringWithOffset(data, offset).value
    }

    private fun readU16Le(buf: ByteArray, off: Int): Int {
        return (buf[off].toInt() and 0xFF) or ((buf[off + 1].toInt() and 0xFF) shl 8)
    }

    private fun readU32Le(buf: ByteArray, off: Int): Int {
        return (buf[off].toInt() and 0xFF) or
            ((buf[off + 1].toInt() and 0xFF) shl 8) or
            ((buf[off + 2].toInt() and 0xFF) shl 16) or
            ((buf[off + 3].toInt() and 0xFF) shl 24)
    }

    private class NullOutputStream : OutputStream() {
        override fun write(b: Int) {}
        override fun write(b: ByteArray, off: Int, len: Int) {}
    }

    private data class PtpDataResponse(val responseCode: Int, val data: ByteArray)

    /**
     * Strict ISO 15740 / libgphoto2-grade USB Bulk PTP transport:
     * - Reads container headers at exact `epIn.maxPacketSize` (64B / 512B / 1024B) so responses never collide
     * - Adaptive 64KB (Android 9+) / 16KB (legacy usbfs) bulk reads with exact remaining-byte cap
     * - Explicit ZLP (0-byte packet) skipping + strict truncation detection (never emits partial files)
     * - Supports USB CLEAR_FEATURE(ENDPOINT_HALT) and PIMA 15740 Class Reset (0x66).
     */
    private class PtpTransport(
        private val connection: UsbDeviceConnection,
        private val interfaceId: Int,
        private val epOut: UsbEndpoint,
        private val epIn: UsbEndpoint,
    ) {
        private var txId = 0
        private val epInMaxPacket = if (epIn.maxPacketSize >= 64) epIn.maxPacketSize else 512
        private val headerBuf = ByteArray(maxOf(512, epInMaxPacket))
        private var bulkChunkLimit =
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) BULK_DATA_CHUNK_HIGH_BYTES else BULK_DATA_CHUNK_SAFE_BYTES
        private val bulkChunkBuf = ByteArray(BULK_DATA_CHUNK_HIGH_BYTES)

        fun resetTransactionCounter() {
            txId = 0
        }

        fun clearEndpointHalt(endpointAddress: Int) {
            try {
                // USB Standard Request: bmRequestType=0x02 (OUT|STD|ENDPOINT), bRequest=0x01 (CLEAR_FEATURE), wValue=0 (HALT)
                connection.controlTransfer(0x02, 0x01, 0, endpointAddress, null, 0, 400)
            } catch (_: Exception) {
            }
        }

        fun clearEndpointHaltsAndDrain() {
            clearEndpointHalt(epIn.address)
            clearEndpointHalt(epOut.address)
            drainStaleInPipe()
        }

        fun resetPtpInterface() {
            try {
                // PIMA 15740 Class-Specific Device Reset Request: bmRequestType=0x21 (OUT|CLASS|INTERFACE), bRequest=0x66
                connection.controlTransfer(0x21, 0x66, 0, interfaceId, null, 0, 800)
            } catch (_: Exception) {
            }
            clearEndpointHalt(epIn.address)
            clearEndpointHalt(epOut.address)
            drainStaleInPipe()
            resetTransactionCounter()
            try {
                Thread.sleep(150)
            } catch (_: InterruptedException) {
            }
        }

        private fun drainStaleInPipe() {
            val deadline = System.currentTimeMillis() + 250L
            for (i in 0 until 64) {
                if (System.currentTimeMillis() >= deadline) break
                val n = connection.bulkTransfer(epIn, headerBuf, epInMaxPacket, 20)
                if (n <= 0) break
            }
        }

        private fun nextTxId(): Int {
            txId += 1
            return txId
        }

        fun commandNoData(opcode: Int, params: IntArray, timeoutMs: Int): Int {
            val id = if (opcode == OP_OPEN_SESSION) {
                txId = 0
                0
            } else {
                nextTxId()
            }
            sendContainer(PTP_TYPE_COMMAND, opcode, id, params, null, timeoutMs)
            return receiveDataAndResponse(null, timeoutMs)
        }

        fun commandSendData(opcode: Int, params: IntArray, payload: ByteArray, timeoutMs: Int): Int {
            val id = nextTxId()
            sendContainer(PTP_TYPE_COMMAND, opcode, id, params, null, timeoutMs)
            sendContainer(PTP_TYPE_DATA, opcode, id, IntArray(0), payload, timeoutMs)
            return receiveDataAndResponse(null, timeoutMs)
        }

        fun commandGetData(opcode: Int, params: IntArray, timeoutMs: Int): PtpDataResponse {
            val id = nextTxId()
            sendContainer(PTP_TYPE_COMMAND, opcode, id, params, null, timeoutMs)
            val baos = ByteArrayOutputStream(65536)
            val rc = receiveDataAndResponse(baos, timeoutMs)
            return PtpDataResponse(rc, baos.toByteArray())
        }

        fun commandGetDataToStream(
            opcode: Int,
            params: IntArray,
            out: OutputStream,
            timeoutMs: Int,
        ): Int {
            val id = nextTxId()
            sendContainer(PTP_TYPE_COMMAND, opcode, id, params, null, timeoutMs)
            return receiveDataAndResponse(out, timeoutMs)
        }

        private fun sendContainer(
            type: Int,
            code: Int,
            id: Int,
            params: IntArray,
            payload: ByteArray?,
            timeoutMs: Int,
        ) {
            val payloadLen = payload?.size ?: 0
            val totalLen = 12 + params.size * 4 + payloadLen
            val pkt = ByteArray(totalLen)
            writeU32Le(pkt, 0, totalLen)
            writeU16Le(pkt, 4, type)
            writeU16Le(pkt, 6, code)
            writeU32Le(pkt, 8, id)
            var off = 12
            for (p in params) {
                writeU32Le(pkt, off, p)
                off += 4
            }
            if (payload != null && payloadLen > 0) {
                System.arraycopy(payload, 0, pkt, off, payloadLen)
            }
            var written = connection.bulkTransfer(epOut, pkt, pkt.size, timeoutMs)
            if (written < 0) {
                clearEndpointHalt(epOut.address)
                written = connection.bulkTransfer(epOut, pkt, pkt.size, timeoutMs)
            }
            if (written < 0) {
                throw IllegalStateException("USB bulkTransfer OUT 失败")
            }
        }

        private fun readPacketSkippingZlp(buf: ByteArray, maxLen: Int, timeoutMs: Int): Int {
            var retriedHalt = false
            for (zlpAttempt in 0 until 4) {
                val n = connection.bulkTransfer(epIn, buf, maxLen, timeoutMs)
                if (n > 0) return n
                if (n == 0) {
                    continue
                }
                if (!retriedHalt) {
                    retriedHalt = true
                    clearEndpointHalt(epIn.address)
                    continue
                }
                throw IllegalStateException("USB bulkTransfer IN 超时或端点断开")
            }
            throw IllegalStateException("USB 连续收到空包（ZLP）")
        }

        private fun receiveDataAndResponse(dataOut: OutputStream?, timeoutMs: Int): Int {
            val firstLen = readPacketSkippingZlp(headerBuf, epInMaxPacket, timeoutMs)
            if (firstLen < 12) {
                throw IllegalStateException("收到不完整的 PTP 容器头（$firstLen 字节）")
            }

            val totalLen = (
                (headerBuf[0].toLong() and 0xFFL) or
                    ((headerBuf[1].toLong() and 0xFFL) shl 8) or
                    ((headerBuf[2].toLong() and 0xFFL) shl 16) or
                    ((headerBuf[3].toLong() and 0xFFL) shl 24)
                )
            val containerType =
                (headerBuf[4].toInt() and 0xFF) or ((headerBuf[5].toInt() and 0xFF) shl 8)
            val code =
                (headerBuf[6].toInt() and 0xFF) or ((headerBuf[7].toInt() and 0xFF) shl 8)

            // Phase 1 shortcut: no Data phase, camera returned Response directly.
            if (containerType == PTP_TYPE_RESPONSE) {
                return code
            }

            if (containerType != PTP_TYPE_DATA) {
                throw IllegalStateException("意外的 PTP 容器类型：$containerType")
            }
            if (totalLen < 12L || totalLen > MAX_PTP_PACKET_BYTES) {
                throw IllegalStateException("非法 PTP 数据长度：$totalLen")
            }

            val expectedBody = totalLen - 12L
            val firstBody = minOf((firstLen - 12).toLong(), expectedBody).toInt()
            if (firstBody > 0) {
                dataOut?.write(headerBuf, 12, firstBody)
            }

            // Rare case: tiny Data packet and 12-byte Response arrived coalesced in the same USB packet.
            if (firstLen.toLong() >= totalLen + 12L) {
                val respOff = totalLen.toInt()
                val respType =
                    (headerBuf[respOff + 4].toInt() and 0xFF) or ((headerBuf[respOff + 5].toInt() and 0xFF) shl 8)
                val respCode =
                    (headerBuf[respOff + 6].toInt() and 0xFF) or ((headerBuf[respOff + 7].toInt() and 0xFF) shl 8)
                if (respType == PTP_TYPE_RESPONSE) {
                    return respCode
                }
            }

            // Read exact remaining payload bytes (never over-read into the trailing Response packet).
            var remaining = expectedBody - firstBody.toLong()
            val bodyChunkTimeoutMs = minOf(timeoutMs, 8000)
            var zeroReads = 0
            while (remaining > 0L) {
                val want = minOf(remaining, bulkChunkLimit.toLong()).toInt()
                var got = connection.bulkTransfer(epIn, bulkChunkBuf, want, bodyChunkTimeoutMs)
                if (got < 0 && bulkChunkLimit > BULK_DATA_CHUNK_SAFE_BYTES && want > BULK_DATA_CHUNK_SAFE_BYTES) {
                    // Auto-downgrade to 16KB usbfs chunks for devices whose kernel rejects >16KB URBs.
                    clearEndpointHalt(epIn.address)
                    bulkChunkLimit = BULK_DATA_CHUNK_SAFE_BYTES
                    val smallerWant = minOf(remaining, bulkChunkLimit.toLong()).toInt()
                    got = connection.bulkTransfer(epIn, bulkChunkBuf, smallerWant, bodyChunkTimeoutMs)
                }
                if (got < 0) {
                    throw IllegalStateException("USB 读取 PTP 正文失败（剩余 $remaining 字节）")
                }
                if (got == 0) {
                    zeroReads += 1
                    if (zeroReads >= 2) {
                        throw IllegalStateException("PTP 数据流提前截断（缺失 $remaining 字节）")
                    }
                    continue
                }
                zeroReads = 0
                dataOut?.write(bulkChunkBuf, 0, got)
                remaining -= got.toLong()
            }

            // Phase 2: Read mandatory trailing 12-byte Response container (skipping any aligned ZLP).
            val respLen = readPacketSkippingZlp(headerBuf, epInMaxPacket, timeoutMs)
            if (respLen < 12) {
                throw IllegalStateException("收到不完整的 PTP 响应包（$respLen 字节）")
            }
            val respType =
                (headerBuf[4].toInt() and 0xFF) or ((headerBuf[5].toInt() and 0xFF) shl 8)
            val respCode =
                (headerBuf[6].toInt() and 0xFF) or ((headerBuf[7].toInt() and 0xFF) shl 8)
            if (respType != PTP_TYPE_RESPONSE) {
                throw IllegalStateException("期望 PTP Response，但收到类型 $respType")
            }
            return respCode
        }

        private fun writeU16Le(buf: ByteArray, off: Int, value: Int) {
            buf[off] = (value and 0xFF).toByte()
            buf[off + 1] = ((value ushr 8) and 0xFF).toByte()
        }

        private fun writeU32Le(buf: ByteArray, off: Int, value: Int) {
            buf[off] = (value and 0xFF).toByte()
            buf[off + 1] = ((value ushr 8) and 0xFF).toByte()
            buf[off + 2] = ((value ushr 16) and 0xFF).toByte()
            buf[off + 3] = ((value ushr 24) and 0xFF).toByte()
        }
    }
}
