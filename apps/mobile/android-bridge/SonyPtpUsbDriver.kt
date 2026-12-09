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
 * Native Android USB Host driver speaking Sony Alpha / ZV-E10 PTP ("PC Remote") protocol:
 * - Supports Still-mode Live View streaming via virtual object handle 0xFFFFC002 (~25-30fps JPEG)
 * - Supports both physical camera shutter and remote soft-shutter (0x9207 / 0xD2C1 / 0xD2C2)
 * - Detects newly captured RAW (.ARW) / JPEG photos via 0x9209 (0xD215 ObjectInMemory >= 0x8000)
 *   and streams 0xFFFFC001 directly to cacheDir without holding multi-megabyte arrays on the heap.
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
        private const val MAX_BULK_CHUNK = 16384
        private const val MAX_PTP_PACKET_BYTES = 85L * 1024L * 1024L
        private const val MAX_PENDING_CAPTURES = 24

        // PTP Container Types (ISO 15740)
        private const val PTP_TYPE_COMMAND = 1
        private const val PTP_TYPE_DATA = 2
        private const val PTP_TYPE_RESPONSE = 3
        private const val PTP_TYPE_EVENT = 4

        // Standard PTP Operation Codes
        private const val OP_GET_DEVICE_INFO = 0x1001
        private const val OP_OPEN_SESSION = 0x1002
        private const val OP_CLOSE_SESSION = 0x1003
        private const val OP_GET_OBJECT_INFO = 0x1008
        private const val OP_GET_OBJECT = 0x1009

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
        private const val CTRL_SONY_SHUTTER_HALF = 0xD2C1
        private const val CTRL_SONY_SHUTTER_FULL = 0xD2C2

        // Response & Event Codes
        private const val RC_OK = 0x2001
        private const val RC_INVALID_OBJECT_HANDLE = 0x2009
        private const val RC_ACCESS_DENIED = 0x200F
        private const val RC_DEVICE_BUSY = 0x2019
        private const val RC_SESSION_ALREADY_OPEN = 0x201E

        private const val EC_OBJECT_ADDED = 0x4002
        private const val EC_SONY_OBJECT_ADDED = 0xC201
        private const val EC_SONY_DEVICE_PROP_CHANGED = 0xC203
        private const val EC_SONY_CAPTURED = 0xC206

        private const val OFC_EXIF_JPEG = 0x3801
    }

    private val actionUsbPermission = "${activity.packageName}.USB_CAMERA_PERMISSION"
    private val usbManager: UsbManager? =
        activity.getSystemService(Context.USB_SERVICE) as? UsbManager
    private val captureDir = File(activity.cacheDir, "sony_captures").apply { mkdirs() }

    private val workerRunning = AtomicBoolean(false)
    private val shutterRequested = AtomicBoolean(false)
    private var workerThread: Thread? = null
    private var receiverRegistered = false

    private val latestLiveJpeg = AtomicReference<ByteArray?>(null)
    private val frameSeq = AtomicLong(0L)

    private val captureOrder = ConcurrentLinkedDeque<String>()
    private val captureMap = ConcurrentHashMap<String, PendingCapture>()

    @Volatile private var state: String = "idle"
    @Volatile private var deviceModel: String = ""
    @Volatile private var vendorId: Int = 0
    @Volatile private var productId: Int = 0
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
                    if (dev != null && granted && usbManager?.hasPermission(dev) == true) {
                        hasPermission = true
                        lastError = ""
                        startWorkerForDevice(dev)
                    } else {
                        hasPermission = false
                        state = "permission_denied"
                        hintMessage = "未授予 USB 相机访问权限，请点击「连接相机」并在弹窗中允许。"
                    }
                }
                UsbManager.ACTION_USB_DEVICE_ATTACHED -> {
                    val dev = extractUsbDevice(intent) ?: findCandidateDevice()
                    if (dev != null && isCameraCandidate(dev)) {
                        connectDevice(dev)
                    }
                }
                UsbManager.ACTION_USB_DEVICE_DETACHED -> {
                    val dev = extractUsbDevice(intent)
                    if (dev == null || dev.vendorId == vendorId || findCandidateDevice() == null) {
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
            intent.getParcelableExtra(UsbManager.EXTRA_DEVICE)
        } catch (_: Exception) {
            null
        }
    }

    fun handleIntent(intent: Intent?) {
        if (intent?.action == UsbManager.ACTION_USB_DEVICE_ATTACHED) {
            val dev = extractUsbDevice(intent) ?: findCandidateDevice()
            if (dev != null && isCameraCandidate(dev)) {
                connectDevice(dev)
            }
        }
    }

    private fun isCameraCandidate(device: UsbDevice): Boolean {
        if (device.vendorId == SONY_VENDOR_ID) return true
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
        // Prefer Sony Alpha / ZV-E10 devices first, then any Still Image PTP camera.
        devices.firstOrNull { it.vendorId == SONY_VENDOR_ID }?.let { return it }
        return devices.firstOrNull { isCameraCandidate(it) }
    }

    fun connectUsbCamera(): JSONObject {
        val mgr = usbManager
        if (mgr == null) {
            state = "unsupported"
            lastError = "当前设备不支持 Android USB Host (OTG)。"
            return buildStatusJson()
        }
        val dev = findCandidateDevice()
        if (dev == null) {
            stopWorker("no_device", "未检测到外接 USB 相机。请开启手机 OTG 并使用支持数据传输的 Type-C 线连接索尼 ZV-E10。")
            return buildStatusJson()
        }
        connectDevice(dev)
        return buildStatusJson()
    }

    private fun connectDevice(device: UsbDevice) {
        val mgr = usbManager ?: return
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
        if (workerRunning.get() && pcRemoteActive) {
            return
        }
        startWorkerForDevice(device)
    }

    fun disconnectUsbCamera(): JSONObject {
        stopWorker("idle", "已主动断开 USB 相机连接")
        return buildStatusJson()
    }

    fun triggerShutter(): JSONObject {
        val out = JSONObject()
        if (!workerRunning.get() || !pcRemoteActive) {
            out.put("ok", false)
            out.put("error", "相机尚未进入 PC 遥控联机状态，无法触发远程快门。")
            return out
        }
        shutterRequested.set(true)
        out.put("ok", true)
        return out
    }

    fun getLatestLiveJpeg(): ByteArray? = latestLiveJpeg.get()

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
                t.join(600)
            } catch (_: InterruptedException) {
            }
        }
        pcRemoteActive = false
        liveViewReady = false
        currentFps = 0
        latestLiveJpeg.set(null)
        state = nextState
        hintMessage = nextHint
    }

    @Synchronized
    private fun startWorkerForDevice(device: UsbDevice) {
        stopWorker("connecting", "正在握手连接 ${deviceModel}…")
        workerRunning.set(true)
        val t = Thread(
            { runSessionLoop(device) },
            "Sony-PTP-Worker",
        ).apply { isDaemon = true }
        workerThread = t
        t.start()
    }

    private fun runSessionLoop(device: UsbDevice) {
        val mgr = usbManager ?: return
        var connection: UsbDeviceConnection? = null
        var claimedInterface: UsbInterface? = null
        var transport: PtpTransport? = null

        try {
            // 1. Locate Still Image PTP interface; detect Sony Mass Storage misconfiguration cleanly.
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
            if (ptpIntf == null && device.vendorId == SONY_VENDOR_ID && hasMassStorage) {
                state = "need_pc_remote_menu"
                hintMessage =
                    "已检测到索尼相机（当前处于 USB 海量存储模式）。请在相机 MENU → 网络 →【PC 遥控功能】设为【开】，保存目的地选【电脑+拍摄装置】。"
                lastError = ""
                return
            }
            if (ptpIntf == null) {
                // Fallback: look for any interface with both Bulk IN and Bulk OUT endpoints.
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
                state = "error"
                lastError = "未在 USB 设备上找到 PTP 相机通信接口。"
                return
            }

            var epOut: UsbEndpoint? = null
            var epIn: UsbEndpoint? = null
            var epIntr: UsbEndpoint? = null
            for (e in 0 until ptpIntf.endpointCount) {
                val ep = ptpIntf.getEndpoint(e)
                when {
                    ep.type == UsbConstants.USB_ENDPOINT_XFER_BULK && ep.direction == UsbConstants.USB_DIR_OUT -> epOut = ep
                    ep.type == UsbConstants.USB_ENDPOINT_XFER_BULK && ep.direction == UsbConstants.USB_DIR_IN -> epIn = ep
                    ep.type == UsbConstants.USB_ENDPOINT_XFER_INT && ep.direction == UsbConstants.USB_DIR_IN -> epIntr = ep
                }
            }
            if (epOut == null || epIn == null) {
                state = "error"
                lastError = "USB 相机端点不完整（缺少 Bulk IN/OUT）。"
                return
            }

            connection = mgr.openDevice(device)
            if (connection == null) {
                state = "error"
                lastError = "无法打开 USB 相机连接，请重新拔插数据线并允许 USB 权限。"
                return
            }
            if (!connection.claimInterface(ptpIntf, true)) {
                state = "error"
                lastError = "无法独占相机 USB 接口（可能被系统相册或其他 App 占用）。"
                return
            }
            claimedInterface = ptpIntf
            transport = PtpTransport(connection, epOut, epIn, epIntr)

            // 2. Standard PTP OpenSession (handle SessionAlreadyOpen cleanly)
            var openRc = transport.commandNoData(OP_OPEN_SESSION, intArrayOf(1), timeoutMs = 2000)
            if (openRc == RC_SESSION_ALREADY_OPEN || openRc != RC_OK) {
                transport.commandNoData(OP_CLOSE_SESSION, IntArray(0), timeoutMs = 1000)
                transport.resetTransactionCounter()
                openRc = transport.commandNoData(OP_OPEN_SESSION, intArrayOf(1), timeoutMs = 2000)
            }
            if (openRc != RC_OK && openRc != RC_SESSION_ALREADY_OPEN) {
                state = "error"
                lastError = "相机 OpenSession 失败（0x${openRc.toString(16)}），请重新拔插数据线。"
                return
            }

            // 3. GetDeviceInfo: inspect model name & check whether Sony PC Remote (0x9201) is enabled.
            val devInfoRes = transport.commandGetData(OP_GET_DEVICE_INFO, IntArray(0), timeoutMs = 2500)
            val parsedInfo = parseDeviceInfo(devInfoRes.data)
            if (parsedInfo.model.isNotEmpty()) {
                deviceModel = parsedInfo.model
            }

            if (!parsedInfo.operations.contains(OP_SONY_SDIO_CONNECT)) {
                state = "need_pc_remote_menu"
                val displayName = deviceModel.ifEmpty { "索尼相机" }
                hintMessage =
                    "已识别到 $displayName（当前为普通文件传输/MTP模式）。请在相机 MENU → 网络 →【PC 遥控功能】设为【开】，保存目的地选【电脑+拍摄装置】。"
                lastError = ""
                // Keep thread idling until camera re-enumerates or user disconnects.
                while (workerRunning.get()) {
                    try {
                        Thread.sleep(500)
                    } catch (_: InterruptedException) {
                        break
                    }
                }
                return
            }

            // 4. Sony SDIO_Connect 4-step PC Remote handshake (exact libgphoto2 sequence).
            val c1 = transport.commandGetData(OP_SONY_SDIO_CONNECT, intArrayOf(1, 0, 0), timeoutMs = 2500)
            if (c1.responseCode != RC_OK) {
                throw IllegalStateException("Sony SDIO_Connect(1) 失败：0x${c1.responseCode.toString(16)}")
            }
            val c2 = transport.commandGetData(OP_SONY_SDIO_CONNECT, intArrayOf(2, 0, 0), timeoutMs = 2500)
            if (c2.responseCode != RC_OK) {
                throw IllegalStateException("Sony SDIO_Connect(2) 失败：0x${c2.responseCode.toString(16)}")
            }

            var extInfoOk = false
            for (attempt in 0 until 8) {
                if (!workerRunning.get()) return
                val ext3 = transport.commandGetData(
                    OP_SONY_SDIO_GET_EXT_DEVICE_INFO,
                    intArrayOf(SONY_PROTOCOL_3_00, 1),
                    timeoutMs = 2500,
                )
                if (ext3.responseCode == RC_OK && ext3.data.size >= 4) {
                    extInfoOk = true
                    break
                }
                val ext2 = transport.commandGetData(
                    OP_SONY_SDIO_GET_EXT_DEVICE_INFO,
                    intArrayOf(SONY_PROTOCOL_2_00),
                    timeoutMs = 2500,
                )
                if (ext2.responseCode == RC_OK && ext2.data.size >= 4) {
                    extInfoOk = true
                    break
                }
                Thread.sleep(100)
            }
            if (!extInfoOk) {
                // Continue anyway on cameras that return minimal ext info.
                hintMessage = "已进入 Sony PC 遥控会话，正在初始化取景流…"
            }

            val c3 = transport.commandGetData(OP_SONY_SDIO_CONNECT, intArrayOf(3, 0, 0), timeoutMs = 2500)
            if (c3.responseCode != RC_OK) {
                throw IllegalStateException("Sony SDIO_Connect(3) 失败：0x${c3.responseCode.toString(16)}")
            }

            // Drain any stale pre-connection capture sitting in camera RAM (matches libgphoto2).
            drainStalePreConnectCapture(transport)

            pcRemoteActive = true
            state = "connected"
            hintMessage = "已连接 ${deviceModel.ifEmpty { "Sony 相机" }}（拍照档 PC 遥控：实时取景 + 按快门自动导原片）"
            lastError = ""

            // 5. Main single-thread PTP loop: remote shutter + capture detection + LiveView stream.
            var lastPropPollMs = 0L
            var fastCapturePollUntilMs = 0L
            var checkCaptureNow = false
            var fpsWindowStart = System.currentTimeMillis()
            var fpsWindowFrames = 0
            var consecutiveIoErrors = 0

            while (workerRunning.get()) {
                val now = System.currentTimeMillis()

                // 5a. Remote soft-shutter triggered from phone UI
                if (shutterRequested.getAndSet(false)) {
                    try {
                        triggerSonySoftShutter(transport)
                        fastCapturePollUntilMs = System.currentTimeMillis() + 6500L
                        checkCaptureNow = true
                    } catch (ex: Exception) {
                        lastError = "遥控快门执行失败：${ex.message}"
                    }
                }

                // 5b. Fast non-blocking interrupt event check (8ms)
                val intrEvent = transport.pollInterruptEvent(timeoutMs = 8)
                if (intrEvent != null) {
                    if (
                        intrEvent.code == EC_SONY_OBJECT_ADDED ||
                        intrEvent.code == EC_OBJECT_ADDED ||
                        intrEvent.code == EC_SONY_CAPTURED ||
                        (intrEvent.code == EC_SONY_DEVICE_PROP_CHANGED && intrEvent.param0 == PROP_SONY_OBJECT_IN_MEMORY)
                    ) {
                        checkCaptureNow = true
                        fastCapturePollUntilMs = now + 4000L
                    }
                }

                // 5c. Check 0xD215 ObjectInMemory and pull newly captured RAW / JPG from 0xFFFFC001
                val shouldPollCapture = checkCaptureNow ||
                    now < fastCapturePollUntilMs ||
                    (now - lastPropPollMs >= 420L)
                if (shouldPollCapture) {
                    lastPropPollMs = now
                    val forcedCheck = checkCaptureNow
                    checkCaptureNow = false
                    try {
                        val imported = pollAndPullCapturedImages(transport, forcedCheck)
                        if (imported > 0) {
                            consecutiveIoErrors = 0
                            // Keep fast polling briefly in case RAW+JPG second image is still flushing.
                            fastCapturePollUntilMs = System.currentTimeMillis() + 2500L
                        }
                    } catch (_: Exception) {
                        // Do not abort live view on transient busy property polls.
                    }
                }

                // 5d. Fetch LiveView frame from virtual object handle 0xFFFFC002
                try {
                    val lv = transport.commandGetData(
                        OP_GET_OBJECT,
                        intArrayOf(HANDLE_LIVE_VIEW),
                        timeoutMs = 1200,
                    )
                    when (lv.responseCode) {
                        RC_OK -> {
                            consecutiveIoErrors = 0
                            val jpeg = extractSonyLiveViewJpeg(lv.data)
                            if (jpeg != null) {
                                latestLiveJpeg.set(jpeg)
                                frameSeq.incrementAndGet()
                                liveViewReady = true
                                state = "streaming"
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
                            // Sony cameras return AccessDenied/Busy on 0xFFFFC002 during shutter release / capture flush!
                            consecutiveIoErrors = 0
                            checkCaptureNow = true
                            fastCapturePollUntilMs = System.currentTimeMillis() + 4000L
                            Thread.sleep(25)
                        }
                        RC_INVALID_OBJECT_HANDLE -> {
                            consecutiveIoErrors = 0
                            Thread.sleep(45)
                        }
                        else -> {
                            consecutiveIoErrors += 1
                            if (consecutiveIoErrors >= 20) {
                                throw IllegalStateException("实时取景连续异常（0x${lv.responseCode.toString(16)}）")
                            }
                            Thread.sleep(40)
                        }
                    }
                } catch (ex: InterruptedException) {
                    break
                } catch (ex: Exception) {
                    consecutiveIoErrors += 1
                    if (!workerRunning.get()) break
                    if (consecutiveIoErrors >= 8) {
                        state = "error"
                        lastError = "USB 通信中断：${ex.message ?: "请检查数据线连接"}"
                        break
                    }
                    Thread.sleep(50)
                }
            }
        } catch (ex: InterruptedException) {
            // Normal stop
        } catch (ex: Exception) {
            if (workerRunning.get()) {
                state = "error"
                lastError = ex.message ?: "Sony USB PTP 会话发生异常"
            }
        } finally {
            try {
                transport?.commandNoData(OP_CLOSE_SESSION, IntArray(0), timeoutMs = 400)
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
            currentFps = 0
            workerRunning.set(false)
        }
    }

    private fun drainStalePreConnectCapture(transport: PtpTransport) {
        for (i in 0 until 2) {
            val props = transport.commandGetData(OP_SONY_SDIO_GET_ALL_EXT_PROP_INFO, IntArray(0), timeoutMs = 1500)
            if (props.responseCode != RC_OK) break
            val inMem = findSonyUint16Prop(props.data, PROP_SONY_OBJECT_IN_MEMORY) ?: break
            if (inMem == 0x8001) {
                val oi = transport.commandGetData(OP_GET_OBJECT_INFO, intArrayOf(HANDLE_CAPTURED_IMAGE), timeoutMs = 1500)
                if (oi.responseCode == RC_OK) {
                    transport.commandGetDataToStream(
                        OP_GET_OBJECT,
                        intArrayOf(HANDLE_CAPTURED_IMAGE),
                        NullOutputStream(),
                        timeoutMs = 8000,
                    )
                }
            } else {
                break
            }
        }
    }

    private fun triggerSonySoftShutter(transport: PtpTransport) {
        val press = byteArrayOf(0x02, 0x00)
        val release = byteArrayOf(0x01, 0x00)
        transport.commandSendData(OP_SONY_SDIO_CONTROL_DEVICE, intArrayOf(CTRL_SONY_SHUTTER_HALF), press, timeoutMs = 1500)
        transport.commandSendData(OP_SONY_SDIO_CONTROL_DEVICE, intArrayOf(CTRL_SONY_SHUTTER_FULL), press, timeoutMs = 1500)
        Thread.sleep(160)
        transport.commandSendData(OP_SONY_SDIO_CONTROL_DEVICE, intArrayOf(CTRL_SONY_SHUTTER_FULL), release, timeoutMs = 1500)
        transport.commandSendData(OP_SONY_SDIO_CONTROL_DEVICE, intArrayOf(CTRL_SONY_SHUTTER_HALF), release, timeoutMs = 1500)
    }

    private fun pollAndPullCapturedImages(transport: PtpTransport, probeEvenIfUnknown: Boolean): Int {
        var pulled = 0
        for (round in 0 until 4) {
            if (!workerRunning.get()) break
            val propRes = transport.commandGetData(
                OP_SONY_SDIO_GET_ALL_EXT_PROP_INFO,
                IntArray(0),
                timeoutMs = 1500,
            )
            val objInMem = if (propRes.responseCode == RC_OK) {
                findSonyUint16Prop(propRes.data, PROP_SONY_OBJECT_IN_MEMORY)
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
            val isJpeg = objectFormat == OFC_EXIF_JPEG ||
                rawName.lowercase(Locale.US).endsWith(".jpg") ||
                rawName.lowercase(Locale.US).endsWith(".jpeg")
            val seq = captureCounter++
            val safeName = sanitizeFilename(
                if (rawName.length >= 4) rawName else if (isJpeg) "ZVE10_${String.format(Locale.US, "%04d", seq)}.JPG" else "ZVE10_${String.format(Locale.US, "%04d", seq)}.ARW",
            )
            val isRaw = !isJpeg && (
                safeName.lowercase(Locale.US).endsWith(".arw") ||
                    safeName.lowercase(Locale.US).endsWith(".dng") ||
                    safeName.lowercase(Locale.US).endsWith(".cr3") ||
                    safeName.lowercase(Locale.US).endsWith(".nef") ||
                    objectFormat != OFC_EXIF_JPEG
                )

            val captureId = UUID.randomUUID().toString().replace("-", "").take(16)
            val targetFile = File(captureDir, "${captureId}_${safeName}")
            val rc = FileOutputStream(targetFile).use { fos ->
                transport.commandGetDataToStream(
                    OP_GET_OBJECT,
                    intArrayOf(HANDLE_CAPTURED_IMAGE),
                    fos,
                    timeoutMs = 25000,
                )
            }

            if (rc == RC_OK && targetFile.exists() && targetFile.length() > 0L) {
                enqueueCapture(
                    PendingCapture(
                        captureId = captureId,
                        filename = safeName,
                        file = targetFile,
                        sizeBytes = targetFile.length(),
                        isRaw = isRaw,
                        createdAtMs = System.currentTimeMillis(),
                    ),
                )
                pulled += 1
            } else {
                targetFile.delete()
                break
            }
        }
        return pulled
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
        return cleaned.ifEmpty { "SONY_${System.currentTimeMillis()}.JPG" }
    }

    /**
     * Extract clean JPEG bytes from Sony 0xFFFFC002 LiveView payload.
     * Matches libgphoto2: first check uint32le(0) offset for 0xFF 0xD8, otherwise scan header for 0xFF 0xD8 0xFF.
     */
    private fun extractSonyLiveViewJpeg(data: ByteArray): ByteArray? {
        if (data.size < 16) return null
        val headerOffset = readU32Le(data, 0)
        if (headerOffset in 0 until (data.size - 2) &&
            (data[headerOffset].toInt() and 0xFF) == 0xFF &&
            (data[headerOffset + 1].toInt() and 0xFF) == 0xD8
        ) {
            return data.copyOfRange(headerOffset, data.size)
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
            // StandardVersion(2) + VendorExtensionID(4) + VendorExtensionVersion(2)
            off += 8
            off = skipPtpString(data, off)
            // FunctionalMode(2)
            off += 2
            val ops = readU16Array(data, off)
            off = ops.nextOffset
            off = skipU16Array(data, off) // EventsSupported
            off = skipU16Array(data, off) // DevicePropertiesSupported
            off = skipU16Array(data, off) // CaptureFormats
            off = skipU16Array(data, off) // ImageFormats
            val manufacturer = readPtpStringWithOffset(data, off)
            off = manufacturer.nextOffset
            val model = readPtpStringWithOffset(data, off)
            return ParsedDeviceInfo(manufacturer.value, model.value, ops.values.toHashSet())
        } catch (_: Exception) {
            return ParsedDeviceInfo("", "", emptySet())
        }
    }

    /**
     * Unpack Sony 0x9209 GetAllExtDevicePropInfo payload strictly following libgphoto2's ptp_unpack_Sony_DPD
     * to read a UINT16 property's CurrentValue (specifically 0xD215 ObjectInMemory).
     */
    private fun findSonyUint16Prop(data: ByteArray, targetPropCode: Int): Int? {
        if (data.size <= 12) return null
        var off = 8 // skip 32-bit entry count + 32-bit reserved zero
        while (off + 6 <= data.size) {
            val propCode = readU16Le(data, off)
            val dataType = readU16Le(data, off + 2)
            // getSet at off+4, isEnabled at off+5
            off += 6

            // DefaultValue
            val defNext = skipPtpValue(data, off, dataType) ?: break
            off = defNext
            if (dataType == 0xFFFF && off == data.size) break

            // CurrentValue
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
                1 -> { // Range: Min, Max, Step
                    off = skipPtpValue(data, off, dataType) ?: break
                    off = skipPtpValue(data, off, dataType) ?: break
                    off = skipPtpValue(data, off, dataType) ?: break
                }
                2 -> { // Enumeration: u16 count + count * value
                    if (off + 2 > data.size) break
                    val n = readU16Le(data, off)
                    off += 2
                    var ok = true
                    for (i in 0 until n) {
                        val next = skipPtpValue(data, off, dataType)
                        if (next == null) {
                            ok = false
                            break
                        }
                        off = next
                    }
                    if (!ok) break
                    // Handle 2024+ Sony secondary enabled-values enumeration list (val < 0x0200).
                    if (off + 2 <= data.size) {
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
                else -> {
                    // FormFlag 0 (None) or unknown: no additional form bytes
                }
            }
        }
        return null
    }

    private fun skipPtpValue(data: ByteArray, offset: Int, dataType: Int): Int? {
        if (offset > data.size) return null
        val elemSize = when (dataType and 0x3FFF) {
            0x0001, 0x0002 -> 1 // INT8 / UINT8
            0x0003, 0x0004 -> 2 // INT16 / UINT16
            0x0005, 0x0006 -> 4 // INT32 / UINT32
            0x0007, 0x0008 -> 8 // INT64 / UINT64
            0x0009, 0x000A -> 16 // INT128 / UINT128
            else -> -1
        }
        // Array types have bit 0x4000 set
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
    private data class PtpInterruptEvent(val code: Int, val param0: Int)

    /**
     * Low-level ISO 15740 USB Bulk PTP transport with leftover buffering and streaming large-object reads.
     */
    private class PtpTransport(
        private val connection: UsbDeviceConnection,
        private val epOut: UsbEndpoint,
        private val epIn: UsbEndpoint,
        private val epIntr: UsbEndpoint?,
    ) {
        private var txId = 0
        private val ioBuf = ByteArray(MAX_BULK_CHUNK)
        private val intrBuf = ByteArray(64)
        private var leftover = ByteArray(0)
        private var leftoverOffset = 0

        fun resetTransactionCounter() {
            txId = 0
            leftover = ByteArray(0)
            leftoverOffset = 0
        }

        private fun nextTxId(): Int {
            txId += 1
            return txId
        }

        fun pollInterruptEvent(timeoutMs: Int): PtpInterruptEvent? {
            val intr = epIntr ?: return null
            val n = connection.bulkTransfer(intr, intrBuf, intrBuf.size, timeoutMs)
            if (n < 12) return null
            val type = (intrBuf[4].toInt() and 0xFF) or ((intrBuf[5].toInt() and 0xFF) shl 8)
            if (type != PTP_TYPE_EVENT) return null
            val code = (intrBuf[6].toInt() and 0xFF) or ((intrBuf[7].toInt() and 0xFF) shl 8)
            val p0 = if (n >= 16) {
                (intrBuf[12].toInt() and 0xFF) or
                    ((intrBuf[13].toInt() and 0xFF) shl 8) or
                    ((intrBuf[14].toInt() and 0xFF) shl 16) or
                    ((intrBuf[15].toInt() and 0xFF) shl 24)
            } else {
                0
            }
            return PtpInterruptEvent(code, p0)
        }

        fun commandNoData(opcode: Int, params: IntArray, timeoutMs: Int): Int {
            val id = if (opcode == OP_OPEN_SESSION) {
                txId = 0
                0
            } else {
                nextTxId()
            }
            sendContainer(PTP_TYPE_COMMAND, opcode, id, params, null, timeoutMs)
            return readResponseOrDrainData(null, timeoutMs)
        }

        fun commandSendData(opcode: Int, params: IntArray, payload: ByteArray, timeoutMs: Int): Int {
            val id = nextTxId()
            sendContainer(PTP_TYPE_COMMAND, opcode, id, params, null, timeoutMs)
            sendContainer(PTP_TYPE_DATA, opcode, id, IntArray(0), payload, timeoutMs)
            return readResponseOrDrainData(null, timeoutMs)
        }

        fun commandGetData(opcode: Int, params: IntArray, timeoutMs: Int): PtpDataResponse {
            val id = nextTxId()
            sendContainer(PTP_TYPE_COMMAND, opcode, id, params, null, timeoutMs)
            val baos = ByteArrayOutputStream()
            val rc = readResponseOrDrainData(baos, timeoutMs)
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
            return readResponseOrDrainData(out, timeoutMs)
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
            var sent = 0
            while (sent < pkt.size) {
                val chunk = minOf(MAX_BULK_CHUNK, pkt.size - sent)
                val slice = if (sent == 0 && chunk == pkt.size) pkt else pkt.copyOfRange(sent, sent + chunk)
                val written = connection.bulkTransfer(epOut, slice, slice.size, timeoutMs)
                if (written < 0) {
                    throw IllegalStateException("USB bulkTransfer OUT 失败")
                }
                sent += written
            }
        }

        private fun readChunk(timeoutMs: Int): Pair<ByteArray, Int> {
            val avail = leftover.size - leftoverOffset
            if (avail > 0) {
                val slice = leftover.copyOfRange(leftoverOffset, leftover.size)
                leftover = ByteArray(0)
                leftoverOffset = 0
                return Pair(slice, slice.size)
            }
            val n = connection.bulkTransfer(epIn, ioBuf, ioBuf.size, timeoutMs)
            if (n < 0) {
                throw IllegalStateException("USB bulkTransfer IN 超时或断开")
            }
            return Pair(ioBuf, n)
        }

        private fun saveLeftover(buf: ByteArray, start: Int, len: Int) {
            if (len <= 0) return
            leftover = buf.copyOfRange(start, start + len)
            leftoverOffset = 0
        }

        private fun readResponseOrDrainData(dataOut: OutputStream?, timeoutMs: Int): Int {
            while (true) {
                val (firstBuf, firstLen) = readChunk(timeoutMs)
                if (firstLen < 12) {
                    throw IllegalStateException("收到不完整的 PTP 容器头（$firstLen 字节）")
                }
                val totalLenUnsigned = (
                    (firstBuf[0].toLong() and 0xFFL) or
                        ((firstBuf[1].toLong() and 0xFFL) shl 8) or
                        ((firstBuf[2].toLong() and 0xFFL) shl 16) or
                        ((firstBuf[3].toLong() and 0xFFL) shl 24)
                    )
                val containerType =
                    (firstBuf[4].toInt() and 0xFF) or ((firstBuf[5].toInt() and 0xFF) shl 8)
                val code =
                    (firstBuf[6].toInt() and 0xFF) or ((firstBuf[7].toInt() and 0xFF) shl 8)

                if (totalLenUnsigned < 12L || totalLenUnsigned > MAX_PTP_PACKET_BYTES) {
                    throw IllegalStateException("非法 PTP 包长度：$totalLenUnsigned")
                }

                val firstBodyAvail = firstLen - 12
                val expectedBody = totalLenUnsigned - 12L

                if (containerType == PTP_TYPE_RESPONSE) {
                    if (firstLen > totalLenUnsigned.toInt()) {
                        saveLeftover(firstBuf, totalLenUnsigned.toInt(), firstLen - totalLenUnsigned.toInt())
                    }
                    return code
                }

                if (containerType == PTP_TYPE_DATA) {
                    var writtenBody = 0L
                    val writeFromFirst = minOf(firstBodyAvail.toLong(), expectedBody).toInt()
                    if (writeFromFirst > 0) {
                        dataOut?.write(firstBuf, 12, writeFromFirst)
                        writtenBody += writeFromFirst
                    }
                    if (firstLen > totalLenUnsigned.toInt()) {
                        saveLeftover(firstBuf, totalLenUnsigned.toInt(), firstLen - totalLenUnsigned.toInt())
                    }
                    while (writtenBody < expectedBody) {
                        val (chunkBuf, chunkLen) = readChunk(timeoutMs)
                        if (chunkLen == 0) break
                        val need = expectedBody - writtenBody
                        val take = minOf(chunkLen.toLong(), need).toInt()
                        if (take > 0) {
                            dataOut?.write(chunkBuf, 0, take)
                            writtenBody += take
                        }
                        if (chunkLen > take) {
                            saveLeftover(chunkBuf, take, chunkLen - take)
                        }
                    }
                    // Continue loop to read the mandatory trailing PTP_TYPE_RESPONSE packet.
                    continue
                }

                // Skip any unexpected event packet interleaved on bulk pipe.
                var skipped = firstBodyAvail.toLong()
                while (skipped < expectedBody) {
                    val (_, chunkLen) = readChunk(timeoutMs)
                    if (chunkLen <= 0) break
                    skipped += chunkLen
                }
            }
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
