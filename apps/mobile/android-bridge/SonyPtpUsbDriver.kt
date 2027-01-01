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
import java.io.File
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ConcurrentLinkedDeque
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * Multi-brand Android USB Host (OTG) camera orchestrator (retaining the `SonyPtpUsbDriver`
 * facade name for 100% compatibility with PortraitCraftAndroidBridge):
 * - Dispatches to native vendor adapters in priority order:
 *     SonySdioAdapter -> CanonEosAdapter -> NikonMtpAdapter ->
 *     FujifilmPtpAdapter -> PanasonicLumixAdapter -> GenericPtpAdapter (USB Interrupt first)
 * - Unifies USB OTG and Wireless FTP captures into one durable `PendingCapture` queue
 *   preserving P1-2 "persist to IndexedDB before ACK/delete" durability guarantees
 * - Captures structured PTP diagnostics (VID/PID/OpCodes/Props/Endpoints/Events) for rapid troubleshooting.
 */
class SonyPtpUsbDriver(private val activity: Activity) {

    companion object {
        private const val MAX_PENDING_CAPTURES = 48
        private const val MAX_AUTO_RECONNECTS = 5
        private const val PERMISSION_DEDUP_WINDOW_MS = 4000L
        private const val MAX_DIAG_EVENTS = 24
    }

    private val actionUsbPermission = "${activity.packageName}.USB_CAMERA_PERMISSION"
    private val usbManager: UsbManager? =
        activity.getSystemService(Context.USB_SERVICE) as? UsbManager
    val captureDir: File = File(activity.cacheDir, "sony_captures").apply { mkdirs() }

    private val adapters: List<CameraSessionAdapter> = listOf(
        SonySdioAdapter(),
        CanonEosAdapter(),
        NikonMtpAdapter(),
        FujifilmPtpAdapter(),
        PanasonicLumixAdapter(),
        GenericPtpAdapter(),
    )

    private val workerRunning = AtomicBoolean(false)
    private val shutterRequested = AtomicBoolean(false)
    private val liveViewEnabled = AtomicBoolean(false)
    private var workerThread: Thread? = null
    private var receiverRegistered = false

    private val latestLiveJpeg = AtomicReference<ByteArray?>(null)
    private val frameSeq = AtomicLong(0L)

    private val captureOrder = ConcurrentLinkedDeque<String>()
    private val captureMap = ConcurrentHashMap<String, PendingCapture>()
    private val diagEvents = ConcurrentLinkedDeque<String>()

    @Volatile private var state: String = "idle"
    @Volatile private var brand: String = "none"
    @Volatile private var protocolMode: String = "none"
    @Volatile private var supportsLiveView: Boolean = false
    @Volatile private var supportsRemoteShutter: Boolean = false
    @Volatile private var captureFormatFilter: String = "raw_and_jpeg"
    @Volatile private var deviceModel: String = ""
    @Volatile private var vendorId: Int = 0
    @Volatile private var productId: Int = 0
    @Volatile private var activeDeviceId: Int = -1
    @Volatile private var lastPermissionRequestMs: Long = 0L
    @Volatile private var hasPermission: Boolean = false
    @Volatile private var pcRemoteActive: Boolean = false
    @Volatile private var liveViewReady: Boolean = false
    @Volatile private var currentFps: Int = 0
    @Volatile private var hint = BridgeNotice()
    @Volatile private var menuSetupTip: String = ""
    @Volatile private var failure = BridgeNotice()
    @Volatile private var captureCounter: Int = 1

    // Latest parsed DeviceInfo & endpoints for one-click PTP diagnostics export
    @Volatile private var lastDeviceInfo: ParsedDeviceInfo? = null
    @Volatile private var lastEndpointsDesc: List<String> = emptyList()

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
                        failure = BridgeNotice()
                        startWorkerForDevice(dev, forceReset = false)
                    } else {
                        hasPermission = false
                        state = "permission_denied"
                        hint = BridgeNotice("usbDenied", "未授予 USB 相机访问权限，请点击「连接相机」并在弹窗中允许。")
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
                        stopWorker("idle", "相机 USB 连接已断开", "usbDetached")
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
            failure = BridgeNotice("usbRegister", "注册 USB 监听失败：${ex.message}")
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
        if (device.vendorId in PtpConstants.KNOWN_CAMERA_VENDOR_IDS) return true
        if (device.deviceClass == UsbConstants.USB_CLASS_STILL_IMAGE) return true
        for (i in 0 until device.interfaceCount) {
            if (device.getInterface(i).interfaceClass == UsbConstants.USB_CLASS_STILL_IMAGE) return true
        }
        return false
    }

    private fun findCandidateDevice(): UsbDevice? {
        val mgr = usbManager ?: return null
        val devices = mgr.deviceList?.values ?: return null
        devices.firstOrNull { it.vendorId in PtpConstants.KNOWN_CAMERA_VENDOR_IDS }?.let { return it }
        devices.firstOrNull { dev ->
            (0 until dev.interfaceCount).any { dev.getInterface(it).interfaceClass == UsbConstants.USB_CLASS_STILL_IMAGE }
        }?.let { return it }
        return devices.firstOrNull { isCameraCandidate(it) }
    }

    fun connectUsbCamera(forceReconnect: Boolean = false): JSONObject {
        val mgr = usbManager
        if (mgr == null) {
            state = "unsupported"
            failure = BridgeNotice("usbUnsupported", "当前设备不支持 Android USB Host (OTG)。")
            return buildStatusJson()
        }
        val dev = findCandidateDevice()
        if (dev == null) {
            activeDeviceId = -1
            stopWorker("no_device", "未检测到外接 USB 相机。请开启手机 OTG 并使用支持数据传输的 Type-C 线连接相机。", "usbMissing")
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
        brand = PtpConstants.brandNameForVendor(device.vendorId, device.manufacturerName ?: "")
        menuSetupTip = PtpConstants.menuSetupTipForBrand(brand)
        deviceModel = (device.productName ?: "").trim().ifEmpty {
            when (brand) {
                "sony" -> "Sony Alpha / ZV-E10"
                "canon" -> "Canon EOS"
                "nikon" -> "Nikon Z / D"
                "fujifilm" -> "Fujifilm X / GFX"
                "panasonic" -> "Panasonic Lumix"
                else -> "USB PTP Camera"
            }
        }

        if (!mgr.hasPermission(device)) {
            hasPermission = false
            state = "awaiting_permission"
            hint = BridgeNotice("usbAllow", "请在系统弹窗中点击「允许」授予 Portrait Craft 访问 $deviceModel 的 USB 权限。")
            failure = BridgeNotice()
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
        stopWorker("idle", "已主动断开 USB 相机连接", "usbStopped")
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

    fun shouldKeepCaptureByFilter(isRaw: Boolean): Boolean {
        return when (captureFormatFilter) {
            "jpeg_only" -> !isRaw
            "raw_only" -> isRaw
            else -> true
        }
    }

    fun triggerShutter(): JSONObject {
        val out = JSONObject()
        if (!workerRunning.get() || !pcRemoteActive) {
            out.put("ok", false)
            out.put("errorCode", "shutterOffline")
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

    /** Enqueue a capture delivered by either USB OTG or Embedded Wireless FTP. */
    fun enqueueExternalCapture(item: PendingCapture) {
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

    fun recordDiagnostic(event: String) {
        val stamp = System.currentTimeMillis()
        diagEvents.addLast("[$stamp] $event")
        while (diagEvents.size > MAX_DIAG_EVENTS) {
            diagEvents.pollFirst()
        }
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
                    put("source", item.source)
                },
            )
        }
        return JSONObject().apply {
            put("state", state)
            put("brand", brand)
            put("protocolMode", protocolMode)
            put("supportsLiveView", supportsLiveView)
            put("supportsRemoteShutter", supportsRemoteShutter)
            put("liveViewEnabled", liveViewEnabled.get())
            put("captureFormatFilter", captureFormatFilter)
            put("model", deviceModel)
            put("vendorId", vendorId)
            put("productId", productId)
            put("isSony", vendorId == PtpConstants.VENDOR_SONY)
            put("hasPermission", hasPermission)
            put("pcRemoteActive", pcRemoteActive)
            put("liveViewReady", liveViewReady)
            put("fps", currentFps)
            put("frameSeq", frameSeq.get())
            val notice = hint
            put("hintMessage", notice.text)
            put("hintCode", notice.code)
            if (notice.code in setOf("usbAllow", "usbConnecting", "usbReady")) {
                put("hintParams", JSONObject(cameraHintParams(deviceModel)))
            }
            put("menuSetupTip", menuSetupTip)
            if (menuSetupTip.isNotBlank()) put("menuTipCode", menuTipCodeForBrand(brand))
            val error = failure
            put("lastError", error.text)
            put("errorCode", error.code)
            put("pendingCaptures", captures)
        }
    }

    fun buildDiagnosticsJson(): JSONObject {
        val info = lastDeviceInfo
        fun hexArray(codes: Collection<Int>): JSONArray {
            val arr = JSONArray()
            codes.sorted().forEach { arr.put("0x${it.toString(16).uppercase(Locale.US).padStart(4, '0')}") }
            return arr
        }
        val maskedSerial = info?.serialNumber.orEmpty().let { s ->
            if (s.length <= 4) s else "${s.take(2)}***${s.takeLast(2)}"
        }
        return JSONObject().apply {
            put("vendorIdHex", "0x${vendorId.toString(16).uppercase(Locale.US).padStart(4, '0')}")
            put("productIdHex", "0x${productId.toString(16).uppercase(Locale.US).padStart(4, '0')}")
            put("brand", brand)
            put("protocolMode", protocolMode)
            put("state", state)
            put("manufacturer", info?.manufacturer ?: "")
            put("model", info?.model ?: deviceModel)
            put("deviceVersion", info?.deviceVersion ?: "")
            put("serialMasked", maskedSerial)
            put("supportsLiveView", supportsLiveView)
            put("supportsRemoteShutter", supportsRemoteShutter)
            put("endpoints", JSONArray(lastEndpointsDesc))
            put("operations", hexArray(info?.operations ?: emptySet()))
            put("events", hexArray(info?.events ?: emptySet()))
            put("deviceProperties", hexArray(info?.deviceProperties ?: emptySet()))
            put("recentEvents", JSONArray(diagEvents.toList()))
            val error = failure
            put("lastError", error.text)
            put("errorCode", error.code)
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
    private fun stopWorker(nextState: String, nextHint: String, hintCode: String = "") {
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
        supportsRemoteShutter = false
        protocolMode = "none"
        currentFps = 0
        latestLiveJpeg.set(null)
        state = nextState
        hint = BridgeNotice(hintCode, nextHint)
        failure = BridgeNotice()
    }

    @Synchronized
    private fun startWorkerForDevice(device: UsbDevice, forceReset: Boolean) {
        stopWorker("connecting", "正在握手连接 $deviceModel…", "usbConnecting")
        workerRunning.set(true)
        val t = Thread(
            { runAutoHealingSupervisor(device, initialForceReset = forceReset) },
            "Camera-PTP-Worker",
        ).apply { isDaemon = true }
        workerThread = t
        t.start()
    }

    private fun runAutoHealingSupervisor(initialDevice: UsbDevice, initialForceReset: Boolean = false) {
        var consecutiveFailures = 0
        var activeDevice: UsbDevice? = initialDevice
        var forceResetNextAttempt = initialForceReset

        while (workerRunning.get()) {
            val dev = activeDevice ?: findCandidateDevice()
            if (dev == null) {
                activeDeviceId = -1
                state = "no_device"
                hint = BridgeNotice("usbDetached", "相机 USB 连接已断开，请重新插好数据线。")
                break
            }
            if (usbManager?.hasPermission(dev) != true) {
                hasPermission = false
                state = "permission_denied"
                hint = BridgeNotice("usbDenied", "USB 相机权限已失效，请点击重新连接。")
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
                        if (failure.text.isBlank()) {
                            failure = BridgeNotice("usbTransfer", "USB 通信连续中断，请检查数据线后点击重连。")
                        }
                        break
                    }
                    state = "connecting"
                    hint = BridgeNotice("usbRetry", "连接短暂波动，正在自动复位重连（第 $consecutiveFailures/$MAX_AUTO_RECONNECTS 次）…")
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
                    hint = BridgeNotice("usbRetry", "正在自动恢复相机 OTG 连接…")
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
        supportsRemoteShutter = false
        protocolMode = "none"
        currentFps = 0
        workerRunning.set(false)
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
                val detectedBrand = PtpConstants.brandNameForVendor(device.vendorId, device.manufacturerName ?: "")
                val tip = PtpConstants.menuSetupTipForBrand(detectedBrand)
                state = "need_pc_remote_menu"
                brand = detectedBrand
                menuSetupTip = tip
                hint = BridgeNotice("usbStorage", "已检测到相机处于大容量存储（读卡器）模式。$tip")
                failure = BridgeNotice()
                recordDiagnostic("mass_storage_only vid=0x${device.vendorId.toString(16)}")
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
                failure = BridgeNotice("usbInterface", "未在 USB 设备上找到 PTP 相机通信接口。")
                return SessionOutcome.RECOVERABLE_ERROR
            }

            var epOut: UsbEndpoint? = null
            var epIn: UsbEndpoint? = null
            var epInt: UsbEndpoint? = null
            val epDesc = ArrayList<String>()
            for (e in 0 until ptpIntf.endpointCount) {
                val ep = ptpIntf.getEndpoint(e)
                epDesc.add("addr=0x${ep.address.toString(16)} type=${ep.type} dir=${ep.direction} maxPkt=${ep.maxPacketSize}")
                when {
                    ep.type == UsbConstants.USB_ENDPOINT_XFER_BULK && ep.direction == UsbConstants.USB_DIR_OUT -> epOut = ep
                    ep.type == UsbConstants.USB_ENDPOINT_XFER_BULK && ep.direction == UsbConstants.USB_DIR_IN -> epIn = ep
                    ep.type == UsbConstants.USB_ENDPOINT_XFER_INT && ep.direction == UsbConstants.USB_DIR_IN -> epInt = ep
                }
            }
            lastEndpointsDesc = epDesc
            if (epOut == null || epIn == null) {
                failure = BridgeNotice("usbEndpoints", "USB 相机端点不完整（缺少 Bulk IN/OUT）。")
                return SessionOutcome.RECOVERABLE_ERROR
            }

            connection = mgr.openDevice(device)
            if (connection == null) {
                failure = BridgeNotice("usbOpen", "无法打开 USB 相机连接，请检查数据线或重新授予权限。")
                return SessionOutcome.RECOVERABLE_ERROR
            }
            if (!connection.claimInterface(ptpIntf, true)) {
                failure = BridgeNotice("usbBusy", "无法独占相机 USB 接口（可能被系统相册或其他 App 占用）。")
                return SessionOutcome.RECOVERABLE_ERROR
            }
            claimedInterface = ptpIntf

            val ioChannel = AndroidUsbPtpChannel(connection, ptpIntf.id, epOut, epIn, epInt)
            transport = PtpTransport(ioChannel)

            if (forceResetBeforeHandshake) {
                transport.resetPtpInterface()
            } else {
                transport.clearEndpointHaltsAndDrain()
            }

            var openRc = try {
                transport.commandNoData(PtpConstants.OP_OPEN_SESSION, intArrayOf(1), timeoutMs = 1500)
            } catch (_: Exception) {
                -1
            }
            if (openRc != PtpConstants.RC_OK && openRc != PtpConstants.RC_SESSION_ALREADY_OPEN) {
                transport.resetPtpInterface()
                try {
                    transport.commandNoData(PtpConstants.OP_CLOSE_SESSION, IntArray(0), timeoutMs = 800)
                } catch (_: Exception) {
                }
                transport.resetTransactionCounter()
                openRc = transport.commandNoData(PtpConstants.OP_OPEN_SESSION, intArrayOf(1), timeoutMs = 2000)
            } else if (openRc == PtpConstants.RC_SESSION_ALREADY_OPEN) {
                try {
                    transport.commandNoData(PtpConstants.OP_CLOSE_SESSION, IntArray(0), timeoutMs = 800)
                } catch (_: Exception) {
                }
                transport.resetTransactionCounter()
                openRc = transport.commandNoData(PtpConstants.OP_OPEN_SESSION, intArrayOf(1), timeoutMs = 2000)
            }
            if (openRc != PtpConstants.RC_OK && openRc != PtpConstants.RC_SESSION_ALREADY_OPEN) {
                failure = BridgeNotice("usbSession", "相机 OpenSession 失败（0x${openRc.toString(16)}）")
                return SessionOutcome.RECOVERABLE_ERROR
            }

            val devInfoRes = transport.commandGetData(PtpConstants.OP_GET_DEVICE_INFO, IntArray(0), timeoutMs = 2500)
            val parsedInfo = PtpBinary.parseDeviceInfo(devInfoRes.data)
            lastDeviceInfo = parsedInfo
            if (parsedInfo.model.isNotEmpty()) {
                deviceModel = parsedInfo.model
            }
            brand = PtpConstants.brandNameForVendor(device.vendorId, parsedInfo.manufacturer)
            menuSetupTip = PtpConstants.menuSetupTipForBrand(brand)
            recordDiagnostic("device_info brand=$brand model=$deviceModel ops=${parsedInfo.operations.size} intEp=${epInt != null}")

            // Sony in plain MTP mode without SDIO: guide cleanly instead of falling through to generic PTP.
            if (device.vendorId == PtpConstants.VENDOR_SONY &&
                !parsedInfo.operations.contains(PtpConstants.OP_SONY_SDIO_CONNECT)
            ) {
                state = "need_pc_remote_menu"
                hint = BridgeNotice("usbMode", "已识别到 ${deviceModel.ifEmpty { "索尼相机" }}（当前为普通文件传输/MTP模式）。${PtpConstants.menuSetupTipForBrand("sony")}")
                failure = BridgeNotice()
                return SessionOutcome.NEED_PC_REMOTE_MENU
            }

            val hostBridge = object : CameraAdapterHost {
                override val deviceModel: String get() = this@SonyPtpUsbDriver.deviceModel
                override fun isRunning(): Boolean = workerRunning.get()
                override fun isLiveViewEnabled(): Boolean = liveViewEnabled.get()
                override fun consumeShutterRequest(): Boolean = shutterRequested.getAndSet(false)
                override fun shouldKeepByFilter(isRaw: Boolean): Boolean = shouldKeepCaptureByFilter(isRaw)
                override fun classifyObject(objectFormat: Int, rawName: String, fallbackPrefix: String): ClassifiedPhoto =
                    classifyObjectFormatAndName(objectFormat, rawName, fallbackPrefix)
                override fun allocateCaptureFile(captureId: String, safeName: String): File =
                    File(captureDir, "${captureId}_$safeName")
                override fun enqueueCapture(capture: PendingCapture) = enqueueExternalCapture(capture)
                override fun publishLiveFrame(jpeg: ByteArray, fps: Int) {
                    latestLiveJpeg.set(jpeg)
                    frameSeq.incrementAndGet()
                    liveViewReady = true
                    currentFps = fps
                    state = "streaming"
                }
                override fun clearLiveFrame() {
                    liveViewReady = false
                    currentFps = 0
                    latestLiveJpeg.set(null)
                    if (state == "streaming" && pcRemoteActive) state = "connected"
                }
                override fun markStable() {
                    hadStableActivity = true
                }
                override fun updateSessionActive(
                    brand: String,
                    protocolMode: String,
                    supportsLiveView: Boolean,
                    supportsRemoteShutter: Boolean,
                    hintMessage: String,
                    menuSetupTip: String,
                ) {
                    this@SonyPtpUsbDriver.brand = brand
                    this@SonyPtpUsbDriver.protocolMode = protocolMode
                    this@SonyPtpUsbDriver.supportsLiveView = supportsLiveView
                    this@SonyPtpUsbDriver.supportsRemoteShutter = supportsRemoteShutter
                    this@SonyPtpUsbDriver.pcRemoteActive = true
                    this@SonyPtpUsbDriver.state = "connected"
                    this@SonyPtpUsbDriver.hint = BridgeNotice("usbReady", hintMessage)
                    if (menuSetupTip.isNotEmpty()) this@SonyPtpUsbDriver.menuSetupTip = menuSetupTip
                    this@SonyPtpUsbDriver.failure = BridgeNotice()
                }
                override fun updateHint(hintMessage: String, hintCode: String) {
                    this@SonyPtpUsbDriver.hint = BridgeNotice(hintCode, hintMessage)
                }
                override fun setLastError(error: String, errorCode: String) {
                    this@SonyPtpUsbDriver.failure = BridgeNotice(errorCode, error)
                }
                override fun setNeedsMenu(hintMessage: String, menuSetupTip: String) {
                    this@SonyPtpUsbDriver.state = "need_pc_remote_menu"
                    this@SonyPtpUsbDriver.hint = BridgeNotice("usbMode", hintMessage)
                    if (menuSetupTip.isNotEmpty()) this@SonyPtpUsbDriver.menuSetupTip = menuSetupTip
                    this@SonyPtpUsbDriver.failure = BridgeNotice()
                }
                override fun recordDiagnostic(event: String) = this@SonyPtpUsbDriver.recordDiagnostic(event)
            }

            val adapter = adapters.firstOrNull { it.matches(device.vendorId, parsedInfo) }
            if (adapter != null) {
                return adapter.runSession(transport, parsedInfo, hostBridge)
            }

            state = "need_pc_remote_menu"
            hint = BridgeNotice("usbMode", "已识别到 ${deviceModel.ifEmpty { "USB 相机" }}，但当前 USB 模式不支持 PTP 联机读取。$menuSetupTip")
            failure = BridgeNotice()
            return SessionOutcome.NEED_PC_REMOTE_MENU
        } catch (_: InterruptedException) {
            return SessionOutcome.STOPPED
        } catch (ex: Exception) {
            if (!workerRunning.get()) return SessionOutcome.STOPPED
            failure = BridgeNotice("usbSession", ex.message ?: "USB PTP 会话发生异常")
            recordDiagnostic("session_error ${failure.text}")
            return if (hadStableActivity) {
                SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
            } else {
                SessionOutcome.RECOVERABLE_ERROR
            }
        } finally {
            try {
                transport?.commandNoData(PtpConstants.OP_CLOSE_SESSION, IntArray(0), timeoutMs = 300)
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
            supportsRemoteShutter = false
            protocolMode = "none"
            currentFps = 0
        }
    }

    private fun classifyObjectFormatAndName(
        objectFormat: Int,
        rawName: String,
        fallbackPrefix: String,
    ): ClassifiedPhoto {
        val lower = rawName.lowercase(Locale.US)
        val isExplicitJpeg = objectFormat == PtpConstants.OFC_EXIF_JPEG ||
            lower.endsWith(".jpg") || lower.endsWith(".jpeg")
        val isExplicitRaster = isExplicitJpeg ||
            objectFormat == PtpConstants.OFC_PNG ||
            objectFormat == PtpConstants.OFC_BMP ||
            objectFormat == PtpConstants.OFC_HEIF ||
            PtpConstants.RASTER_EXTENSIONS.any { lower.endsWith(it) }
        val isExplicitRaw = !isExplicitRaster && (
            PtpConstants.RAW_EXTENSIONS.any { lower.endsWith(it) } ||
                objectFormat == PtpConstants.OFC_SONY_ARW ||
                objectFormat == PtpConstants.OFC_CANON_CR2 ||
                objectFormat == PtpConstants.OFC_CANON_CR3 ||
                objectFormat == PtpConstants.OFC_FUJI_RAF ||
                objectFormat == PtpConstants.OFC_TIFF_EP ||
                objectFormat == PtpConstants.OFC_TIFF ||
                (objectFormat == PtpConstants.OFC_NIKON_NEF && (
                    lower.isEmpty() || lower.endsWith(".nef") || lower.endsWith(".arw") ||
                        lower.endsWith(".raf") || lower.endsWith(".rw2")
                    ))
            )

        if (!isExplicitRaster && !isExplicitRaw) {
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
        val fallbackExt = when {
            !isExplicitRaw -> "JPG"
            fallbackPrefix == "EOS" -> if (objectFormat == PtpConstants.OFC_CANON_CR2) "CR2" else "CR3"
            fallbackPrefix == "NIKON" -> "NEF"
            fallbackPrefix == "FUJI" -> "RAF"
            fallbackPrefix == "LUMIX" -> "RW2"
            else -> "ARW"
        }
        val safeName = sanitizeFilename(
            if (rawName.length >= 4) rawName else "${fallbackPrefix}_${String.format(Locale.US, "%04d", seq)}.$fallbackExt",
        )
        return ClassifiedPhoto(supported = true, isRaw = isExplicitRaw, safeName = safeName)
    }

    private fun sanitizeFilename(name: String): String {
        val base = name.substringAfterLast('/').substringAfterLast('\\')
        val cleaned = base.replace(Regex("[^A-Za-z0-9._-]"), "_")
        return cleaned.ifEmpty { "CAM_${System.currentTimeMillis()}.JPG" }
    }

    private class AndroidUsbPtpChannel(
        private val connection: UsbDeviceConnection,
        private val interfaceId: Int,
        private val epOut: UsbEndpoint,
        private val epIn: UsbEndpoint,
        private val epInt: UsbEndpoint?,
    ) : PtpIoChannel {
        override val epInMaxPacket: Int = if (epIn.maxPacketSize >= 64) epIn.maxPacketSize else 512
        override val initialBulkChunkLimit: Int =
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                PtpConstants.BULK_DATA_CHUNK_HIGH_BYTES
            } else {
                PtpConstants.BULK_DATA_CHUNK_SAFE_BYTES
            }
        override val supportsInterrupt: Boolean = epInt != null

        override fun bulkOut(data: ByteArray, length: Int, timeoutMs: Int): Int {
            return connection.bulkTransfer(epOut, data, length, timeoutMs)
        }

        override fun bulkIn(buffer: ByteArray, length: Int, timeoutMs: Int): Int {
            return connection.bulkTransfer(epIn, buffer, length, timeoutMs)
        }

        override fun interruptIn(buffer: ByteArray, length: Int, timeoutMs: Int): Int {
            val ep = epInt ?: return -1
            return connection.bulkTransfer(ep, buffer, minOf(length, ep.maxPacketSize.coerceAtLeast(16)), timeoutMs)
        }

        override fun clearInEndpointHalt() {
            try {
                connection.controlTransfer(0x02, 0x01, 0, epIn.address, null, 0, 400)
            } catch (_: Exception) {
            }
        }

        override fun clearOutEndpointHalt() {
            try {
                connection.controlTransfer(0x02, 0x01, 0, epOut.address, null, 0, 400)
            } catch (_: Exception) {
            }
        }

        override fun sendPtpClassReset() {
            try {
                connection.controlTransfer(0x21, 0x66, 0, interfaceId, null, 0, 800)
            } catch (_: Exception) {
            }
        }
    }
}
