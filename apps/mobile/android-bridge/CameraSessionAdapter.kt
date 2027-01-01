package dev.portraitcraft.mobile

import java.io.File
import java.io.FileOutputStream
import java.util.UUID

enum class SessionOutcome {
    STOPPED,
    NEED_PC_REMOTE_MENU,
    RECOVERABLE_ERROR,
    HAD_ACTIVITY_THEN_DROPPED,
}

data class PendingCapture(
    val captureId: String,
    val filename: String,
    val file: File,
    val sizeBytes: Long,
    val isRaw: Boolean,
    val createdAtMs: Long,
    val source: String = "usb",
)

data class ClassifiedPhoto(
    val supported: Boolean,
    val isRaw: Boolean,
    val safeName: String,
)

/**
 * Callback bridge provided by the orchestrator to every camera vendor adapter.
 * Keeps adapters 100% pure Kotlin and testable on JVM without Android framework classes.
 */
interface CameraAdapterHost {
    val deviceModel: String

    fun isRunning(): Boolean
    fun isLiveViewEnabled(): Boolean
    fun consumeShutterRequest(): Boolean
    fun shouldKeepByFilter(isRaw: Boolean): Boolean
    fun classifyObject(objectFormat: Int, rawName: String, fallbackPrefix: String): ClassifiedPhoto
    fun allocateCaptureFile(captureId: String, safeName: String): File
    fun enqueueCapture(capture: PendingCapture)
    fun publishLiveFrame(jpeg: ByteArray, fps: Int)
    fun clearLiveFrame()
    fun markStable()
    fun updateSessionActive(
        brand: String,
        protocolMode: String,
        supportsLiveView: Boolean,
        supportsRemoteShutter: Boolean,
        hintMessage: String,
        menuSetupTip: String = "",
    )
    fun updateHint(hintMessage: String, hintCode: String)
    fun setLastError(error: String, errorCode: String)
    fun setNeedsMenu(hintMessage: String, menuSetupTip: String = "")
    fun recordDiagnostic(event: String)
}

/** Pluggable vendor-specific PTP camera session adapter. */
interface CameraSessionAdapter {
    val brandKey: String
    val protocolMode: String

    fun matches(vendorId: Int, deviceInfo: ParsedDeviceInfo): Boolean

    fun runSession(
        transport: PtpTransport,
        deviceInfo: ParsedDeviceInfo,
        host: CameraAdapterHost,
    ): SessionOutcome
}

/** Shared PTP storage & object helper functions reused across multiple brand adapters. */
object PtpObjectHelpers {
    fun enumerateStorageObjectHandles(
        transport: PtpTransport,
        isRunning: () -> Boolean,
    ): List<Int> {
        val out = ArrayList<Int>()
        val stRes = transport.commandGetData(PtpConstants.OP_GET_STORAGE_IDS, IntArray(0), timeoutMs = 2000)
        val storageIds = if (stRes.responseCode == PtpConstants.RC_OK && stRes.data.size >= 4) {
            PtpBinary.readU32Array(stRes.data, 0)
        } else {
            IntArray(0)
        }
        // Fallback to wildcard storage ID 0xFFFFFFFF when camera exposes virtual SDRAM handles
        // without reporting mounted card storage IDs (common on Fujifilm X/GFX USB Tether mode).
        val targets = if (storageIds.isNotEmpty()) storageIds else intArrayOf(0xFFFFFFFF.toInt())
        for (sid in targets) {
            if (!isRunning()) break
            val handlesRes = transport.commandGetData(
                PtpConstants.OP_GET_OBJECT_HANDLES,
                intArrayOf(sid, 0, 0),
                timeoutMs = 3000,
            )
            if (handlesRes.responseCode == PtpConstants.RC_OK && handlesRes.data.size >= 4) {
                val handles = PtpBinary.readU32Array(handlesRes.data, 0)
                for (h in handles) out.add(h)
            }
        }
        return out
    }

    /**
     * Pull a single PTP object handle via GetObjectInfo + GetObject into the unified capture queue.
     * Returns true if the handle is fully processed (downloaded, filtered, or unsupported) and can be
     * marked seen; returns false if the camera returned DeviceBusy/0-byte and should be retried next tick.
     */
    fun pullStandardObjectHandle(
        transport: PtpTransport,
        host: CameraAdapterHost,
        handle: Int,
        fallbackPrefix: String,
        drainWhenFiltered: Boolean = false,
    ): Boolean {
        val infoRes = transport.commandGetData(
            PtpConstants.OP_GET_OBJECT_INFO,
            intArrayOf(handle),
            timeoutMs = 2500,
        )
        if (infoRes.responseCode == PtpConstants.RC_DEVICE_BUSY) {
            return false
        }
        if (infoRes.responseCode != PtpConstants.RC_OK || infoRes.data.size < 52) {
            return true
        }

        val objectFormat = PtpBinary.readU16Le(infoRes.data, 4)
        val compressedSize = PtpBinary.readU32Le(infoRes.data, 8).toLong() and 0xFFFFFFFFL
        if (objectFormat == PtpConstants.OFC_ASSOCIATION || objectFormat == 0) {
            return true
        }
        if (compressedSize <= 0L) {
            return false
        }

        val rawName = PtpBinary.readPtpStringAt(infoRes.data, 52).trim()
        val classified = host.classifyObject(objectFormat, rawName, fallbackPrefix)
        if (!classified.supported) {
            return true
        }
        if (!host.shouldKeepByFilter(classified.isRaw)) {
            if (drainWhenFiltered) {
                transport.commandGetDataToStream(
                    PtpConstants.OP_GET_OBJECT,
                    intArrayOf(handle),
                    NullOutputStream(),
                    timeoutMs = 20000,
                )
            }
            return true
        }

        val captureId = UUID.randomUUID().toString().replace("-", "").take(16)
        val targetFile = host.allocateCaptureFile(captureId, classified.safeName)
        val rc = FileOutputStream(targetFile).use { fos ->
            transport.commandGetDataToStream(
                PtpConstants.OP_GET_OBJECT,
                intArrayOf(handle),
                fos,
                timeoutMs = 30000,
            )
        }
        if (rc == PtpConstants.RC_OK && targetFile.exists() && targetFile.length() > 0L) {
            host.enqueueCapture(
                PendingCapture(
                    captureId = captureId,
                    filename = classified.safeName,
                    file = targetFile,
                    sizeBytes = targetFile.length(),
                    isRaw = classified.isRaw,
                    createdAtMs = System.currentTimeMillis(),
                    source = "usb",
                ),
            )
            return true
        }
        targetFile.delete()
        return rc != PtpConstants.RC_DEVICE_BUSY
    }
}

// Publish each code and its legacy string as a single snapshot, even across USB worker threads.
internal data class BridgeNotice(val code: String = "", val text: String = "")

internal fun menuTipCodeForBrand(brand: String): String = when (brand) {
    "sony" -> "menuSony"
    "canon" -> "menuCanon"
    "nikon" -> "menuNikon"
    "fujifilm" -> "menuFujifilm"
    "panasonic" -> "menuPanasonic"
    else -> "menuGeneric"
}

// Device model is the only interpolated value. Never forward exception text as parameters.
internal fun cameraHintParams(model: String): Map<String, String> {
    val safe = model.trim().take(64).filter { it.isLetterOrDigit() || it in " -+_()." }
    return if (safe.isBlank()) emptyMap() else mapOf("model" to safe)
}
