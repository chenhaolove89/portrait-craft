package dev.portraitcraft.mobile

import java.io.FileOutputStream
import java.util.UUID

/**
 * Canon EOS USB OTG PTP Vendor Adapter (EOS R5/R5 II/R6/R6 II/R8/R7/RP/5D4/M50):
 * - Handshakes via EOS_SetRemoteMode(0x9114, 1) + EOS_SetEventMode(0x9115, 1)
 * - Requests dual capture destination (Card + Host = 0x06, fallback Host = 0x04) via 0x9110 / 0xD11C
 * - Parses Canon TLV event stream from EOS_GetEvent(0x9116):
 *     * 0xC181 DirItemCreated / 0xC1A7 DirItemCreatedDT (card capture)
 *     * 0xC186 DirItemRequestTransfer / 0xC1A9 DirItemRequestTransferDT (SDRAM direct transfer)
 * - Always acknowledges/cancels SDRAM transfers via 0x9117/0x9118 so burst buffer never stalls
 * - On-demand Live View via EvfMode(0xD1B3) + EvfOutputDevice(0xD1B0) + EOS_GetViewFinderData(0x9153)
 * - Remote soft-shutter via EOS_RemoteReleaseOn/Off (0x9128/0x9129) with legacy 0x910F fallback.
 */
class CanonEosAdapter : CameraSessionAdapter {
    override val brandKey: String = "canon"
    override val protocolMode: String = "canon_eos"

    data class CanonCaptureEvent(
        val eventType: Int,
        val objectHandle: Int,
        val objectFormat: Int,
        val sizeBytes: Long,
        val filename: String,
        val requiresTransferAck: Boolean,
    )

    override fun matches(vendorId: Int, deviceInfo: ParsedDeviceInfo): Boolean {
        val isCanon = vendorId == PtpConstants.VENDOR_CANON ||
            deviceInfo.manufacturer.contains("canon", ignoreCase = true)
        if (!isCanon) return false
        return deviceInfo.operations.contains(PtpConstants.OP_CANON_SET_REMOTE_MODE) ||
            deviceInfo.operations.contains(PtpConstants.OP_CANON_GET_EVENT)
    }

    override fun runSession(
        transport: PtpTransport,
        deviceInfo: ParsedDeviceInfo,
        host: CameraAdapterHost,
    ): SessionOutcome {
        val ops = deviceInfo.operations
        val supportsEvf = ops.contains(PtpConstants.OP_CANON_GET_VIEWFINDER_DATA) &&
            ops.contains(PtpConstants.OP_CANON_SET_DEVICE_PROP_VALUE_EX)
        val supportsNewShutter = ops.contains(PtpConstants.OP_CANON_REMOTE_RELEASE_ON) &&
            ops.contains(PtpConstants.OP_CANON_REMOTE_RELEASE_OFF)
        val supportsLegacyShutter = ops.contains(PtpConstants.OP_CANON_REMOTE_RELEASE)
        val supportsRemoteShutter = supportsNewShutter || supportsLegacyShutter
        val supportsPartialEx = ops.contains(PtpConstants.OP_CANON_GET_PARTIAL_OBJECT_EX)

        if (ops.contains(PtpConstants.OP_CANON_SET_REMOTE_MODE)) {
            val rc = transport.commandNoData(PtpConstants.OP_CANON_SET_REMOTE_MODE, intArrayOf(1), timeoutMs = 2500)
            if (rc != PtpConstants.RC_OK && rc != PtpConstants.RC_DEVICE_BUSY) {
                throw IllegalStateException("Canon SetRemoteMode(1) 失败：0x${rc.toString(16)}")
            }
        }
        if (ops.contains(PtpConstants.OP_CANON_SET_EVENT_MODE)) {
            val rc = transport.commandNoData(PtpConstants.OP_CANON_SET_EVENT_MODE, intArrayOf(1), timeoutMs = 2500)
            if (rc != PtpConstants.RC_OK && rc != PtpConstants.RC_DEVICE_BUSY) {
                throw IllegalStateException("Canon SetEventMode(1) 失败：0x${rc.toString(16)}")
            }
        }

        // Request dual backup (Card + Host) across EOS generations:
        // Newer R/M bodies use bitmask 0x06 (Card=2 | Host/HD=4) or 0x04 (Host);
        // Classic DSLR/EOS bodies also accept 0x03 (Card=1 | PC=2) or 0x02 (PC).
        if (ops.contains(PtpConstants.OP_CANON_SET_DEVICE_PROP_VALUE_EX)) {
            for (dest in intArrayOf(0x06, 0x03, 0x04, 0x02)) {
                val rc = setCanonPropU32(transport, PtpConstants.PROP_CANON_CAPTURE_DESTINATION, dest)
                if (rc == PtpConstants.RC_OK) break
            }
        }

        // Drain initial burst of connect-time property change events so we only react to newly shot frames.
        for (i in 0 until 4) {
            if (!host.isRunning()) return SessionOutcome.STOPPED
            val res = transport.commandGetData(PtpConstants.OP_CANON_GET_EVENT, IntArray(0), timeoutMs = 1500)
            if (res.responseCode != PtpConstants.RC_OK || res.data.size <= 8) break
        }

        val displayName = host.deviceModel.ifEmpty { "Canon EOS" }
        host.recordDiagnostic("canon_eos_connected evf=$supportsEvf shutter=$supportsRemoteShutter partialEx=$supportsPartialEx")
        host.updateSessionActive(
            brand = brandKey,
            protocolMode = protocolMode,
            supportsLiveView = supportsEvf,
            supportsRemoteShutter = supportsRemoteShutter,
            hintMessage = "已连接 $displayName（佳能 EOS 有线边拍边传已就绪）",
            menuSetupTip = PtpConstants.menuSetupTipForBrand("canon"),
        )
        host.markStable()

        val seenHandles = HashSet<Int>(256)
        var evfActive = false
        var lastEventPollMs = 0L
        var fastPollUntilMs = 0L
        var fpsWindowStart = System.currentTimeMillis()
        var fpsWindowFrames = 0
        var currentFps = 0
        var consecutiveErrors = 0

        try {
            while (host.isRunning()) {
                val now = System.currentTimeMillis()
                val wantLive = supportsEvf && host.isLiveViewEnabled()

                // 1. Remote shutter
                if (host.consumeShutterRequest()) {
                    try {
                        triggerCanonShutter(transport, supportsNewShutter, supportsLegacyShutter)
                        fastPollUntilMs = System.currentTimeMillis() + 7000L
                    } catch (ex: Exception) {
                        host.setLastError("佳能遥控快门失败：${ex.message}", "shutterFailed")
                    }
                }

                // 2. Toggle EVF Live View cleanly on demand (prefer 0x03 = TFT+PC so camera screen stays usable)
                if (wantLive && !evfActive) {
                    setCanonPropU32(transport, PtpConstants.PROP_CANON_EVF_MODE, 1)
                    var outRc = setCanonPropU32(transport, PtpConstants.PROP_CANON_EVF_OUTPUT_DEVICE, 0x03)
                    if (outRc != PtpConstants.RC_OK) {
                        outRc = setCanonPropU32(transport, PtpConstants.PROP_CANON_EVF_OUTPUT_DEVICE, 0x02)
                    }
                    if (outRc == PtpConstants.RC_OK) {
                        evfActive = true
                    }
                } else if (!wantLive && evfActive) {
                    setCanonPropU32(transport, PtpConstants.PROP_CANON_EVF_OUTPUT_DEVICE, 0x01)
                    evfActive = false
                    currentFps = 0
                    host.clearLiveFrame()
                }

                // 3. Poll Canon TLV event stream
                val pollIntervalMs = when {
                    now < fastPollUntilMs -> 100L
                    !evfActive -> 180L
                    else -> 280L
                }
                if (now - lastEventPollMs >= pollIntervalMs) {
                    lastEventPollMs = now
                    try {
                        val evRes = transport.commandGetData(PtpConstants.OP_CANON_GET_EVENT, IntArray(0), timeoutMs = 2000)
                        if (evRes.responseCode == PtpConstants.RC_OK && evRes.data.size >= 8) {
                            consecutiveErrors = 0
                            val events = parseCanonEvents(evRes.data)
                            for (ev in events) {
                                if (!host.isRunning()) return SessionOutcome.STOPPED
                                if (ev.objectHandle == 0 || seenHandles.contains(ev.objectHandle)) {
                                    if (ev.requiresTransferAck && ev.objectHandle != 0) {
                                        ackOrCancelCanonTransfer(transport, ops, ev.objectHandle, completed = true)
                                    }
                                    continue
                                }
                                val ok = handleCanonCaptureEvent(transport, ops, host, ev, supportsPartialEx)
                                if (ok) {
                                    seenHandles.add(ev.objectHandle)
                                    fastPollUntilMs = System.currentTimeMillis() + 3000L
                                }
                            }
                        } else if (evRes.responseCode != PtpConstants.RC_DEVICE_BUSY) {
                            consecutiveErrors += 1
                            if (consecutiveErrors >= 6) {
                                host.setLastError("佳能事件通道响应异常（0x${evRes.responseCode.toString(16)}）", "usbTransfer")
                                return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                            }
                        }
                    } catch (_: InterruptedException) {
                        return SessionOutcome.STOPPED
                    } catch (ex: Exception) {
                        consecutiveErrors += 1
                        if (!host.isRunning()) return SessionOutcome.STOPPED
                        host.setLastError("佳能 USB 通信波动：${ex.message}", "usbTransfer")
                        if (consecutiveErrors >= 3) {
                            return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                        }
                    }
                }

                if (!evfActive) {
                    Thread.sleep(35)
                    continue
                }

                // 4. Pull Canon EVF Live View frame
                try {
                    val lv = transport.commandGetData(
                        PtpConstants.OP_CANON_GET_VIEWFINDER_DATA,
                        intArrayOf(0x00100000),
                        timeoutMs = 1500,
                    )
                    when (lv.responseCode) {
                        PtpConstants.RC_OK -> {
                            consecutiveErrors = 0
                            val jpeg = PtpBinary.extractEmbeddedJpeg(lv.data)
                            if (jpeg != null) {
                                fpsWindowFrames += 1
                                val elapsed = System.currentTimeMillis() - fpsWindowStart
                                if (elapsed >= 1000L) {
                                    currentFps = ((fpsWindowFrames * 1000L) / elapsed).toInt()
                                    fpsWindowFrames = 0
                                    fpsWindowStart = System.currentTimeMillis()
                                }
                                host.publishLiveFrame(jpeg, currentFps)
                            }
                        }
                        PtpConstants.RC_DEVICE_BUSY, PtpConstants.RC_CANON_OBJECT_NOT_READY -> {
                            fastPollUntilMs = System.currentTimeMillis() + 4000L
                            Thread.sleep(30)
                        }
                        else -> Thread.sleep(40)
                    }
                } catch (_: InterruptedException) {
                    return SessionOutcome.STOPPED
                } catch (ex: Exception) {
                    consecutiveErrors += 1
                    if (!host.isRunning()) return SessionOutcome.STOPPED
                    if (consecutiveErrors >= 3) {
                        host.setLastError("佳能实时取景波动：${ex.message}", "liveUnavailable")
                        return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                    }
                    Thread.sleep(40)
                }
            }
            return SessionOutcome.STOPPED
        } finally {
            // Release camera LCD & physical buttons cleanly on disconnect.
            try {
                if (evfActive) {
                    setCanonPropU32(transport, PtpConstants.PROP_CANON_EVF_OUTPUT_DEVICE, 0x01)
                }
            } catch (_: Exception) {
            }
            try {
                if (ops.contains(PtpConstants.OP_CANON_SET_EVENT_MODE)) {
                    transport.commandNoData(PtpConstants.OP_CANON_SET_EVENT_MODE, intArrayOf(0), timeoutMs = 400)
                }
                if (ops.contains(PtpConstants.OP_CANON_SET_REMOTE_MODE)) {
                    transport.commandNoData(PtpConstants.OP_CANON_SET_REMOTE_MODE, intArrayOf(0), timeoutMs = 400)
                }
            } catch (_: Exception) {
            }
        }
    }

    private fun setCanonPropU32(transport: PtpTransport, propCode: Int, value: Int): Int {
        // Canon SetDevicePropValueEx payload: [u32 totalSize=12][u32 propCode][u32 value]
        val payload = PtpBinary.u32LeBytes(12, propCode, value)
        return try {
            transport.commandSendData(
                PtpConstants.OP_CANON_SET_DEVICE_PROP_VALUE_EX,
                IntArray(0),
                payload,
                timeoutMs = 1500,
            )
        } catch (_: Exception) {
            -1
        }
    }

    private fun triggerCanonShutter(
        transport: PtpTransport,
        supportsNew: Boolean,
        supportsLegacy: Boolean,
    ) {
        if (supportsNew) {
            var half = false
            var full = false
            try {
                transport.commandNoData(PtpConstants.OP_CANON_REMOTE_RELEASE_ON, intArrayOf(1, 0), timeoutMs = 2000)
                half = true
                Thread.sleep(160)
                transport.commandNoData(PtpConstants.OP_CANON_REMOTE_RELEASE_ON, intArrayOf(2, 0), timeoutMs = 2000)
                full = true
                Thread.sleep(140)
            } finally {
                if (full) {
                    try {
                        transport.commandNoData(PtpConstants.OP_CANON_REMOTE_RELEASE_OFF, intArrayOf(2), timeoutMs = 1500)
                    } catch (_: Exception) {
                    }
                }
                if (half) {
                    try {
                        transport.commandNoData(PtpConstants.OP_CANON_REMOTE_RELEASE_OFF, intArrayOf(1), timeoutMs = 1500)
                    } catch (_: Exception) {
                    }
                }
            }
        } else if (supportsLegacy) {
            transport.commandNoData(PtpConstants.OP_CANON_REMOTE_RELEASE, IntArray(0), timeoutMs = 3000)
        }
    }

    private fun handleCanonCaptureEvent(
        transport: PtpTransport,
        ops: Set<Int>,
        host: CameraAdapterHost,
        ev: CanonCaptureEvent,
        supportsPartialEx: Boolean,
    ): Boolean {
        var formatCode = ev.objectFormat
        var rawName = ev.filename
        var expectedSize = ev.sizeBytes

        // Enrich via GetObjectInfo if filename/format is absent in the event payload.
        if (rawName.isEmpty() || formatCode == 0) {
            val oi = transport.commandGetData(PtpConstants.OP_GET_OBJECT_INFO, intArrayOf(ev.objectHandle), timeoutMs = 2000)
            if (oi.responseCode == PtpConstants.RC_OK && oi.data.size >= 52) {
                if (formatCode == 0) formatCode = PtpBinary.readU16Le(oi.data, 4)
                if (expectedSize <= 0L) expectedSize = PtpBinary.readU32Le(oi.data, 8).toLong() and 0xFFFFFFFFL
                if (rawName.isEmpty()) rawName = PtpBinary.readPtpStringAt(oi.data, 52).trim()
            }
        }

        val classified = host.classifyObject(formatCode, rawName, fallbackPrefix = "EOS")
        if (!classified.supported || !host.shouldKeepByFilter(classified.isRaw)) {
            if (ev.requiresTransferAck) {
                ackOrCancelCanonTransfer(transport, ops, ev.objectHandle, completed = false)
            }
            return true
        }

        val captureId = UUID.randomUUID().toString().replace("-", "").take(16)
        val targetFile = host.allocateCaptureFile(captureId, classified.safeName)
        var downloaded = false

        try {
            if (ev.requiresTransferAck && supportsPartialEx && expectedSize > 0L) {
                downloaded = downloadCanonPartialObject(transport, ev.objectHandle, expectedSize, targetFile)
            }
            if (!downloaded) {
                val rc = FileOutputStream(targetFile).use { fos ->
                    transport.commandGetDataToStream(
                        PtpConstants.OP_GET_OBJECT,
                        intArrayOf(ev.objectHandle),
                        fos,
                        timeoutMs = 30000,
                    )
                }
                downloaded = (rc == PtpConstants.RC_OK && targetFile.exists() && targetFile.length() > 0L)
            }
        } finally {
            if (ev.requiresTransferAck) {
                ackOrCancelCanonTransfer(transport, ops, ev.objectHandle, completed = downloaded)
            }
        }

        if (downloaded && targetFile.exists() && targetFile.length() > 0L) {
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
        return false
    }

    private fun downloadCanonPartialObject(
        transport: PtpTransport,
        handle: Int,
        totalSize: Long,
        targetFile: java.io.File,
    ): Boolean {
        val chunkSize = 1024 * 1024 // 1 MB slices (standard EOS GetPartialObjectEx stride)
        var offset = 0L
        FileOutputStream(targetFile).use { fos ->
            while (offset < totalSize) {
                val want = minOf(chunkSize.toLong(), totalSize - offset).toInt()
                val beforeLen = targetFile.length()
                val rc = transport.commandGetDataToStream(
                    PtpConstants.OP_CANON_GET_PARTIAL_OBJECT_EX,
                    intArrayOf(handle, offset.toInt(), want),
                    fos,
                    timeoutMs = 20000,
                )
                fos.flush()
                if (rc != PtpConstants.RC_OK) return false
                val written = targetFile.length() - beforeLen
                if (written <= 0L) break
                offset += written
                if (written < want.toLong()) break
            }
        }
        return targetFile.exists() && targetFile.length() > 0L && (totalSize <= 0L || targetFile.length() >= totalSize)
    }

    private fun ackOrCancelCanonTransfer(
        transport: PtpTransport,
        ops: Set<Int>,
        handle: Int,
        completed: Boolean,
    ) {
        val op = if (completed) {
            PtpConstants.OP_CANON_TRANSFER_COMPLETE
        } else if (ops.contains(PtpConstants.OP_CANON_CANCEL_TRANSFER)) {
            PtpConstants.OP_CANON_CANCEL_TRANSFER
        } else {
            PtpConstants.OP_CANON_TRANSFER_COMPLETE
        }
        if (ops.contains(op)) {
            try {
                transport.commandNoData(op, intArrayOf(handle), timeoutMs = 1500)
            } catch (_: Exception) {
            }
        }
    }

    companion object {
        /**
         * Parse Canon EOS TLV event buffer returned by EOS_GetEvent (0x9116).
         * Record layout: [u32 size][u32 eventType][payload...], terminated by size == 0 or end-of-buffer.
         * Supports both compact 20-byte RequestObjectTransfer (0xC186) and extended 28/32+ byte
         * DirItemCreated / RequestTransferDT (0xC181 / 0xC1A7 / 0xC1A9) layouts across EOS generations.
         */
        fun parseCanonEvents(data: ByteArray): List<CanonCaptureEvent> {
            val out = ArrayList<CanonCaptureEvent>()
            var off = 0
            while (off + 8 <= data.size) {
                val entrySize = PtpBinary.readU32Le(data, off)
                val eventType = PtpBinary.readU32Le(data, off + 4)
                if (entrySize < 8 || off + entrySize > data.size) break

                when (eventType) {
                    PtpConstants.EV_CANON_DIR_ITEM_CREATED,
                    PtpConstants.EV_CANON_DIR_ITEM_REQUEST_TRANSFER,
                    PtpConstants.EV_CANON_DIR_ITEM_CREATED_DT,
                    PtpConstants.EV_CANON_DIR_ITEM_REQUEST_TRANSFER_DT,
                    -> {
                        val isTransferReq = eventType == PtpConstants.EV_CANON_DIR_ITEM_REQUEST_TRANSFER ||
                            eventType == PtpConstants.EV_CANON_DIR_ITEM_REQUEST_TRANSFER_DT
                        val isDt = eventType == PtpConstants.EV_CANON_DIR_ITEM_CREATED_DT ||
                            eventType == PtpConstants.EV_CANON_DIR_ITEM_REQUEST_TRANSFER_DT
                        if (entrySize >= 12) {
                            val handle = PtpBinary.readU32Le(data, off + 8)
                            var format = 0
                            var size = 0L
                            var filename = ""
                            if (eventType == PtpConstants.EV_CANON_DIR_ITEM_REQUEST_TRANSFER && entrySize in 16..24) {
                                // Compact libgphoto2 RequestObjectTransfer (20B):
                                // [0..3 size][4..7 type=0xC186][8..11 handle][12..15 format][16..19 fileSize?]
                                format = PtpBinary.readU16Le(data, off + 12)
                                if (entrySize >= 20) {
                                    size = PtpBinary.readU32Le(data, off + 16).toLong() and 0xFFFFFFFFL
                                }
                            } else if (entrySize >= 24) {
                                // Extended DirItemCreated / RequestTransfer / DT layouts:
                                // [0..3 size][4..7 type][8..11 handle][12..15 storageId][16..17 format][18..19 pad][20..23 fileSize]
                                format = PtpBinary.readU16Le(data, off + 16)
                                size = PtpBinary.readU32Le(data, off + 20).toLong() and 0xFFFFFFFFL
                                val nameOffset = off + (if (isDt) 32 else 28)
                                if (nameOffset < off + entrySize) {
                                    filename = PtpBinary.readNullTerminatedAscii(data, nameOffset, off + entrySize)
                                }
                            }
                            if (handle != 0) {
                                out.add(
                                    CanonCaptureEvent(
                                        eventType = eventType,
                                        objectHandle = handle,
                                        objectFormat = format,
                                        sizeBytes = size,
                                        filename = filename,
                                        requiresTransferAck = isTransferReq,
                                    ),
                                )
                            }
                        }
                    }
                }
                off += entrySize
            }
            return out
        }
    }
}
