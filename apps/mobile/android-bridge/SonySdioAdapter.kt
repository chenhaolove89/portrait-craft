package dev.portraitcraft.mobile

import java.io.FileOutputStream
import java.util.UUID

/**
 * Sony Alpha / ZV-E10 / FX PC Remote (PTP SDIO extension) adapter:
 * - Dual protocol v2.00 (0x00C8) / v3.00 (0x012C) negotiation
 * - Deterministic 0x9209 property unpacking + strict binary DPD signature fallback for 0xD215/0xD221
 * - On-demand Live View streaming via 0xFFFFC002 (~28-30fps JPEG, pauses cleanly when monitor closes)
 * - Remote soft-shutter (0x9207 / 0xD2C1 / 0xD2C2) with guaranteed release in finally
 * - Zero-copy NullOutputStream SDRAM drain when filtered out by RAW/JPEG filter.
 */
class SonySdioAdapter : CameraSessionAdapter {
    override val brandKey: String = "sony"
    override val protocolMode: String = "sony_pc_remote"

    override fun matches(vendorId: Int, deviceInfo: ParsedDeviceInfo): Boolean {
        return deviceInfo.operations.contains(PtpConstants.OP_SONY_SDIO_CONNECT)
    }

    override fun runSession(
        transport: PtpTransport,
        deviceInfo: ParsedDeviceInfo,
        host: CameraAdapterHost,
    ): SessionOutcome {
        val c1 = transport.commandGetData(PtpConstants.OP_SONY_SDIO_CONNECT, intArrayOf(1, 0, 0), timeoutMs = 2500)
        if (c1.responseCode != PtpConstants.RC_OK) {
            throw IllegalStateException("Sony SDIO_Connect(1) 失败：0x${c1.responseCode.toString(16)}")
        }
        val c2 = transport.commandGetData(PtpConstants.OP_SONY_SDIO_CONNECT, intArrayOf(2, 0, 0), timeoutMs = 2500)
        if (c2.responseCode != PtpConstants.RC_OK) {
            throw IllegalStateException("Sony SDIO_Connect(2) 失败：0x${c2.responseCode.toString(16)}")
        }

        var negotiatedProtocol = PtpConstants.SONY_PROTOCOL_2_00
        for (attempt in 0 until 8) {
            if (!host.isRunning()) return SessionOutcome.STOPPED
            val ext3 = transport.commandGetData(
                PtpConstants.OP_SONY_SDIO_GET_EXT_DEVICE_INFO,
                intArrayOf(PtpConstants.SONY_PROTOCOL_3_00, 1),
                timeoutMs = 2500,
            )
            if (ext3.responseCode == PtpConstants.RC_OK && ext3.data.size >= 4) {
                negotiatedProtocol = PtpConstants.SONY_PROTOCOL_3_00
                break
            }
            val ext2 = transport.commandGetData(
                PtpConstants.OP_SONY_SDIO_GET_EXT_DEVICE_INFO,
                intArrayOf(PtpConstants.SONY_PROTOCOL_2_00),
                timeoutMs = 2500,
            )
            if (ext2.responseCode == PtpConstants.RC_OK && ext2.data.size >= 4) {
                negotiatedProtocol = PtpConstants.SONY_PROTOCOL_2_00
                break
            }
            Thread.sleep(100)
        }

        val c3 = transport.commandGetData(PtpConstants.OP_SONY_SDIO_CONNECT, intArrayOf(3, 0, 0), timeoutMs = 2500)
        if (c3.responseCode != PtpConstants.RC_OK) {
            throw IllegalStateException("Sony SDIO_Connect(3) 失败：0x${c3.responseCode.toString(16)}")
        }

        drainStalePreConnectCapture(transport, negotiatedProtocol)

        val displayName = host.deviceModel.ifEmpty { "Sony 相机" }
        host.recordDiagnostic("sony_sdio_connected protocol=0x${negotiatedProtocol.toString(16)}")
        host.updateSessionActive(
            brand = brandKey,
            protocolMode = protocolMode,
            supportsLiveView = true,
            supportsRemoteShutter = true,
            hintMessage = "已连接 $displayName（拍照自动导原片）",
            menuSetupTip = PtpConstants.menuSetupTipForBrand("sony"),
        )
        host.markStable()

        var lastPropPollMs = 0L
        var fastCapturePollUntilMs = 0L
        var checkCaptureNow = false
        var fpsWindowStart = System.currentTimeMillis()
        var fpsWindowFrames = 0
        var currentFps = 0
        var consecutiveIoErrors = 0
        var invalidLvCount = 0
        var streamedAnyFrame = false

        while (host.isRunning()) {
            val now = System.currentTimeMillis()
            val wantLive = host.isLiveViewEnabled()

            if (host.consumeShutterRequest()) {
                try {
                    triggerSonySoftShutter(transport)
                    fastCapturePollUntilMs = System.currentTimeMillis() + 7000L
                    checkCaptureNow = true
                } catch (ex: Exception) {
                    host.setLastError("遥控快门执行失败：${ex.message}", "shutterFailed")
                }
            }

            val inFastCaptureWindow = now < fastCapturePollUntilMs
            val pollIntervalMs = when {
                inFastCaptureWindow -> 150L
                !wantLive -> 220L
                else -> 450L
            }
            val shouldPollCapture = checkCaptureNow || (now - lastPropPollMs >= pollIntervalMs)
            if (shouldPollCapture) {
                lastPropPollMs = now
                val forcedCheck = checkCaptureNow
                checkCaptureNow = false
                try {
                    val result = pollAndPullSonyCapturedImages(transport, host, negotiatedProtocol, forcedCheck)
                    consecutiveIoErrors = 0
                    if (result.pulledCount > 0) {
                        fastCapturePollUntilMs = System.currentTimeMillis() + 3000L
                    }
                    if (wantLive && !streamedAnyFrame && result.liveViewStatus == 0) {
                        host.updateHint("相机实时取景暂未开启，请将相机切至拍照档并退出菜单/回放画面。", "liveUnavailable")
                    }
                } catch (_: InterruptedException) {
                    return SessionOutcome.STOPPED
                } catch (ex: Exception) {
                    host.setLastError("同步相机状态波动：${ex.message}", "usbTransfer")
                    return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                }
            }

            if (!wantLive) {
                if (currentFps > 0 || streamedAnyFrame) {
                    currentFps = 0
                    streamedAnyFrame = false
                    host.clearLiveFrame()
                }
                Thread.sleep(35)
                continue
            }

            try {
                val lv = transport.commandGetData(
                    PtpConstants.OP_GET_OBJECT,
                    intArrayOf(PtpConstants.HANDLE_SONY_LIVE_VIEW),
                    timeoutMs = 1500,
                )
                when (lv.responseCode) {
                    PtpConstants.RC_OK -> {
                        consecutiveIoErrors = 0
                        invalidLvCount = 0
                        val jpeg = extractSonyLiveViewJpeg(lv.data)
                        if (jpeg != null) {
                            streamedAnyFrame = true
                            fpsWindowFrames += 1
                            val elapsed = System.currentTimeMillis() - fpsWindowStart
                            if (elapsed >= 1000L) {
                                currentFps = ((fpsWindowFrames * 1000L) / elapsed).toInt()
                                fpsWindowFrames = 0
                                fpsWindowStart = System.currentTimeMillis()
                            }
                            host.publishLiveFrame(jpeg, currentFps)
                            host.updateHint("已连接 $displayName（拍照自动导原片）", "usbReady")
                        }
                    }
                    PtpConstants.RC_ACCESS_DENIED, PtpConstants.RC_DEVICE_BUSY -> {
                        consecutiveIoErrors = 0
                        checkCaptureNow = true
                        fastCapturePollUntilMs = System.currentTimeMillis() + 5000L
                        Thread.sleep(25)
                    }
                    PtpConstants.RC_INVALID_OBJECT_HANDLE -> {
                        consecutiveIoErrors = 0
                        invalidLvCount += 1
                        if (invalidLvCount == 3 && !streamedAnyFrame) {
                            try {
                                transport.commandGetData(
                                    PtpConstants.OP_GET_OBJECT_INFO,
                                    intArrayOf(PtpConstants.HANDLE_SONY_LIVE_VIEW),
                                    timeoutMs = 1200,
                                )
                            } catch (_: Exception) {
                            }
                        }
                        if (invalidLvCount >= 12 && !streamedAnyFrame) {
                            host.updateHint("相机暂未输出实时取景，请退出相机菜单或确认处于拍照档（按快门仍可自动传原片）。", "shutterFailed")
                        }
                        Thread.sleep(45)
                    }
                    else -> {
                        consecutiveIoErrors += 1
                        if (consecutiveIoErrors >= 10) {
                            host.setLastError("实时取景响应异常（0x${lv.responseCode.toString(16)}）", "liveUnavailable")
                            return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                        }
                        Thread.sleep(30)
                    }
                }
            } catch (_: InterruptedException) {
                return SessionOutcome.STOPPED
            } catch (ex: Exception) {
                consecutiveIoErrors += 1
                if (!host.isRunning()) return SessionOutcome.STOPPED
                host.setLastError("USB 传输波动：${ex.message ?: "正在自动恢复"}", "usbTransfer")
                if (consecutiveIoErrors >= 2) {
                    return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                }
                Thread.sleep(40)
            }
        }
        return SessionOutcome.STOPPED
    }

    private fun drainStalePreConnectCapture(transport: PtpTransport, negotiatedProtocol: Int) {
        for (i in 0 until 4) {
            val props = transport.commandGetData(
                PtpConstants.OP_SONY_SDIO_GET_ALL_EXT_PROP_INFO,
                IntArray(0),
                timeoutMs = 1500,
            )
            if (props.responseCode != PtpConstants.RC_OK) break
            val inMem = findSonyUint16Prop(props.data, PtpConstants.PROP_SONY_OBJECT_IN_MEMORY, negotiatedProtocol) ?: break
            if (inMem >= 0x8000) {
                val oi = transport.commandGetData(
                    PtpConstants.OP_GET_OBJECT_INFO,
                    intArrayOf(PtpConstants.HANDLE_SONY_CAPTURED_IMAGE),
                    timeoutMs = 1500,
                )
                if (oi.responseCode == PtpConstants.RC_OK) {
                    transport.commandGetDataToStream(
                        PtpConstants.OP_GET_OBJECT,
                        intArrayOf(PtpConstants.HANDLE_SONY_CAPTURED_IMAGE),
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
            transport.commandSendData(
                PtpConstants.OP_SONY_SDIO_CONTROL_DEVICE,
                intArrayOf(PtpConstants.CTRL_SONY_SHUTTER_HALF),
                press,
                timeoutMs = 1500,
            )
            halfPressed = true
            Thread.sleep(180)
            transport.commandSendData(
                PtpConstants.OP_SONY_SDIO_CONTROL_DEVICE,
                intArrayOf(PtpConstants.CTRL_SONY_SHUTTER_FULL),
                press,
                timeoutMs = 1500,
            )
            fullPressed = true
            Thread.sleep(150)
        } finally {
            if (fullPressed) {
                try {
                    transport.commandSendData(
                        PtpConstants.OP_SONY_SDIO_CONTROL_DEVICE,
                        intArrayOf(PtpConstants.CTRL_SONY_SHUTTER_FULL),
                        release,
                        timeoutMs = 1500,
                    )
                } catch (_: Exception) {
                }
            }
            if (halfPressed) {
                try {
                    transport.commandSendData(
                        PtpConstants.OP_SONY_SDIO_CONTROL_DEVICE,
                        intArrayOf(PtpConstants.CTRL_SONY_SHUTTER_HALF),
                        release,
                        timeoutMs = 1500,
                    )
                } catch (_: Exception) {
                }
            }
        }
    }

    private data class SonyPollResult(val pulledCount: Int, val liveViewStatus: Int?)

    private fun pollAndPullSonyCapturedImages(
        transport: PtpTransport,
        host: CameraAdapterHost,
        negotiatedProtocol: Int,
        probeEvenIfUnknown: Boolean,
    ): SonyPollResult {
        var pulled = 0
        var lastLvStatus: Int? = null
        for (round in 0 until 6) {
            if (!host.isRunning()) break
            val propRes = transport.commandGetData(
                PtpConstants.OP_SONY_SDIO_GET_ALL_EXT_PROP_INFO,
                IntArray(0),
                timeoutMs = 1500,
            )
            val objInMem = if (propRes.responseCode == PtpConstants.RC_OK) {
                if (round == 0) {
                    lastLvStatus = findSonyUint16Prop(propRes.data, PtpConstants.PROP_SONY_LIVE_VIEW_STATUS, negotiatedProtocol)
                }
                findSonyUint16Prop(propRes.data, PtpConstants.PROP_SONY_OBJECT_IN_MEMORY, negotiatedProtocol)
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
                PtpConstants.OP_GET_OBJECT_INFO,
                intArrayOf(PtpConstants.HANDLE_SONY_CAPTURED_IMAGE),
                timeoutMs = 2000,
            )
            if (infoRes.responseCode != PtpConstants.RC_OK || infoRes.data.size < 52) break
            val objectFormat = PtpBinary.readU16Le(infoRes.data, 4)
            if (objectFormat == 0) break

            val rawName = PtpBinary.readPtpStringAt(infoRes.data, 52).trim()
            val classified = host.classifyObject(objectFormat, rawName, fallbackPrefix = "SONY")

            if (!host.shouldKeepByFilter(classified.isRaw)) {
                val drainRc = transport.commandGetDataToStream(
                    PtpConstants.OP_GET_OBJECT,
                    intArrayOf(PtpConstants.HANDLE_SONY_CAPTURED_IMAGE),
                    NullOutputStream(),
                    timeoutMs = 25000,
                )
                if (drainRc != PtpConstants.RC_OK) break
                continue
            }

            val captureId = UUID.randomUUID().toString().replace("-", "").take(16)
            val targetFile = host.allocateCaptureFile(captureId, classified.safeName)
            val rc = FileOutputStream(targetFile).use { fos ->
                transport.commandGetDataToStream(
                    PtpConstants.OP_GET_OBJECT,
                    intArrayOf(PtpConstants.HANDLE_SONY_CAPTURED_IMAGE),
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
                pulled += 1
            } else {
                targetFile.delete()
                break
            }
        }
        return SonyPollResult(pulledCount = pulled, liveViewStatus = lastLvStatus)
    }

    companion object {
        fun extractSonyLiveViewJpeg(data: ByteArray): ByteArray? {
            if (data.size < 16) return null
            val headerOffset = PtpBinary.readU32Le(data, 0)
            val jpegSize = PtpBinary.readU32Le(data, 4)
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
            return PtpBinary.extractEmbeddedJpeg(data, maxHeaderScan = 1024)
        }

        fun findSonyUint16Prop(
            data: ByteArray,
            targetPropCode: Int,
            protocolVersion: Int,
        ): Int? {
            val sequential = walkSonyUint16Prop(
                data,
                targetPropCode,
                isProtocol3 = protocolVersion == PtpConstants.SONY_PROTOCOL_3_00,
            )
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
                val propCode = PtpBinary.readU16Le(data, off)
                val dataType = PtpBinary.readU16Le(data, off + 2)
                off += 6

                val defNext = PtpBinary.skipPtpValue(data, off, dataType) ?: break
                off = defNext
                if (dataType == 0xFFFF && off == data.size) break

                val curStart = off
                val curNext = PtpBinary.skipPtpValue(data, off, dataType) ?: break
                if (propCode == targetPropCode && dataType == 0x0004 && curStart + 2 <= data.size) {
                    return PtpBinary.readU16Le(data, curStart)
                }
                off = curNext

                if (off >= data.size) break
                val formFlag = data[off].toInt() and 0xFF
                off += 1

                when (formFlag) {
                    0 -> {}
                    1 -> {
                        off = PtpBinary.skipPtpValue(data, off, dataType) ?: break
                        off = PtpBinary.skipPtpValue(data, off, dataType) ?: break
                        off = PtpBinary.skipPtpValue(data, off, dataType) ?: break
                    }
                    2 -> {
                        if (off + 2 > data.size) break
                        val n1 = PtpBinary.readU16Le(data, off)
                        off += 2
                        var ok = true
                        for (i in 0 until n1) {
                            val next = PtpBinary.skipPtpValue(data, off, dataType)
                            if (next == null) {
                                ok = false
                                break
                            }
                            off = next
                        }
                        if (!ok) break
                        if (isProtocol3) {
                            if (off + 2 > data.size) break
                            val n2 = PtpBinary.readU16Le(data, off)
                            off += 2
                            for (i in 0 until n2) {
                                val next = PtpBinary.skipPtpValue(data, off, dataType)
                                if (next == null) {
                                    ok = false
                                    break
                                }
                                off = next
                            }
                            if (!ok) break
                        } else if (off + 2 <= data.size) {
                            val peek = PtpBinary.readU16Le(data, off)
                            if (peek < 0x0200) {
                                off += 2
                                for (i in 0 until peek) {
                                    val next = PtpBinary.skipPtpValue(data, off, dataType)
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
                    val defVal = PtpBinary.readU16Le(data, i + 6)
                    val curVal = PtpBinary.readU16Le(data, i + 8)
                    val formFlag = data[i + 10].toInt() and 0xFF
                    if (targetPropCode == PtpConstants.PROP_SONY_OBJECT_IN_MEMORY) {
                        if (defVal == 0 && formFlag == 0 && (curVal == 0 || curVal >= 0x8000)) return curVal
                    } else if (targetPropCode == PtpConstants.PROP_SONY_LIVE_VIEW_STATUS) {
                        if (defVal in 0..1 && curVal in 0..1 && (formFlag == 0 || formFlag == 2)) return curVal
                    } else if (formFlag in 0..2) {
                        return curVal
                    }
                }
                i += 1
            }
            return null
        }
    }
}
