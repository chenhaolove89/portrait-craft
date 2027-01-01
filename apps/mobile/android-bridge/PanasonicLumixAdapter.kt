package dev.portraitcraft.mobile

/**
 * Panasonic Lumix USB Tether Adapter (S5 II / S5 IIX / S1 / GH6 / GH7 / G9 II):
 * - Works when camera USB Mode is set to `PC (Tether)`
 * - Combines Panasonic vendor event polling (0x9101), USB Interrupt IN ObjectAdded (0x4002), and
 *   incremental storage handle monitoring to auto-transfer .RW2 RAW & .JPG files without blocking burst shooting
 * - Enables remote shutter & Live View dynamically only when advertised in DeviceInfo.operations.
 */
class PanasonicLumixAdapter : CameraSessionAdapter {
    override val brandKey: String = "panasonic"
    override val protocolMode: String = "panasonic_tether"

    override fun matches(vendorId: Int, deviceInfo: ParsedDeviceInfo): Boolean {
        val isLumix = vendorId == PtpConstants.VENDOR_PANASONIC ||
            deviceInfo.manufacturer.contains("panasonic", ignoreCase = true) ||
            deviceInfo.model.contains("lumix", ignoreCase = true) ||
            deviceInfo.model.contains("dc-s", ignoreCase = true) ||
            deviceInfo.model.contains("dc-gh", ignoreCase = true)
        if (!isLumix) return false
        return deviceInfo.operations.contains(PtpConstants.OP_PANASONIC_GET_EVENT) ||
            deviceInfo.operations.contains(PtpConstants.OP_GET_OBJECT_HANDLES)
    }

    override fun runSession(
        transport: PtpTransport,
        deviceInfo: ParsedDeviceInfo,
        host: CameraAdapterHost,
    ): SessionOutcome {
        val ops = deviceInfo.operations
        val supportsVendorEvent = ops.contains(PtpConstants.OP_PANASONIC_GET_EVENT)
        val supportsLiveView = ops.contains(PtpConstants.OP_PANASONIC_GET_LIVE_VIEW)
        val supportsVendorShutter = ops.contains(PtpConstants.OP_PANASONIC_TRIGGER_SHUTTER)
        val supportsRemoteShutter = supportsVendorShutter || ops.contains(PtpConstants.OP_INITIATE_CAPTURE)
        val hasStorageBrowse = ops.contains(PtpConstants.OP_GET_STORAGE_IDS) &&
            ops.contains(PtpConstants.OP_GET_OBJECT_HANDLES)

        val seenHandles = HashSet<Int>(512)
        if (hasStorageBrowse) {
            seenHandles.addAll(PtpObjectHelpers.enumerateStorageObjectHandles(transport) { host.isRunning() })
        }

        val displayName = host.deviceModel.ifEmpty { "Panasonic Lumix" }
        host.recordDiagnostic("panasonic_connected vendorEv=$supportsVendorEvent liveView=$supportsLiveView shutter=$supportsRemoteShutter")
        host.updateSessionActive(
            brand = brandKey,
            protocolMode = protocolMode,
            supportsLiveView = supportsLiveView,
            supportsRemoteShutter = supportsRemoteShutter,
            hintMessage = "已连接 $displayName（松下 PC Tether 有线边拍边传已就绪）",
            menuSetupTip = PtpConstants.menuSetupTipForBrand("panasonic"),
        )
        host.markStable()

        val pendingHandles = LinkedHashSet<Int>()
        val handleRetries = HashMap<Int, Int>()
        var lastEventPollMs = 0L
        var lastSweepMs = System.currentTimeMillis()
        var fpsWindowStart = System.currentTimeMillis()
        var fpsWindowFrames = 0
        var currentFps = 0
        var consecutiveErrors = 0

        while (host.isRunning()) {
            val now = System.currentTimeMillis()

            if (host.consumeShutterRequest()) {
                try {
                    val rc = when {
                        supportsVendorShutter -> transport.commandNoData(
                            PtpConstants.OP_PANASONIC_TRIGGER_SHUTTER,
                            intArrayOf(1),
                            timeoutMs = 3000,
                        )
                        ops.contains(PtpConstants.OP_INITIATE_CAPTURE) -> transport.commandNoData(
                            PtpConstants.OP_INITIATE_CAPTURE,
                            intArrayOf(0, 0),
                            timeoutMs = 3000,
                        )
                        else -> PtpConstants.RC_OPERATION_NOT_SUPPORTED
                    }
                    if (rc != PtpConstants.RC_OK && rc != PtpConstants.RC_DEVICE_BUSY) {
                        host.setLastError("松下远程快门被拒（0x${rc.toString(16)}），请按相机机身快门拍摄。", "shutterFailed")
                    }
                } catch (ex: Exception) {
                    host.setLastError("松下遥控快门失败：${ex.message}", "shutterFailed")
                }
            }

            if (now - lastEventPollMs >= 160L) {
                lastEventPollMs = now
                try {
                    // 1. USB Interrupt IN pipe (ISO 15740 0x4002 ObjectAdded)
                    val intEv = transport.pollInterruptEvent(timeoutMs = 15)
                    if (intEv != null && intEv.eventCode == PtpConstants.EV_OBJECT_ADDED && intEv.params.isNotEmpty()) {
                        val h = intEv.params[0]
                        if (h != 0 && !seenHandles.contains(h)) pendingHandles.add(h)
                    }

                    // 2. Panasonic vendor event polling (0x9101)
                    if (supportsVendorEvent) {
                        val evRes = transport.commandGetData(PtpConstants.OP_PANASONIC_GET_EVENT, IntArray(0), timeoutMs = 1500)
                        if (evRes.responseCode == PtpConstants.RC_OK) {
                            consecutiveErrors = 0
                            for (h in parsePanasonicAddedHandles(evRes.data)) {
                                if (h != 0 && !seenHandles.contains(h)) pendingHandles.add(h)
                            }
                        }
                    }

                    // 3. Low-frequency incremental fallback sweep (every 750ms) when Interrupt is absent
                    if (hasStorageBrowse && (!transport.supportsInterruptEvents || now - lastSweepMs >= 1200L)) {
                        if (now - lastSweepMs >= 650L) {
                            lastSweepMs = now
                            val handles = PtpObjectHelpers.enumerateStorageObjectHandles(transport) { host.isRunning() }
                            consecutiveErrors = 0
                            for (h in handles) {
                                if (h != 0 && !seenHandles.contains(h)) pendingHandles.add(h)
                            }
                        }
                    }

                    val iter = pendingHandles.iterator()
                    while (iter.hasNext() && host.isRunning()) {
                        val handle = iter.next()
                        val done = PtpObjectHelpers.pullStandardObjectHandle(
                            transport = transport,
                            host = host,
                            handle = handle,
                            fallbackPrefix = "LUMIX",
                        )
                        if (done) {
                            seenHandles.add(handle)
                            handleRetries.remove(handle)
                            iter.remove()
                        } else {
                            val tries = (handleRetries[handle] ?: 0) + 1
                            if (tries >= 8) {
                                host.recordDiagnostic("lumix_skip_stuck_handle 0x${handle.toString(16)}")
                                handleRetries.remove(handle)
                                iter.remove()
                            } else {
                                handleRetries[handle] = tries
                            }
                        }
                    }
                } catch (_: InterruptedException) {
                    return SessionOutcome.STOPPED
                } catch (ex: Exception) {
                    consecutiveErrors += 1
                    if (!host.isRunning()) return SessionOutcome.STOPPED
                    host.setLastError("松下 USB 通信波动：${ex.message}", "usbTransfer")
                    if (consecutiveErrors >= 3) return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                }
            }

            if (supportsLiveView && host.isLiveViewEnabled()) {
                try {
                    val lv = transport.commandGetData(PtpConstants.OP_PANASONIC_GET_LIVE_VIEW, IntArray(0), timeoutMs = 1500)
                    if (lv.responseCode == PtpConstants.RC_OK) {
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
                    } else {
                        Thread.sleep(35)
                    }
                } catch (_: InterruptedException) {
                    return SessionOutcome.STOPPED
                } catch (_: Exception) {
                    Thread.sleep(45)
                }
            } else {
                if (currentFps > 0) {
                    currentFps = 0
                    host.clearLiveFrame()
                }
                Thread.sleep(40)
            }
        }
        return SessionOutcome.STOPPED
    }

    companion object {
        /**
         * Extract newly created object handles from Panasonic 0x9101 event records.
         * Supports standard 6-byte ([u16 count] + N*[u16 code][u32 param]) and 8-byte ([u32 code][u32 param]) encodings.
         */
        fun parsePanasonicAddedHandles(data: ByteArray): List<Int> {
            val out = ArrayList<Int>()
            if (data.size < 6) return out
            // Try 6-byte [u16 count] + N*[u16 code][u32 handle]
            val count16 = PtpBinary.readU16Le(data, 0)
            if (count16 in 1..64 && 2 + count16 * 6 == data.size) {
                var off = 2
                for (i in 0 until count16) {
                    val code = PtpBinary.readU16Le(data, off)
                    val param = PtpBinary.readU32Le(data, off + 2)
                    if (code == PtpConstants.EV_OBJECT_ADDED && param != 0) out.add(param)
                    off += 6
                }
                return out
            }
            // Fallback: scan 8-byte [u32 eventCode][u32 param] pairs
            var off = 0
            while (off + 8 <= data.size) {
                val code = PtpBinary.readU32Le(data, off)
                val param = PtpBinary.readU32Le(data, off + 4)
                if (code == PtpConstants.EV_OBJECT_ADDED && param != 0) out.add(param)
                off += 8
            }
            return out
        }
    }
}
