package dev.portraitcraft.mobile

/**
 * Nikon Z / D-SLR MTP Vendor Adapter (Z8/Z9/Z6 II/Z6 III/Z7 II/Zf/Z5/D850):
 * - Polls lightweight Nikon_GetEvent(0x90C7) + USB Interrupt pipe instead of scanning thousands of SD files
 * - Handles both 0x4002 ObjectAdded (card) and 0xC101 ObjectAddedInSDRAM (memory buffer)
 * - On-demand Live View via StartLiveView(0x9201) -> DeviceReady(0x90C8) -> GetLiveViewImage(0x9203)
 *   using universal JPEG SOI..EOI slicing across 128B/384B/512B Nikon headers -> EndLiveView(0x9202)
 * - Remote shutter via InitiateCaptureRecInMedia(0x9207) preserving card backup, with 0x100E fallback.
 */
class NikonMtpAdapter : CameraSessionAdapter {
    override val brandKey: String = "nikon"
    override val protocolMode: String = "nikon_mtp"

    data class NikonEventEntry(
        val eventCode: Int,
        val param: Int,
    )

    override fun matches(vendorId: Int, deviceInfo: ParsedDeviceInfo): Boolean {
        val isNikon = vendorId == PtpConstants.VENDOR_NIKON ||
            deviceInfo.manufacturer.contains("nikon", ignoreCase = true)
        if (!isNikon) return false
        return deviceInfo.operations.contains(PtpConstants.OP_NIKON_GET_EVENT) ||
            deviceInfo.operations.contains(PtpConstants.OP_NIKON_START_LIVE_VIEW)
    }

    override fun runSession(
        transport: PtpTransport,
        deviceInfo: ParsedDeviceInfo,
        host: CameraAdapterHost,
    ): SessionOutcome {
        val ops = deviceInfo.operations
        val supportsGetEvent = ops.contains(PtpConstants.OP_NIKON_GET_EVENT)
        val supportsDeviceReady = ops.contains(PtpConstants.OP_NIKON_DEVICE_READY)
        val supportsLiveView = ops.contains(PtpConstants.OP_NIKON_START_LIVE_VIEW) &&
            ops.contains(PtpConstants.OP_NIKON_GET_LIVE_VIEW_IMG)
        val supportsRecInMedia = ops.contains(PtpConstants.OP_NIKON_INITIATE_CAPTURE_REC_IN_MEDIA)
        val supportsRemoteShutter = supportsRecInMedia || ops.contains(PtpConstants.OP_INITIATE_CAPTURE)

        // Drain any pre-connect queued Nikon events without importing historical photos.
        if (supportsGetEvent) {
            for (i in 0 until 3) {
                val res = transport.commandGetData(PtpConstants.OP_NIKON_GET_EVENT, IntArray(0), timeoutMs = 1200)
                if (res.responseCode != PtpConstants.RC_OK || parseNikonEvents(res.data).isEmpty()) break
            }
        }

        val displayName = host.deviceModel.ifEmpty { "Nikon 相机" }
        host.recordDiagnostic("nikon_mtp_connected getEvent=$supportsGetEvent liveView=$supportsLiveView shutter=$supportsRemoteShutter")
        host.updateSessionActive(
            brand = brandKey,
            protocolMode = protocolMode,
            supportsLiveView = supportsLiveView,
            supportsRemoteShutter = supportsRemoteShutter,
            hintMessage = "已连接 $displayName（尼康事件驱动边拍边传已就绪）",
            menuSetupTip = PtpConstants.menuSetupTipForBrand("nikon"),
        )
        host.markStable()

        val seenHandles = HashSet<Int>(256)
        val pendingRetryHandles = LinkedHashMap<Int, Boolean>() // handle -> isSdram
        val handleRetryCounts = HashMap<Int, Int>()
        var lvActive = false
        var lastEventPollMs = 0L
        var fastPollUntilMs = 0L
        var fpsWindowStart = System.currentTimeMillis()
        var fpsWindowFrames = 0
        var currentFps = 0
        var consecutiveErrors = 0

        try {
            while (host.isRunning()) {
                val now = System.currentTimeMillis()
                val wantLive = supportsLiveView && host.isLiveViewEnabled()

                // 1. Remote shutter
                if (host.consumeShutterRequest()) {
                    try {
                        var rc = if (supportsRecInMedia) {
                            // [0xFFFFFFFF (no AF override), 0x0000 (record to camera card & emit ObjectAdded)]
                            transport.commandNoData(
                                PtpConstants.OP_NIKON_INITIATE_CAPTURE_REC_IN_MEDIA,
                                intArrayOf(-1, 0),
                                timeoutMs = 3000,
                            )
                        } else if (ops.contains(PtpConstants.OP_INITIATE_CAPTURE)) {
                            transport.commandNoData(PtpConstants.OP_INITIATE_CAPTURE, intArrayOf(0, 0), timeoutMs = 3000)
                        } else {
                            PtpConstants.RC_OPERATION_NOT_SUPPORTED
                        }
                        if (supportsRecInMedia && rc == PtpConstants.RC_INVALID_PARAMETER) {
                            rc = transport.commandNoData(
                                PtpConstants.OP_NIKON_INITIATE_CAPTURE_REC_IN_MEDIA,
                                intArrayOf(0, 0),
                                timeoutMs = 3000,
                            )
                        }
                        if (supportsRecInMedia && rc != PtpConstants.RC_OK && rc != PtpConstants.RC_DEVICE_BUSY && ops.contains(PtpConstants.OP_INITIATE_CAPTURE)) {
                            rc = transport.commandNoData(PtpConstants.OP_INITIATE_CAPTURE, intArrayOf(0, 0), timeoutMs = 3000)
                        }
                        if (rc != PtpConstants.RC_OK && rc != PtpConstants.RC_DEVICE_BUSY) {
                            host.setLastError("尼康遥控快门被拒（0x${rc.toString(16)}），可直接按机身快门拍摄。", "shutterFailed")
                        } else {
                            fastPollUntilMs = System.currentTimeMillis() + 7000L
                            if (supportsDeviceReady) waitNikonDeviceReady(transport, host, maxWaitMs = 1500)
                        }
                    } catch (ex: Exception) {
                        host.setLastError("尼康遥控快门失败：${ex.message}", "shutterFailed")
                    }
                }

                // 2. Toggle Live View on demand
                if (wantLive && !lvActive) {
                    val rc = transport.commandNoData(PtpConstants.OP_NIKON_START_LIVE_VIEW, IntArray(0), timeoutMs = 2500)
                    if (rc == PtpConstants.RC_OK) {
                        if (supportsDeviceReady) waitNikonDeviceReady(transport, host, maxWaitMs = 1500)
                        lvActive = true
                    }
                } else if (!wantLive && lvActive) {
                    if (ops.contains(PtpConstants.OP_NIKON_END_LIVE_VIEW)) {
                        try {
                            transport.commandNoData(PtpConstants.OP_NIKON_END_LIVE_VIEW, IntArray(0), timeoutMs = 1500)
                        } catch (_: Exception) {
                        }
                    }
                    lvActive = false
                    currentFps = 0
                    host.clearLiveFrame()
                }

                // 3. Collect newly added object handles from Nikon_GetEvent(0x90C7) + Interrupt pipe
                val pollIntervalMs = when {
                    now < fastPollUntilMs || pendingRetryHandles.isNotEmpty() -> 110L
                    !lvActive -> 180L
                    else -> 280L
                }
                if (now - lastEventPollMs >= pollIntervalMs) {
                    lastEventPollMs = now
                    try {
                        if (supportsGetEvent) {
                            val evRes = transport.commandGetData(PtpConstants.OP_NIKON_GET_EVENT, IntArray(0), timeoutMs = 2000)
                            if (evRes.responseCode == PtpConstants.RC_OK) {
                                consecutiveErrors = 0
                                for (ev in parseNikonEvents(evRes.data)) {
                                    when (ev.eventCode) {
                                        PtpConstants.EV_OBJECT_ADDED -> {
                                            if (ev.param != 0 && !seenHandles.contains(ev.param)) {
                                                pendingRetryHandles[ev.param] = false
                                            }
                                        }
                                        PtpConstants.EV_NIKON_OBJECT_ADDED_IN_SDRAM -> {
                                            val sdramHandle = if (ev.param != 0) ev.param else PtpConstants.HANDLE_NIKON_SDRAM_DEFAULT
                                            if (!seenHandles.contains(sdramHandle) || sdramHandle == PtpConstants.HANDLE_NIKON_SDRAM_DEFAULT) {
                                                pendingRetryHandles[sdramHandle] = true
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Opportunistically drain USB Interrupt pipe as well (zero cost when idle).
                        val intEv = transport.pollInterruptEvent(timeoutMs = 12)
                        if (intEv != null) {
                            val rawH = if (intEv.params.isNotEmpty()) intEv.params[0] else 0
                            if (intEv.eventCode == PtpConstants.EV_OBJECT_ADDED && rawH != 0 && !seenHandles.contains(rawH)) {
                                pendingRetryHandles[rawH] = false
                            } else if (intEv.eventCode == PtpConstants.EV_NIKON_OBJECT_ADDED_IN_SDRAM) {
                                val sdramHandle = if (rawH != 0) rawH else PtpConstants.HANDLE_NIKON_SDRAM_DEFAULT
                                pendingRetryHandles[sdramHandle] = true
                            }
                        }

                        // Pull pending newly captured objects (bounded retries prevent permanent stall)
                        val iter = pendingRetryHandles.entries.iterator()
                        while (iter.hasNext() && host.isRunning()) {
                            val (handle, isSdram) = iter.next()
                            val done = PtpObjectHelpers.pullStandardObjectHandle(
                                transport = transport,
                                host = host,
                                handle = handle,
                                fallbackPrefix = "NIKON",
                                drainWhenFiltered = isSdram,
                            )
                            if (done) {
                                if (handle != PtpConstants.HANDLE_NIKON_SDRAM_DEFAULT) {
                                    seenHandles.add(handle)
                                }
                                handleRetryCounts.remove(handle)
                                iter.remove()
                                fastPollUntilMs = System.currentTimeMillis() + 3000L
                            } else {
                                val retries = (handleRetryCounts[handle] ?: 0) + 1
                                if (retries >= 8) {
                                    host.recordDiagnostic("nikon_skip_stuck_handle 0x${handle.toString(16)}")
                                    handleRetryCounts.remove(handle)
                                    iter.remove()
                                } else {
                                    handleRetryCounts[handle] = retries
                                }
                            }
                        }
                    } catch (_: InterruptedException) {
                        return SessionOutcome.STOPPED
                    } catch (ex: Exception) {
                        consecutiveErrors += 1
                        if (!host.isRunning()) return SessionOutcome.STOPPED
                        host.setLastError("尼康事件通信波动：${ex.message}", "usbTransfer")
                        if (consecutiveErrors >= 3) {
                            return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                        }
                    }
                }

                if (!lvActive) {
                    Thread.sleep(35)
                    continue
                }

                // 4. Pull Nikon Live View JPEG
                try {
                    val lv = transport.commandGetData(PtpConstants.OP_NIKON_GET_LIVE_VIEW_IMG, IntArray(0), timeoutMs = 1500)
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
                        PtpConstants.RC_DEVICE_BUSY -> {
                            fastPollUntilMs = System.currentTimeMillis() + 4000L
                            Thread.sleep(30)
                        }
                        PtpConstants.RC_NIKON_NOT_IN_LIVE_VIEW,
                        PtpConstants.RC_ACCESS_DENIED,
                        PtpConstants.RC_GENERAL_ERROR,
                        -> {
                            // Some Nikon Z/D bodies exit Live View after shutter release; reset so next tick restarts it.
                            lvActive = false
                            Thread.sleep(60)
                        }
                        else -> Thread.sleep(45)
                    }
                } catch (_: InterruptedException) {
                    return SessionOutcome.STOPPED
                } catch (ex: Exception) {
                    consecutiveErrors += 1
                    if (!host.isRunning()) return SessionOutcome.STOPPED
                    if (consecutiveErrors >= 3) {
                        host.setLastError("尼康实时取景波动：${ex.message}", "liveUnavailable")
                        return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                    }
                    Thread.sleep(40)
                }
            }
            return SessionOutcome.STOPPED
        } finally {
            if (lvActive && ops.contains(PtpConstants.OP_NIKON_END_LIVE_VIEW)) {
                try {
                    transport.commandNoData(PtpConstants.OP_NIKON_END_LIVE_VIEW, IntArray(0), timeoutMs = 500)
                } catch (_: Exception) {
                }
            }
        }
    }

    private fun waitNikonDeviceReady(transport: PtpTransport, host: CameraAdapterHost, maxWaitMs: Long) {
        val deadline = System.currentTimeMillis() + maxWaitMs
        while (host.isRunning() && System.currentTimeMillis() < deadline) {
            val rc = try {
                transport.commandNoData(PtpConstants.OP_NIKON_DEVICE_READY, IntArray(0), timeoutMs = 600)
            } catch (_: Exception) {
                break
            }
            if (rc == PtpConstants.RC_OK) return
            if (rc != PtpConstants.RC_DEVICE_BUSY) return
            Thread.sleep(50)
        }
    }

    companion object {
        /**
         * Parse Nikon_GetEvent (0x90C7) payload: [u16 count] followed by `count` records of
         * [u16 eventCode][u32 param].
         */
        fun parseNikonEvents(data: ByteArray): List<NikonEventEntry> {
            if (data.size < 2) return emptyList()
            val count = PtpBinary.readU16Le(data, 0)
            if (count <= 0) return emptyList()
            val maxEntries = minOf(count, (data.size - 2) / 6)
            val out = ArrayList<NikonEventEntry>(maxEntries)
            var off = 2
            for (i in 0 until maxEntries) {
                val code = PtpBinary.readU16Le(data, off)
                val param = PtpBinary.readU32Le(data, off + 2)
                out.add(NikonEventEntry(eventCode = code, param = param))
                off += 6
            }
            return out
        }
    }
}
