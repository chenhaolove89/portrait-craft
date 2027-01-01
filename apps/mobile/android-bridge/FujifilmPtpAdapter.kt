package dev.portraitcraft.mobile

/**
 * Fujifilm X / GFX USB Tether Adapter (X-T3/T4/T5, X-H2/H2S, X-S20, GFX100S/II):
 * - Detects Fujifilm USB Tether mode via vendor ID + Fuji properties (0xD212/0xD222) or Fuji opcodes (0x900C)
 * - Combines Fuji private event/property polling, USB Interrupt ObjectAdded(0x4002), and incremental handle
 *   discovery so both older X-T3/T4 and newer X-T5/X-H2/GFX100 II firmwares stream RAF & film-sim JPEG smoothly
 * - Drains filtered-out RAF handles when in SDRAM so "JPEG only" film-simulation preview stays instant
 * - Only advertises Live View / Remote Shutter when explicitly listed in DeviceInfo.operations.
 */
class FujifilmPtpAdapter : CameraSessionAdapter {
    override val brandKey: String = "fujifilm"
    override val protocolMode: String = "fujifilm_tether"

    override fun matches(vendorId: Int, deviceInfo: ParsedDeviceInfo): Boolean {
        val isFuji = vendorId == PtpConstants.VENDOR_FUJIFILM ||
            deviceInfo.manufacturer.contains("fuji", ignoreCase = true)
        if (!isFuji) return false
        return deviceInfo.operations.contains(PtpConstants.OP_FUJI_GET_EVENTS) ||
            deviceInfo.deviceProperties.contains(PtpConstants.PROP_FUJI_OBJECT_IN_MEMORY) ||
            deviceInfo.deviceProperties.contains(PtpConstants.PROP_FUJI_CAPTURE_READY) ||
            deviceInfo.operations.contains(PtpConstants.OP_GET_OBJECT_HANDLES)
    }

    override fun runSession(
        transport: PtpTransport,
        deviceInfo: ParsedDeviceInfo,
        host: CameraAdapterHost,
    ): SessionOutcome {
        val ops = deviceInfo.operations
        val props = deviceInfo.deviceProperties
        val hasTetherProps = ops.contains(PtpConstants.OP_FUJI_GET_EVENTS) ||
            props.contains(PtpConstants.PROP_FUJI_OBJECT_IN_MEMORY) ||
            props.contains(PtpConstants.PROP_FUJI_CAPTURE_READY) ||
            props.contains(PtpConstants.PROP_FUJI_PRIORITY_MODE)
        val hasStorageBrowse = ops.contains(PtpConstants.OP_GET_STORAGE_IDS) &&
            ops.contains(PtpConstants.OP_GET_OBJECT_HANDLES)

        if (!hasTetherProps && !hasStorageBrowse) {
            host.setNeedsMenu(
                hintMessage = "已识别到富士相机，当前未处于 USB 联机拍摄模式。请在机身菜单将 USB 模式切为【USB 联机拍摄自动/固定】后重连。",
                menuSetupTip = PtpConstants.menuSetupTipForBrand("fujifilm"),
            )
            return SessionOutcome.NEED_PC_REMOTE_MENU
        }

        // Preserve Camera Card + Host dual backup when image destination property is exposed.
        if (props.contains(PtpConstants.PROP_FUJI_IMAGE_DESTINATION) &&
            ops.contains(PtpConstants.OP_SET_DEVICE_PROP_VALUE)
        ) {
            try {
                // Value 0x0002 or 0x0003 typically maps to Card+PC on Fuji X/GFX bodies; ignore if rejected.
                transport.commandSendData(
                    PtpConstants.OP_SET_DEVICE_PROP_VALUE,
                    intArrayOf(PtpConstants.PROP_FUJI_IMAGE_DESTINATION),
                    byteArrayOf(0x03, 0x00),
                    timeoutMs = 1200,
                )
            } catch (_: Exception) {
            }
        }

        val supportsLiveView = ops.contains(PtpConstants.OP_FUJI_GET_LIVE_VIEW)
        val supportsRemoteShutter = ops.contains(PtpConstants.OP_INITIATE_CAPTURE)
        val seenHandles = HashSet<Int>(512)
        if (hasStorageBrowse) {
            seenHandles.addAll(PtpObjectHelpers.enumerateStorageObjectHandles(transport) { host.isRunning() })
        }

        val displayName = host.deviceModel.ifEmpty { "Fujifilm 相机" }
        host.recordDiagnostic("fujifilm_connected tetherProps=$hasTetherProps liveView=$supportsLiveView shutter=$supportsRemoteShutter")
        host.updateSessionActive(
            brand = brandKey,
            protocolMode = protocolMode,
            supportsLiveView = supportsLiveView,
            supportsRemoteShutter = supportsRemoteShutter,
            hintMessage = "已连接 $displayName（富士有线边拍边传已就绪，支持胶片直出 JPG / RAF 过滤）",
            menuSetupTip = PtpConstants.menuSetupTipForBrand("fujifilm"),
        )
        host.markStable()

        val pendingHandles = LinkedHashMap<Int, Boolean>() // handle -> isVirtualSdram
        val handleRetries = HashMap<Int, Int>()
        var lastStorageSweepMs = System.currentTimeMillis()
        var lastEventPollMs = 0L
        var fpsWindowStart = System.currentTimeMillis()
        var fpsWindowFrames = 0
        var currentFps = 0
        var consecutiveErrors = 0

        while (host.isRunning()) {
            val now = System.currentTimeMillis()

            if (host.consumeShutterRequest()) {
                if (supportsRemoteShutter) {
                    try {
                        val rc = transport.commandNoData(PtpConstants.OP_INITIATE_CAPTURE, intArrayOf(0, 0), timeoutMs = 3000)
                        if (rc != PtpConstants.RC_OK && rc != PtpConstants.RC_DEVICE_BUSY) {
                            host.setLastError("富士远程快门被拒（0x${rc.toString(16)}），请直接按相机机身快门拍摄。", "shutterFailed")
                        }
                    } catch (ex: Exception) {
                        host.setLastError("富士遥控快门失败：${ex.message}", "shutterFailed")
                    }
                } else {
                    host.setLastError("$displayName 当前固件仅支持机身快门拍摄（拍完会自动回传）。", "shutterFailed")
                }
            }

            if (now - lastEventPollMs >= 160L) {
                lastEventPollMs = now
                try {
                    // 1. USB Interrupt pipe (fastest, zero directory scan)
                    val intEv = transport.pollInterruptEvent(timeoutMs = 15)
                    if (intEv != null && intEv.eventCode == PtpConstants.EV_OBJECT_ADDED && intEv.params.isNotEmpty()) {
                        val h = intEv.params[0]
                        if (h != 0 && !seenHandles.contains(h)) {
                            pendingHandles[h] = hasTetherProps
                        }
                    }

                    // 2. Fujifilm vendor event queue (0x900C) if supported
                    if (ops.contains(PtpConstants.OP_FUJI_GET_EVENTS)) {
                        val evRes = transport.commandGetData(PtpConstants.OP_FUJI_GET_EVENTS, IntArray(0), timeoutMs = 1500)
                        if (evRes.responseCode == PtpConstants.RC_OK) {
                            consecutiveErrors = 0
                            for (h in parseFujiAddedHandles(evRes.data)) {
                                if (h != 0 && !seenHandles.contains(h)) {
                                    pendingHandles[h] = true
                                }
                            }
                        }
                    }

                    // 3. Fujifilm SDRAM ready properties (0xD222 CaptureReady / 0xD212 ObjectInMemory)
                    var forceHandleSweep = false
                    if (ops.contains(PtpConstants.OP_GET_DEVICE_PROP_VALUE)) {
                        for (readyProp in intArrayOf(
                            PtpConstants.PROP_FUJI_CAPTURE_READY,
                            PtpConstants.PROP_FUJI_OBJECT_IN_MEMORY,
                        )) {
                            if (!props.contains(readyProp)) continue
                            val pr = transport.commandGetData(
                                PtpConstants.OP_GET_DEVICE_PROP_VALUE,
                                intArrayOf(readyProp),
                                timeoutMs = 1200,
                            )
                            if (pr.responseCode == PtpConstants.RC_OK && pr.data.size >= 2) {
                                val readyCount = PtpBinary.readU16Le(pr.data, 0)
                                if (readyCount > 0) {
                                    forceHandleSweep = true
                                    break
                                }
                            }
                        }
                    }

                    // 4. Incremental storage sweep (triggered immediately on Fuji ready flag, or every 650ms fallback)
                    if ((hasStorageBrowse || forceHandleSweep) && (forceHandleSweep || now - lastStorageSweepMs >= 650L)) {
                        lastStorageSweepMs = now
                        val currentHandles = PtpObjectHelpers.enumerateStorageObjectHandles(transport) { host.isRunning() }
                        consecutiveErrors = 0
                        for (h in currentHandles) {
                            if (h != 0 && !seenHandles.contains(h)) {
                                pendingHandles[h] = hasTetherProps
                            }
                        }
                    }

                    // 5. Pull queued captures (bounded retries prevent permanent stall)
                    val iter = pendingHandles.entries.iterator()
                    while (iter.hasNext() && host.isRunning()) {
                        val (handle, isSdram) = iter.next()
                        val done = PtpObjectHelpers.pullStandardObjectHandle(
                            transport = transport,
                            host = host,
                            handle = handle,
                            fallbackPrefix = "FUJI",
                            drainWhenFiltered = isSdram,
                        )
                        if (done) {
                            seenHandles.add(handle)
                            handleRetries.remove(handle)
                            iter.remove()
                        } else {
                            val tries = (handleRetries[handle] ?: 0) + 1
                            if (tries >= 8) {
                                host.recordDiagnostic("fuji_skip_stuck_handle 0x${handle.toString(16)}")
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
                    host.setLastError("富士 USB 通信波动：${ex.message}", "usbTransfer")
                    if (consecutiveErrors >= 3) return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                }
            }

            if (supportsLiveView && host.isLiveViewEnabled()) {
                try {
                    val lv = transport.commandGetData(PtpConstants.OP_FUJI_GET_LIVE_VIEW, IntArray(0), timeoutMs = 1500)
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
         * Parse Fujifilm 0x900C event packet ([u16 count] + count * [u16 code][u32 param])
         * extracting newly captured object handles (0x4002 ObjectAdded or Fuji capture handle events).
         */
        fun parseFujiAddedHandles(data: ByteArray): List<Int> {
            if (data.size < 2) return emptyList()
            val count = PtpBinary.readU16Le(data, 0)
            if (count <= 0) return emptyList()
            val maxEntries = minOf(count, (data.size - 2) / 6)
            val handles = ArrayList<Int>(maxEntries)
            var off = 2
            for (i in 0 until maxEntries) {
                val code = PtpBinary.readU16Le(data, off)
                val param = PtpBinary.readU32Le(data, off + 2)
                if ((code == PtpConstants.EV_OBJECT_ADDED || code == 0xC001 || code == 0xC201) && param != 0) {
                    handles.add(param)
                }
                off += 6
            }
            return handles
        }
    }
}
