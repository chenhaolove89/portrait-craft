package dev.portraitcraft.mobile

/**
 * Enhanced ISO 15740 Generic PTP Adapter (Leica / OM System / Olympus / Ricoh / Hasselblad / Sigma):
 * - Prioritizes zero-overhead USB Interrupt IN pipe (`0x4002 ObjectAdded`) for instant photo capture
 * - Falls back to low-frequency incremental handle discovery (1.2s when Interrupt exists, 450ms otherwise)
 * - Snapshots pre-existing card handles on attach so historical SD archives are never re-imported.
 */
class GenericPtpAdapter : CameraSessionAdapter {
    override val brandKey: String = "generic"
    override val protocolMode: String = "generic_ptp"

    override fun matches(vendorId: Int, deviceInfo: ParsedDeviceInfo): Boolean {
        return deviceInfo.operations.contains(PtpConstants.OP_GET_STORAGE_IDS) &&
            deviceInfo.operations.contains(PtpConstants.OP_GET_OBJECT_HANDLES)
    }

    override fun runSession(
        transport: PtpTransport,
        deviceInfo: ParsedDeviceInfo,
        host: CameraAdapterHost,
    ): SessionOutcome {
        val brand = PtpConstants.brandNameForVendor(0, deviceInfo.manufacturer)
        val knownHandles = HashSet<Int>(512)
        knownHandles.addAll(PtpObjectHelpers.enumerateStorageObjectHandles(transport) { host.isRunning() })

        val supportsCapture = deviceInfo.operations.contains(PtpConstants.OP_INITIATE_CAPTURE)
        val displayName = host.deviceModel.ifEmpty { "PTP 相机" }
        val modeNote = if (transport.supportsInterruptEvents) "中断事件优先" else "增量监测"
        host.recordDiagnostic("generic_ptp_connected interrupt=${transport.supportsInterruptEvents} capture=$supportsCapture")
        host.updateSessionActive(
            brand = brand,
            protocolMode = protocolMode,
            supportsLiveView = false,
            supportsRemoteShutter = supportsCapture,
            hintMessage = "已连接 $displayName（通用 PTP $modeNote · 按机身快门自动导图）",
            menuSetupTip = PtpConstants.menuSetupTipForBrand(brand),
        )
        host.markStable()

        val pendingHandles = LinkedHashSet<Int>()
        val handleRetries = HashMap<Int, Int>()
        var lastSweepMs = System.currentTimeMillis()
        var consecutiveErrors = 0
        val sweepIntervalMs = if (transport.supportsInterruptEvents) 1200L else 450L

        while (host.isRunning()) {
            if (host.consumeShutterRequest()) {
                if (supportsCapture) {
                    try {
                        val rc = transport.commandNoData(PtpConstants.OP_INITIATE_CAPTURE, intArrayOf(0, 0), timeoutMs = 3000)
                        if (rc != PtpConstants.RC_OK) {
                            host.setLastError("相机拒绝远程快门（0x${rc.toString(16)}），请直接按相机机身快门拍摄。", "shutterFailed")
                        }
                    } catch (ex: Exception) {
                        host.setLastError("触发快门失败：${ex.message}", "shutterFailed")
                    }
                } else {
                    host.setLastError("$displayName 当前模式不支持手机软快门，请直接按机身快门拍摄（会自动回传）。", "shutterFailed")
                }
            }

            try {
                // 1. Listen to USB Interrupt IN endpoint for instant ObjectAdded(0x4002) pushes
                val intEv = transport.pollInterruptEvent(timeoutMs = 35)
                if (intEv != null && intEv.eventCode == PtpConstants.EV_OBJECT_ADDED && intEv.params.isNotEmpty()) {
                    val h = intEv.params[0]
                    if (h != 0 && !knownHandles.contains(h)) {
                        pendingHandles.add(h)
                    }
                }

                // 2. Periodic incremental storage sweep fallback
                val now = System.currentTimeMillis()
                if (now - lastSweepMs >= sweepIntervalMs) {
                    lastSweepMs = now
                    val currentHandles = PtpObjectHelpers.enumerateStorageObjectHandles(transport) { host.isRunning() }
                    consecutiveErrors = 0
                    for (h in currentHandles) {
                        if (h != 0 && !knownHandles.contains(h)) {
                            pendingHandles.add(h)
                        }
                    }
                }

                // 3. Pull queued new captures (bounded retries prevent permanent stall)
                val iter = pendingHandles.iterator()
                while (iter.hasNext() && host.isRunning()) {
                    val handle = iter.next()
                    val done = PtpObjectHelpers.pullStandardObjectHandle(
                        transport = transport,
                        host = host,
                        handle = handle,
                        fallbackPrefix = "CAM",
                    )
                    if (done) {
                        knownHandles.add(handle)
                        handleRetries.remove(handle)
                        iter.remove()
                    } else {
                        val tries = (handleRetries[handle] ?: 0) + 1
                        if (tries >= 8) {
                            host.recordDiagnostic("generic_skip_stuck_handle 0x${handle.toString(16)}")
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
                host.setLastError("PTP 监听波动：${ex.message}", "usbTransfer")
                if (consecutiveErrors >= 3) {
                    return SessionOutcome.HAD_ACTIVITY_THEN_DROPPED
                }
            }

            if (pendingHandles.isEmpty()) {
                Thread.sleep(if (transport.supportsInterruptEvents) 45L else 120L)
            }
        }
        return SessionOutcome.STOPPED
    }
}
