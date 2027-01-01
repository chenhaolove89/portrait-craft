package dev.portraitcraft.mobile

import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.InetAddress
import java.net.Socket
import java.nio.file.Files
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Pure JVM byte-level test suite verifying:
 * 1. PtpTransport (ISO 15740 bulk container framing, ZLP skip, Interrupt IN 0x4002, DeviceInfo parsing)
 * 2. All 6 camera vendor adapters (Sony SDIO, Canon EOS, Nikon MTP, Fujifilm, Panasonic Lumix, Generic PTP)
 * 3. EmbeddedFtpReceiver (real loopback TCP socket auth, PASV/STOR ingest, write-only blocks, anti-bounce, anti-traversal)
 *
 * Zero third-party test frameworks required — runs directly via `kotlinc ... && java -jar ...`.
 */
object CameraProtocolAndFtpTests {

    private fun check(cond: Boolean, msg: String) {
        if (!cond) throw AssertionError("ASSERTION FAILED: $msg")
    }

    private fun checkEq(expected: Any?, actual: Any?, msg: String) {
        if (expected != actual) {
            throw AssertionError("ASSERTION FAILED ($msg): expected=<$expected> actual=<$actual>")
        }
    }

    // ---- Binary PTP frame builders ----

    private fun ptpResponse(code: Int, txId: Int): ByteArray {
        val pkt = ByteArray(12)
        PtpBinary.writeU32Le(pkt, 0, 12)
        PtpBinary.writeU16Le(pkt, 4, PtpConstants.PTP_TYPE_RESPONSE)
        PtpBinary.writeU16Le(pkt, 6, code)
        PtpBinary.writeU32Le(pkt, 8, txId)
        return pkt
    }

    private fun ptpData(opcode: Int, txId: Int, payload: ByteArray): ByteArray {
        val pkt = ByteArray(12 + payload.size)
        PtpBinary.writeU32Le(pkt, 0, pkt.size)
        PtpBinary.writeU16Le(pkt, 4, PtpConstants.PTP_TYPE_DATA)
        PtpBinary.writeU16Le(pkt, 6, opcode)
        PtpBinary.writeU32Le(pkt, 8, txId)
        System.arraycopy(payload, 0, pkt, 12, payload.size)
        return pkt
    }

    private fun ptpEvent(eventCode: Int, txId: Int, vararg params: Int): ByteArray {
        val pkt = ByteArray(12 + params.size * 4)
        PtpBinary.writeU32Le(pkt, 0, pkt.size)
        PtpBinary.writeU16Le(pkt, 4, PtpConstants.PTP_TYPE_EVENT)
        PtpBinary.writeU16Le(pkt, 6, eventCode)
        PtpBinary.writeU32Le(pkt, 8, txId)
        for (i in params.indices) {
            PtpBinary.writeU32Le(pkt, 12 + i * 4, params[i])
        }
        return pkt
    }

    private fun encodePtpString(s: String): ByteArray {
        if (s.isEmpty()) return byteArrayOf(0)
        val out = ByteArray(1 + (s.length + 1) * 2)
        out[0] = (s.length + 1).toByte()
        for (i in s.indices) {
            PtpBinary.writeU16Le(out, 1 + i * 2, s[i].code)
        }
        PtpBinary.writeU16Le(out, 1 + s.length * 2, 0)
        return out
    }

    private fun encodeU16Array(values: IntArray): ByteArray {
        val out = ByteArray(4 + values.size * 2)
        PtpBinary.writeU32Le(out, 0, values.size)
        for (i in values.indices) {
            PtpBinary.writeU16Le(out, 4 + i * 2, values[i])
        }
        return out
    }

    private fun encodeU32Array(values: IntArray): ByteArray {
        val out = ByteArray(4 + values.size * 4)
        PtpBinary.writeU32Le(out, 0, values.size)
        for (i in values.indices) {
            PtpBinary.writeU32Le(out, 4 + i * 4, values[i])
        }
        return out
    }

    private fun buildObjectInfo(format: Int, sizeBytes: Int, filename: String): ByteArray {
        val nameBytes = encodePtpString(filename)
        val buf = ByteArray(52 + nameBytes.size)
        PtpBinary.writeU16Le(buf, 4, format)
        PtpBinary.writeU32Le(buf, 8, sizeBytes)
        System.arraycopy(nameBytes, 0, buf, 52, nameBytes.size)
        return buf
    }

    private fun buildFakeJpeg(bodyLen: Int = 64): ByteArray {
        val out = ByteArray(bodyLen + 5)
        out[0] = 0xFF.toByte()
        out[1] = 0xD8.toByte()
        out[2] = 0xFF.toByte()
        for (i in 3 until bodyLen + 3) out[i] = (i and 0x7F).toByte()
        out[bodyLen + 3] = 0xFF.toByte()
        out[bodyLen + 4] = 0xD9.toByte()
        return out
    }

    // ---- Mock PtpIoChannel + CameraAdapterHost ----

    private data class RecordedCmd(val opcode: Int, val txId: Int, val params: IntArray, val sentData: ByteArray?)

    private class ScriptedPtpChannel(
        override val supportsInterrupt: Boolean = true,
        private val sendDataOpcodes: Set<Int> = setOf(
            PtpConstants.OP_CANON_SET_DEVICE_PROP_VALUE_EX,
            PtpConstants.OP_SET_DEVICE_PROP_VALUE,
        ),
        private val handler: (opcode: Int, txId: Int, params: IntArray, sentData: ByteArray?) -> Pair<Int, ByteArray?>,
    ) : PtpIoChannel {
        override val epInMaxPacket: Int = 512
        override val initialBulkChunkLimit: Int = 65536

        val recorded = CopyOnWriteArrayList<RecordedCmd>()
        private val inQueue = ArrayDeque<ByteArray>()
        private val intQueue = ArrayDeque<ByteArray>()
        private var pendingCmdOp = 0
        private var pendingCmdTx = 0
        private var pendingCmdParams = IntArray(0)
        private var expectingData = false

        fun pushInterrupt(pkt: ByteArray) {
            synchronized(intQueue) { intQueue.addLast(pkt) }
        }

        fun pushRawBulkIn(pkt: ByteArray) {
            synchronized(inQueue) { inQueue.addLast(pkt) }
        }

        override fun bulkOut(data: ByteArray, length: Int, timeoutMs: Int): Int {
            val type = PtpBinary.readU16Le(data, 4)
            val code = PtpBinary.readU16Le(data, 6)
            val txId = PtpBinary.readU32Le(data, 8)
            if (type == PtpConstants.PTP_TYPE_COMMAND) {
                val pCount = (length - 12) / 4
                val params = IntArray(pCount) { idx -> PtpBinary.readU32Le(data, 12 + idx * 4) }
                val expectsSendData = sendDataOpcodes.contains(code)
                if (expectsSendData) {
                    pendingCmdOp = code
                    pendingCmdTx = txId
                    pendingCmdParams = params
                    expectingData = true
                    return length
                }
                recorded.add(RecordedCmd(code, txId, params, null))
                enqueueReply(code, txId, params, null)
            } else if (type == PtpConstants.PTP_TYPE_DATA && expectingData) {
                expectingData = false
                val payload = data.copyOfRange(12, length)
                recorded.add(RecordedCmd(pendingCmdOp, pendingCmdTx, pendingCmdParams, payload))
                enqueueReply(pendingCmdOp, pendingCmdTx, pendingCmdParams, payload)
            }
            return length
        }

        private fun enqueueReply(opcode: Int, txId: Int, params: IntArray, sentData: ByteArray?) {
            val (rc, payload) = handler(opcode, txId, params, sentData)
            synchronized(inQueue) {
                if (payload != null) {
                    val dataContainer = ptpData(opcode, txId, payload)
                    // Slice first packet to epInMaxPacket just like real USB Bulk IN
                    if (dataContainer.size <= epInMaxPacket) {
                        inQueue.addLast(dataContainer)
                    } else {
                        inQueue.addLast(dataContainer.copyOfRange(0, epInMaxPacket))
                        inQueue.addLast(dataContainer.copyOfRange(epInMaxPacket, dataContainer.size))
                    }
                }
                inQueue.addLast(ptpResponse(rc, txId))
            }
        }

        override fun bulkIn(buffer: ByteArray, length: Int, timeoutMs: Int): Int {
            val pkt = synchronized(inQueue) { if (inQueue.isEmpty()) null else inQueue.removeFirst() } ?: return -1
            if (pkt.isEmpty()) return 0 // simulated ZLP
            val n = minOf(pkt.size, length)
            System.arraycopy(pkt, 0, buffer, 0, n)
            if (n < pkt.size) {
                synchronized(inQueue) { inQueue.addFirst(pkt.copyOfRange(n, pkt.size)) }
            }
            return n
        }

        override fun interruptIn(buffer: ByteArray, length: Int, timeoutMs: Int): Int {
            val pkt = synchronized(intQueue) { if (intQueue.isEmpty()) null else intQueue.removeFirst() } ?: return -1
            val n = minOf(pkt.size, length)
            System.arraycopy(pkt, 0, buffer, 0, n)
            return n
        }

        override fun clearInEndpointHalt() {}
        override fun clearOutEndpointHalt() {}
        override fun sendPtpClassReset() {}
    }

    private class MockAdapterHost(
        override val deviceModel: String,
        private val workDir: File,
        var filterMode: String = "raw_and_jpeg",
        var liveEnabled: Boolean = false,
    ) : CameraAdapterHost {
        val running = AtomicBoolean(true)
        val shutter = AtomicBoolean(false)
        val captures = CopyOnWriteArrayList<PendingCapture>()
        val liveFrames = CopyOnWriteArrayList<ByteArray>()
        var activeBrand = ""
        var activeMode = ""
        var activeLiveSupport = false
        var activeShutterSupport = false
        var needsMenu = false

        override fun isRunning(): Boolean = running.get()
        override fun isLiveViewEnabled(): Boolean = liveEnabled
        override fun consumeShutterRequest(): Boolean = shutter.getAndSet(false)
        override fun shouldKeepByFilter(isRaw: Boolean): Boolean = when (filterMode) {
            "jpeg_only" -> !isRaw
            "raw_only" -> isRaw
            else -> true
        }
        override fun classifyObject(objectFormat: Int, rawName: String, fallbackPrefix: String): ClassifiedPhoto {
            val lower = rawName.lowercase()
            val isJpg = objectFormat == PtpConstants.OFC_EXIF_JPEG || lower.endsWith(".jpg") || lower.endsWith(".jpeg")
            val isRaw = !isJpg && (
                PtpConstants.RAW_EXTENSIONS.any { lower.endsWith(it) } ||
                    objectFormat == PtpConstants.OFC_SONY_ARW ||
                    objectFormat == PtpConstants.OFC_CANON_CR3 ||
                    objectFormat == PtpConstants.OFC_NIKON_NEF ||
                    objectFormat == PtpConstants.OFC_FUJI_RAF
                )
            if (!isJpg && !isRaw) return ClassifiedPhoto(false, false, "")
            val safe = rawName.ifEmpty { "${fallbackPrefix}_0001.${if (isRaw) "RAW" else "JPG"}" }
            return ClassifiedPhoto(true, isRaw, safe)
        }
        override fun allocateCaptureFile(captureId: String, safeName: String): File = File(workDir, "${captureId}_$safeName")
        override fun enqueueCapture(capture: PendingCapture) { captures.add(capture) }
        override fun publishLiveFrame(jpeg: ByteArray, fps: Int) { liveFrames.add(jpeg) }
        override fun clearLiveFrame() {}
        override fun markStable() {}
        override fun updateSessionActive(
            brand: String,
            protocolMode: String,
            supportsLiveView: Boolean,
            supportsRemoteShutter: Boolean,
            hintMessage: String,
            menuSetupTip: String,
        ) {
            activeBrand = brand
            activeMode = protocolMode
            activeLiveSupport = supportsLiveView
            activeShutterSupport = supportsRemoteShutter
        }
        override fun updateHint(hintMessage: String, hintCode: String) {}
        override fun setLastError(error: String, errorCode: String) {}
        override fun setNeedsMenu(hintMessage: String, menuSetupTip: String) { needsMenu = true }
        override fun recordDiagnostic(event: String) {}
    }

    // ---- Test Cases ----

    private fun testTransportAndBinaryHelpers() {
        val baos = ByteArrayOutputStream()
        baos.write(ByteArray(8)) // StandardVersion + VendorExtID + VendorExtVersion
        baos.write(encodePtpString("Canon"))
        baos.write(byteArrayOf(0, 0)) // FunctionalMode
        baos.write(encodeU16Array(intArrayOf(PtpConstants.OP_CANON_SET_REMOTE_MODE, PtpConstants.OP_CANON_GET_EVENT)))
        baos.write(encodeU16Array(intArrayOf(PtpConstants.EV_OBJECT_ADDED)))
        baos.write(encodeU16Array(intArrayOf(PtpConstants.PROP_CANON_CAPTURE_DESTINATION)))
        baos.write(encodeU16Array(intArrayOf(PtpConstants.OFC_CANON_CR3)))
        baos.write(encodeU16Array(intArrayOf(PtpConstants.OFC_EXIF_JPEG)))
        baos.write(encodePtpString("Canon Inc."))
        baos.write(encodePtpString("Canon EOS R5"))
        baos.write(encodePtpString("2.0.0"))
        baos.write(encodePtpString("1234567890"))

        val info = PtpBinary.parseDeviceInfo(baos.toByteArray())
        checkEq("Canon Inc.", info.manufacturer, "DeviceInfo manufacturer")
        checkEq("Canon EOS R5", info.model, "DeviceInfo model")
        check(info.operations.contains(PtpConstants.OP_CANON_GET_EVENT), "DeviceInfo ops")

        // Verify extractEmbeddedJpeg slices Nikon 384-byte header + trailing junk cleanly
        val jpeg = buildFakeJpeg(80)
        val wrapped = ByteArray(384 + jpeg.size + 12)
        System.arraycopy(jpeg, 0, wrapped, 384, jpeg.size)
        val sliced = PtpBinary.extractEmbeddedJpeg(wrapped)
        check(sliced != null && sliced.contentEquals(jpeg), "extractEmbeddedJpeg Nikon 384B header slice")

        // Verify ZLP skip & Interrupt IN event parsing
        val ch = ScriptedPtpChannel(supportsInterrupt = true) { op, _, _, _ ->
            checkEq(PtpConstants.OP_GET_STORAGE_IDS, op, "ZLP test opcode")
            PtpConstants.RC_OK to encodeU32Array(intArrayOf(0x00010001))
        }
        ch.pushRawBulkIn(ByteArray(0)) // ZLP right before real Data packet
        val transport = PtpTransport(ch)
        val res = transport.commandGetData(PtpConstants.OP_GET_STORAGE_IDS, IntArray(0), 1000)
        checkEq(PtpConstants.RC_OK, res.responseCode, "ZLP recovery rc")
        checkEq(0x00010001, PtpBinary.readU32Array(res.data, 0)[0], "ZLP recovery data")

        ch.pushInterrupt(ptpEvent(PtpConstants.EV_OBJECT_ADDED, 7, 0x10000042))
        val ev = transport.pollInterruptEvent(10)
        check(ev != null && ev.eventCode == PtpConstants.EV_OBJECT_ADDED && ev.params[0] == 0x10000042, "Interrupt 0x4002 parse")
        println("[PASS] PtpTransport + DeviceInfo + ZLP + Interrupt IN + JPEG slicing")
    }

    private fun testSonySdioAdapter(tmpDir: File) {
        val rawBytes = ByteArray(256) { (it * 3).toByte() }
        val lvJpeg = buildFakeJpeg(96)
        val lvBlob = ByteArray(8 + lvJpeg.size).apply {
            PtpBinary.writeU32Le(this, 0, 8)
            PtpBinary.writeU32Le(this, 4, lvJpeg.size)
            System.arraycopy(lvJpeg, 0, this, 8, lvJpeg.size)
        }
        val propPollCount = AtomicInteger(0)
        val sonyPropsEmpty = ByteArray(19).apply {
            PtpBinary.writeU16Le(this, 8, PtpConstants.PROP_SONY_OBJECT_IN_MEMORY)
            PtpBinary.writeU16Le(this, 10, 0x0004)
            PtpBinary.writeU16Le(this, 16, 0x0000)
        }
        val sonyPropsReady = ByteArray(19).apply {
            PtpBinary.writeU16Le(this, 8, PtpConstants.PROP_SONY_OBJECT_IN_MEMORY)
            PtpBinary.writeU16Le(this, 10, 0x0004)
            PtpBinary.writeU16Le(this, 16, 0x8001)
        }

        val host = MockAdapterHost("ZV-E10", tmpDir, liveEnabled = true)
        val ch = ScriptedPtpChannel(
            supportsInterrupt = false,
            sendDataOpcodes = setOf(PtpConstants.OP_SONY_SDIO_CONTROL_DEVICE),
        ) { op, _, params, _ ->
            when (op) {
                PtpConstants.OP_SONY_SDIO_CONNECT -> PtpConstants.RC_OK to ByteArray(0)
                PtpConstants.OP_SONY_SDIO_GET_EXT_DEVICE_INFO -> PtpConstants.RC_OK to ByteArray(8)
                PtpConstants.OP_SONY_SDIO_GET_ALL_EXT_PROP_INFO -> {
                    val n = propPollCount.incrementAndGet()
                    // Poll 1: pre-connect drain (empty); Poll 2: photo ready; Poll 3+: empty
                    PtpConstants.RC_OK to (if (n == 2) sonyPropsReady else sonyPropsEmpty)
                }
                PtpConstants.OP_GET_OBJECT_INFO -> PtpConstants.RC_OK to buildObjectInfo(PtpConstants.OFC_SONY_ARW, rawBytes.size, "DSC00001.ARW")
                PtpConstants.OP_GET_OBJECT -> {
                    if (params.isNotEmpty() && params[0] == PtpConstants.HANDLE_SONY_LIVE_VIEW) {
                        host.running.set(false) // Stop cleanly after 1 live frame + 1 capture
                        PtpConstants.RC_OK to lvBlob
                    } else {
                        PtpConstants.RC_OK to rawBytes
                    }
                }
                else -> PtpConstants.RC_OK to ByteArray(0)
            }
        }
        val devInfo = ParsedDeviceInfo(
            manufacturer = "Sony Corporation",
            model = "ZV-E10",
            operations = setOf(PtpConstants.OP_SONY_SDIO_CONNECT, PtpConstants.OP_SONY_SDIO_GET_EXT_DEVICE_INFO),
        )
        val adapter = SonySdioAdapter()
        check(adapter.matches(PtpConstants.VENDOR_SONY, devInfo), "Sony adapter match")
        adapter.runSession(PtpTransport(ch), devInfo, host)
        checkEq("sony_pc_remote", host.activeMode, "Sony activeMode")
        checkEq(1, host.captures.size, "Sony captured 1 ARW")
        checkEq("DSC00001.ARW", host.captures[0].filename, "Sony capture filename")
        check(host.captures[0].isRaw, "Sony capture isRaw")
        checkEq(1, host.liveFrames.size, "Sony published live frame")
        println("[PASS] SonySdioAdapter (v3.00 + 0x9209 + ARW + LiveView)")
    }

    private fun testCanonEosAdapter(tmpDir: File) {
        val cr3Payload = ByteArray(1024) { (it xor 0x5A).toByte() }
        val lvJpeg = buildFakeJpeg(72)
        val eventPollCount = AtomicInteger(0)

        // Build Canon TLV 0xC186 DirItemRequestTransfer for IMG_0101.CR3
        val nameBytes = "IMG_0101.CR3\u0000".toByteArray(Charsets.US_ASCII)
        val tlvSize = 28 + nameBytes.size
        val tlv = ByteArray(tlvSize + 8)
        PtpBinary.writeU32Le(tlv, 0, tlvSize)
        PtpBinary.writeU32Le(tlv, 4, PtpConstants.EV_CANON_DIR_ITEM_REQUEST_TRANSFER)
        PtpBinary.writeU32Le(tlv, 8, 0x30000001)
        PtpBinary.writeU32Le(tlv, 12, 0x00010001)
        PtpBinary.writeU16Le(tlv, 16, PtpConstants.OFC_CANON_CR3)
        PtpBinary.writeU32Le(tlv, 20, cr3Payload.size)
        System.arraycopy(nameBytes, 0, tlv, 28, nameBytes.size)
        // Terminator entry: [size=8][type=0]
        PtpBinary.writeU32Le(tlv, tlvSize, 8)
        PtpBinary.writeU32Le(tlv, tlvSize + 4, 0)

        val emptyTlv = PtpBinary.u32LeBytes(8, 0)
        val host = MockAdapterHost("Canon EOS R5", tmpDir, liveEnabled = true)
        val ch = ScriptedPtpChannel(supportsInterrupt = false) { op, _, _, _ ->
            when (op) {
                PtpConstants.OP_CANON_SET_REMOTE_MODE,
                PtpConstants.OP_CANON_SET_EVENT_MODE,
                PtpConstants.OP_CANON_SET_DEVICE_PROP_VALUE_EX,
                PtpConstants.OP_CANON_TRANSFER_COMPLETE,
                PtpConstants.OP_CANON_CANCEL_TRANSFER,
                -> PtpConstants.RC_OK to null
                PtpConstants.OP_CANON_GET_EVENT -> {
                    val n = eventPollCount.incrementAndGet()
                    // Poll 1 is connect-time drain (empty); Poll 2 emits CR3 transfer request
                    PtpConstants.RC_OK to (if (n == 2) tlv else emptyTlv)
                }
                PtpConstants.OP_CANON_GET_PARTIAL_OBJECT_EX -> PtpConstants.RC_OK to cr3Payload
                PtpConstants.OP_CANON_GET_VIEWFINDER_DATA -> {
                    host.running.set(false)
                    PtpConstants.RC_OK to lvJpeg
                }
                else -> PtpConstants.RC_OK to ByteArray(0)
            }
        }
        val devInfo = ParsedDeviceInfo(
            manufacturer = "Canon Inc.",
            model = "Canon EOS R5",
            operations = setOf(
                PtpConstants.OP_CANON_SET_REMOTE_MODE,
                PtpConstants.OP_CANON_SET_EVENT_MODE,
                PtpConstants.OP_CANON_GET_EVENT,
                PtpConstants.OP_CANON_SET_DEVICE_PROP_VALUE_EX,
                PtpConstants.OP_CANON_GET_PARTIAL_OBJECT_EX,
                PtpConstants.OP_CANON_TRANSFER_COMPLETE,
                PtpConstants.OP_CANON_CANCEL_TRANSFER,
                PtpConstants.OP_CANON_GET_VIEWFINDER_DATA,
                PtpConstants.OP_CANON_REMOTE_RELEASE_ON,
                PtpConstants.OP_CANON_REMOTE_RELEASE_OFF,
            ),
        )
        val adapter = CanonEosAdapter()
        check(adapter.matches(PtpConstants.VENDOR_CANON, devInfo), "Canon adapter match")
        adapter.runSession(PtpTransport(ch), devInfo, host)
        checkEq("canon_eos", host.activeMode, "Canon activeMode")
        checkEq(1, host.captures.size, "Canon captured 1 CR3")
        checkEq("IMG_0101.CR3", host.captures[0].filename, "Canon CR3 filename")
        check(host.captures[0].file.readBytes().contentEquals(cr3Payload), "Canon CR3 byte match")
        check(ch.recorded.any { it.opcode == PtpConstants.OP_CANON_TRANSFER_COMPLETE }, "Canon MUST send 0x9117 TransferComplete")
        checkEq(1, host.liveFrames.size, "Canon EVF live frame")

        // Audit F1 regression: compact 20-byte Canon 0xC186 RequestObjectTransfer payload
        val compact20 = ByteArray(28).apply {
            PtpBinary.writeU32Le(this, 0, 20)
            PtpBinary.writeU32Le(this, 4, PtpConstants.EV_CANON_DIR_ITEM_REQUEST_TRANSFER)
            PtpBinary.writeU32Le(this, 8, 0x30000077)
            PtpBinary.writeU16Le(this, 12, PtpConstants.OFC_CANON_CR3)
            PtpBinary.writeU32Le(this, 16, 4096)
            PtpBinary.writeU32Le(this, 20, 8)
            PtpBinary.writeU32Le(this, 24, 0)
        }
        val compactEvents = CanonEosAdapter.parseCanonEvents(compact20)
        checkEq(1, compactEvents.size, "Canon compact 20B 0xC186 parsed")
        checkEq(0x30000077, compactEvents[0].objectHandle, "Canon compact 20B handle")
        checkEq(PtpConstants.OFC_CANON_CR3, compactEvents[0].objectFormat, "Canon compact 20B format")
        checkEq(4096L, compactEvents[0].sizeBytes, "Canon compact 20B size")
        check(compactEvents[0].requiresTransferAck, "Canon compact 20B requires ack")
        println("[PASS] CanonEosAdapter (0x9114/0x9115 + 20B/28B TLV + 0x9107 CR3 + 0x9117 Ack + EVF)")
    }

    private fun testNikonMtpAdapter(tmpDir: File) {
        val nefBytes = ByteArray(512) { (it + 7).toByte() }
        val lvJpeg = buildFakeJpeg(64)
        val nikonLvWith384Header = ByteArray(384 + lvJpeg.size).apply {
            System.arraycopy(lvJpeg, 0, this, 384, lvJpeg.size)
        }
        val evCount = AtomicInteger(0)
        val lvCalls = AtomicInteger(0)
        // [u16 count=1][u16 eventCode=0xC101][u32 handle=0 -> must fallback to Nikon SDRAM 0xFFFF0001!]
        val nikonEventPkt = ByteArray(8).apply {
            PtpBinary.writeU16Le(this, 0, 1)
            PtpBinary.writeU16Le(this, 2, PtpConstants.EV_NIKON_OBJECT_ADDED_IN_SDRAM)
            PtpBinary.writeU32Le(this, 4, 0)
        }

        val host = MockAdapterHost("Nikon Z8", tmpDir, liveEnabled = true).apply { shutter.set(true) }
        val ch = ScriptedPtpChannel(supportsInterrupt = false) { op, _, params, _ ->
            when (op) {
                PtpConstants.OP_NIKON_GET_EVENT -> {
                    val n = evCount.incrementAndGet()
                    PtpConstants.RC_OK to (if (n == 2) nikonEventPkt else byteArrayOf(0, 0))
                }
                PtpConstants.OP_NIKON_INITIATE_CAPTURE_REC_IN_MEDIA,
                PtpConstants.OP_NIKON_START_LIVE_VIEW,
                PtpConstants.OP_NIKON_END_LIVE_VIEW,
                PtpConstants.OP_NIKON_DEVICE_READY,
                -> PtpConstants.RC_OK to null
                PtpConstants.OP_GET_OBJECT_INFO -> {
                    checkEq(PtpConstants.HANDLE_NIKON_SDRAM_DEFAULT, params[0], "Nikon 0xC101 param=0 fallback to 0xFFFF0001")
                    PtpConstants.RC_OK to buildObjectInfo(PtpConstants.OFC_NIKON_NEF, nefBytes.size, "DSC_8801.NEF")
                }
                PtpConstants.OP_GET_OBJECT -> PtpConstants.RC_OK to nefBytes
                PtpConstants.OP_NIKON_GET_LIVE_VIEW_IMG -> {
                    // Audit F2 regression: first LV call returns 0xA004 NotInLiveView -> adapter must restart 0x9201!
                    if (lvCalls.incrementAndGet() == 1) {
                        PtpConstants.RC_NIKON_NOT_IN_LIVE_VIEW to ByteArray(0)
                    } else {
                        host.running.set(false)
                        PtpConstants.RC_OK to nikonLvWith384Header
                    }
                }
                else -> PtpConstants.RC_OK to ByteArray(0)
            }
        }
        val devInfo = ParsedDeviceInfo(
            manufacturer = "Nikon Corporation",
            model = "Z 8",
            operations = setOf(
                PtpConstants.OP_NIKON_GET_EVENT,
                PtpConstants.OP_NIKON_DEVICE_READY,
                PtpConstants.OP_NIKON_START_LIVE_VIEW,
                PtpConstants.OP_NIKON_END_LIVE_VIEW,
                PtpConstants.OP_NIKON_GET_LIVE_VIEW_IMG,
                PtpConstants.OP_NIKON_INITIATE_CAPTURE_REC_IN_MEDIA,
            ),
        )
        val adapter = NikonMtpAdapter()
        check(adapter.matches(PtpConstants.VENDOR_NIKON, devInfo), "Nikon adapter match")
        adapter.runSession(PtpTransport(ch), devInfo, host)
        checkEq("nikon_mtp", host.activeMode, "Nikon activeMode")
        checkEq(1, host.captures.size, "Nikon captured 1 NEF")
        checkEq("DSC_8801.NEF", host.captures[0].filename, "Nikon NEF filename")
        check(ch.recorded.any { it.opcode == PtpConstants.OP_NIKON_INITIATE_CAPTURE_REC_IN_MEDIA }, "Nikon soft shutter 0x9207")
        check(ch.recorded.count { it.opcode == PtpConstants.OP_NIKON_START_LIVE_VIEW } >= 2, "Nikon auto-restarts Live View after 0xA004")
        check(ch.recorded.any { it.opcode == PtpConstants.OP_NIKON_END_LIVE_VIEW }, "Nikon EndLiveView cleanup")
        checkEq(1, host.liveFrames.size, "Nikon 384B header live frame")
        println("[PASS] NikonMtpAdapter (0x90C7 + 0xC101->0xFFFF0001 NEF + 0xA004 LV self-heal + 0x9207 Shutter)")
    }

    private fun testFujifilmAndPanasonicAndGeneric(tmpDir: File) {
        // 1. Fujifilm: 0x900C event with RAF + JPG, filter=jpeg_only drains RAF and keeps film-sim JPG
        val jpgBytes = buildFakeJpeg(48)
        val rafBytes = ByteArray(128) { 0x2A }
        val fujiEv = ByteArray(2 + 12).apply {
            PtpBinary.writeU16Le(this, 0, 2)
            PtpBinary.writeU16Le(this, 2, PtpConstants.EV_OBJECT_ADDED)
            PtpBinary.writeU32Le(this, 4, 0x4001)
            PtpBinary.writeU16Le(this, 8, PtpConstants.EV_OBJECT_ADDED)
            PtpBinary.writeU32Le(this, 10, 0x4002)
        }
        val fujiHost = MockAdapterHost("X-T5", tmpDir, filterMode = "jpeg_only")
        val fujiCh = ScriptedPtpChannel(supportsInterrupt = false) { op, _, params, _ ->
            when (op) {
                PtpConstants.OP_FUJI_GET_EVENTS -> PtpConstants.RC_OK to fujiEv
                PtpConstants.OP_GET_OBJECT_INFO -> {
                    if (params[0] == 0x4001) {
                        PtpConstants.RC_OK to buildObjectInfo(PtpConstants.OFC_FUJI_RAF, rafBytes.size, "DSCF1001.RAF")
                    } else {
                        PtpConstants.RC_OK to buildObjectInfo(PtpConstants.OFC_EXIF_JPEG, jpgBytes.size, "DSCF1001.JPG")
                    }
                }
                PtpConstants.OP_GET_OBJECT -> {
                    if (params[0] == 0x4002) fujiHost.running.set(false)
                    PtpConstants.RC_OK to (if (params[0] == 0x4001) rafBytes else jpgBytes)
                }
                else -> PtpConstants.RC_OK to ByteArray(0)
            }
        }
        val fujiInfo = ParsedDeviceInfo(
            manufacturer = "FUJIFILM",
            model = "X-T5",
            operations = setOf(PtpConstants.OP_FUJI_GET_EVENTS),
            deviceProperties = setOf(PtpConstants.PROP_FUJI_OBJECT_IN_MEMORY),
        )
        FujifilmPtpAdapter().runSession(PtpTransport(fujiCh), fujiInfo, fujiHost)
        checkEq("fujifilm_tether", fujiHost.activeMode, "Fuji activeMode")
        checkEq(1, fujiHost.captures.size, "Fuji jpeg_only kept only JPG")
        checkEq("DSCF1001.JPG", fujiHost.captures[0].filename, "Fuji kept film-sim JPG")
        check(fujiCh.recorded.any { it.opcode == PtpConstants.OP_GET_OBJECT && it.params.firstOrNull() == 0x4001 }, "Fuji drained filtered RAF from SDRAM")

        // Audit F3 regression: Fujifilm pure USB Tether where GetStorageIDs returns empty -> 0xD212 + wildcard 0xFFFFFFFF pulls JPG
        val fujiEmptyStoreHost = MockAdapterHost("X-H2S", tmpDir)
        val fujiEmptyStoreCh = ScriptedPtpChannel(supportsInterrupt = false) { op, _, params, _ ->
            when (op) {
                PtpConstants.OP_GET_STORAGE_IDS -> PtpConstants.RC_OK to encodeU32Array(IntArray(0))
                PtpConstants.OP_GET_DEVICE_PROP_VALUE -> PtpConstants.RC_OK to byteArrayOf(0x01, 0x00)
                PtpConstants.OP_GET_OBJECT_HANDLES -> {
                    checkEq(0xFFFFFFFF.toInt(), params[0], "Fuji wildcard storage 0xFFFFFFFF fallback")
                    PtpConstants.RC_OK to encodeU32Array(intArrayOf(0x4101))
                }
                PtpConstants.OP_GET_OBJECT_INFO -> PtpConstants.RC_OK to buildObjectInfo(PtpConstants.OFC_EXIF_JPEG, jpgBytes.size, "DSCF2002.JPG")
                PtpConstants.OP_GET_OBJECT -> {
                    fujiEmptyStoreHost.running.set(false)
                    PtpConstants.RC_OK to jpgBytes
                }
                else -> PtpConstants.RC_OK to ByteArray(0)
            }
        }
        val fujiPropOnlyInfo = ParsedDeviceInfo(
            manufacturer = "FUJIFILM",
            model = "X-H2S",
            operations = setOf(PtpConstants.OP_GET_DEVICE_PROP_VALUE, PtpConstants.OP_GET_OBJECT_HANDLES),
            deviceProperties = setOf(PtpConstants.PROP_FUJI_OBJECT_IN_MEMORY),
        )
        FujifilmPtpAdapter().runSession(PtpTransport(fujiEmptyStoreCh), fujiPropOnlyInfo, fujiEmptyStoreHost)
        checkEq(1, fujiEmptyStoreHost.captures.size, "Fuji 0xD212 + 0xFFFFFFFF wildcard captured JPG")
        checkEq("DSCF2002.JPG", fujiEmptyStoreHost.captures[0].filename, "Fuji wildcard capture filename")

        // 2. Panasonic Lumix: 0x9101 event pulls RW2
        val rw2Bytes = ByteArray(256) { 0x11 }
        val lumixEv = ByteArray(8).apply {
            PtpBinary.writeU32Le(this, 0, PtpConstants.EV_OBJECT_ADDED)
            PtpBinary.writeU32Le(this, 4, 0x5001)
        }
        val lumixHost = MockAdapterHost("DC-S5M2", tmpDir)
        val lumixCh = ScriptedPtpChannel(supportsInterrupt = false) { op, _, _, _ ->
            when (op) {
                PtpConstants.OP_PANASONIC_GET_EVENT -> PtpConstants.RC_OK to lumixEv
                PtpConstants.OP_GET_OBJECT_INFO -> PtpConstants.RC_OK to buildObjectInfo(PtpConstants.OFC_TIFF_EP, rw2Bytes.size, "P1000001.RW2")
                PtpConstants.OP_GET_OBJECT -> {
                    lumixHost.running.set(false)
                    PtpConstants.RC_OK to rw2Bytes
                }
                else -> PtpConstants.RC_OK to ByteArray(0)
            }
        }
        val lumixInfo = ParsedDeviceInfo(
            manufacturer = "Panasonic",
            model = "DC-S5M2",
            operations = setOf(PtpConstants.OP_PANASONIC_GET_EVENT),
        )
        PanasonicLumixAdapter().runSession(PtpTransport(lumixCh), lumixInfo, lumixHost)
        checkEq("panasonic_tether", lumixHost.activeMode, "Lumix activeMode")
        checkEq(1, lumixHost.captures.size, "Lumix captured RW2")
        checkEq("P1000001.RW2", lumixHost.captures[0].filename, "Lumix RW2 filename")

        // 3. Generic PTP (Leica SL3): Interrupt 0x4002 ignores pre-existing SD handle and captures new DNG
        val dngBytes = ByteArray(300) { 0x33 }
        val genericHost = MockAdapterHost("LEICA SL3", tmpDir)
        val genericCh = ScriptedPtpChannel(supportsInterrupt = true) { op, _, _, _ ->
            when (op) {
                PtpConstants.OP_GET_STORAGE_IDS -> PtpConstants.RC_OK to encodeU32Array(intArrayOf(0x00010001))
                PtpConstants.OP_GET_OBJECT_HANDLES -> PtpConstants.RC_OK to encodeU32Array(intArrayOf(0x00000001)) // pre-existing historical file
                PtpConstants.OP_GET_OBJECT_INFO -> PtpConstants.RC_OK to buildObjectInfo(PtpConstants.OFC_TIFF_EP, dngBytes.size, "L1000099.DNG")
                PtpConstants.OP_GET_OBJECT -> {
                    genericHost.running.set(false)
                    PtpConstants.RC_OK to dngBytes
                }
                else -> PtpConstants.RC_OK to ByteArray(0)
            }
        }
        genericCh.pushInterrupt(ptpEvent(PtpConstants.EV_OBJECT_ADDED, 99, 0x00000099))
        val genericInfo = ParsedDeviceInfo(
            manufacturer = "Leica Camera AG",
            model = "LEICA SL3",
            operations = setOf(PtpConstants.OP_GET_STORAGE_IDS, PtpConstants.OP_GET_OBJECT_HANDLES),
        )
        GenericPtpAdapter().runSession(PtpTransport(genericCh), genericInfo, genericHost)
        checkEq("generic_ptp", genericHost.activeMode, "Generic activeMode")
        checkEq(1, genericHost.captures.size, "Generic captured only new Interrupt DNG")
        checkEq("L1000099.DNG", genericHost.captures[0].filename, "Generic Leica DNG filename")
        println("[PASS] FujifilmPtpAdapter + PanasonicLumixAdapter + GenericPtpAdapter (Interrupt 0x4002)")
    }

    private fun testEmbeddedFtpReceiverSecurityAndUpload(tmpDir: File) {
        val received = CopyOnWriteArrayList<PendingCapture>()
        val receiver = EmbeddedFtpReceiver(
            captureDir = tmpDir,
            shouldKeepByFilter = { true },
            onCaptureReceived = { cap -> received.add(cap) },
        )
        val st = receiver.start(
            preferredPort = 0,
            customUsername = "pc",
            customPassword = "654321",
            bindAddress = InetAddress.getByName("127.0.0.1"),
        )
        check(st.running && st.port > 0, "FTP server started on loopback")

        fun readLine(inStream: BufferedInputStream): String {
            val sb = StringBuilder()
            while (true) {
                val b = inStream.read()
                if (b == -1 || b == '\n'.code) break
                if (b != '\r'.code) sb.append(b.toChar())
            }
            return sb.toString()
        }

        fun sendCmd(out: BufferedOutputStream, inStream: BufferedInputStream, cmd: String): String {
            out.write("$cmd\r\n".toByteArray(Charsets.UTF_8))
            out.flush()
            return readLine(inStream)
        }

        try {
            Socket("127.0.0.1", st.port).use { sock ->
                sock.soTimeout = 5000
                val inp = BufferedInputStream(sock.getInputStream())
                val out = BufferedOutputStream(sock.getOutputStream())
                val banner = readLine(inp)
                check(banner.startsWith("220 "), "FTP banner 220: $banner")

                // Unauthenticated command refused
                check(sendCmd(out, inp, "PWD").startsWith("530 "), "Unauthenticated PWD blocked")

                // Wrong password refused
                check(sendCmd(out, inp, "USER pc").startsWith("331 "), "USER 331")
                check(sendCmd(out, inp, "PASS 000000").startsWith("530 "), "Wrong PASS 530")

                // Valid login succeeds
                check(sendCmd(out, inp, "USER pc").startsWith("331 "), "USER 331 retry")
                check(sendCmd(out, inp, "PASS 654321").startsWith("230 "), "Valid PASS 230")

                // Write-only commands refused
                check(sendCmd(out, inp, "RETR photo.jpg").startsWith("550 "), "RETR blocked 550")
                check(sendCmd(out, inp, "DELE photo.jpg").startsWith("550 "), "DELE blocked 550")

                // Path traversal & non-image extensions refused
                check(sendCmd(out, inp, "STOR ../evil.jpg").startsWith("553 "), "Traversal blocked 553")
                check(sendCmd(out, inp, "STOR shell.sh").startsWith("553 "), "Non-image blocked 553")

                // Cross-IP active PORT bounce attack refused
                check(sendCmd(out, inp, "PORT 8,8,8,8,20,21").startsWith("504 "), "Bounce PORT blocked 504")

                // PASV + STOR valid JPEG succeeds and enters unified queue with source="ftp"
                val pasvLine = sendCmd(out, inp, "PASV")
                check(pasvLine.startsWith("227 "), "PASV 227: $pasvLine")
                val nums = pasvLine.substringAfter('(').substringBefore(')').split(',').map { it.trim().toInt() }
                val dataPort = (nums[4] shl 8) or nums[5]
                val jpegBytes = buildFakeJpeg(128)

                // Test "send STOR -> wait 150 -> open data socket" camera ordering (prevents deadlock!)
                out.write("STOR R5_WIRELESS_001.JPG\r\n".toByteArray(Charsets.UTF_8))
                out.flush()
                val r150 = readLine(inp)
                check(r150.startsWith("150 "), "STOR 150 before data connect: $r150")

                Socket("127.0.0.1", dataPort).use { ds ->
                    ds.getOutputStream().write(jpegBytes)
                    ds.getOutputStream().flush()
                }
                val r226 = readLine(inp)
                check(r226.startsWith("226 "), "STOR 226 complete: $r226")
                check(sendCmd(out, inp, "QUIT").startsWith("221 "), "QUIT 221")
            }

            checkEq(1, received.size, "FTP received 1 photo")
            checkEq("R5_WIRELESS_001.JPG", received[0].filename, "FTP filename")
            checkEq("ftp", received[0].source, "FTP capture source tag")
            check(received[0].file.readBytes().contentEquals(buildFakeJpeg(128)), "FTP file bytes exact match")

            // Audit F4 regression: keep an idle control socket open and verify stop() force-closes it immediately.
            Socket("127.0.0.1", st.port).use { liveSock ->
                liveSock.soTimeout = 2000
                val liveIn = BufferedInputStream(liveSock.getInputStream())
                val b2 = readLine(liveIn)
                check(b2.startsWith("220 "), "Second socket connected")
                val stoppedNow = receiver.stop()
                check(!stoppedNow.running, "FTP stopped while client connected")
                val eof = try {
                    liveIn.read()
                } catch (_: Exception) {
                    -1
                }
                checkEq(-1, eof, "stop() immediately closed active client socket")
            }
        } finally {
            val stopped = receiver.stop()
            check(!stopped.running, "FTP stopped cleanly")
        }
        println("[PASS] EmbeddedFtpReceiver (auth + PASV/STOR + 550 RETR/DELE + 553 traversal + 504 anti-bounce + stop-cuts-live-socket)")
    }

    @JvmStatic
    fun main(args: Array<String>) {
        check(menuTipCodeForBrand("sony") == "menuSony")
        check(menuTipCodeForBrand("fujifilm") == "menuFujifilm")
        check(menuTipCodeForBrand("unknown") == "menuGeneric")
        check(PtpConstants.menuSetupTipForBrand("sony").isNotBlank())
        check(cameraHintParams("EOS R6") == mapOf("model" to "EOS R6"))
        check(cameraHintParams("A".repeat(200)).getValue("model").length == 64)
        check(BridgeNotice("usbDenied", "denied").text == "denied")
        val tmpDir = Files.createTempDirectory("pc-camera-bridge-test").toFile()
        try {
            testTransportAndBinaryHelpers()
            testSonySdioAdapter(tmpDir)
            testCanonEosAdapter(tmpDir)
            testNikonMtpAdapter(tmpDir)
            testFujifilmAndPanasonicAndGeneric(tmpDir)
            testEmbeddedFtpReceiverSecurityAndUpload(tmpDir)
            println("ALL_ANDROID_BRIDGE_PROTOCOL_AND_FTP_TESTS_PASSED")
        } finally {
            tmpDir.deleteRecursively()
        }
    }
}
