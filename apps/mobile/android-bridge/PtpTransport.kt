package dev.portraitcraft.mobile

import java.io.ByteArrayOutputStream
import java.io.OutputStream

/**
 * Strict ISO 15740 / libgphoto2-grade USB Bulk + Interrupt PTP transport:
 * - Reads container headers at exact `epInMaxPacket` (64B / 512B / 1024B) so responses never collide
 * - Adaptive 64KB (Android 9+) / 16KB (legacy usbfs) bulk reads with exact remaining-byte cap
 * - Explicit ZLP (0-byte packet) skipping + strict truncation detection (never emits partial files)
 * - USB Interrupt IN endpoint event polling for zero-latency `0x4002 ObjectAdded` camera pushes
 * - Automatic CLEAR_FEATURE(ENDPOINT_HALT) and PIMA 15740 Class Reset (0x66).
 */
class PtpTransport(
    private val io: PtpIoChannel,
) {
    private var txId = 0
    private val epInMaxPacket = if (io.epInMaxPacket >= 64) io.epInMaxPacket else 512
    private val headerBuf = ByteArray(maxOf(512, epInMaxPacket))
    private var bulkChunkLimit = io.initialBulkChunkLimit
    private val bulkChunkBuf = ByteArray(PtpConstants.BULK_DATA_CHUNK_HIGH_BYTES)
    private val interruptBuf = ByteArray(64)

    val supportsInterruptEvents: Boolean
        get() = io.supportsInterrupt

    fun resetTransactionCounter() {
        txId = 0
    }

    fun clearEndpointHaltsAndDrain() {
        io.clearInEndpointHalt()
        io.clearOutEndpointHalt()
        drainStaleInPipe()
    }

    fun resetPtpInterface() {
        io.sendPtpClassReset()
        io.clearInEndpointHalt()
        io.clearOutEndpointHalt()
        drainStaleInPipe()
        resetTransactionCounter()
        try {
            Thread.sleep(150)
        } catch (_: InterruptedException) {
        }
    }

    private fun drainStaleInPipe() {
        val deadline = System.currentTimeMillis() + 250L
        for (i in 0 until 64) {
            if (System.currentTimeMillis() >= deadline) break
            val n = io.bulkIn(headerBuf, epInMaxPacket, 20)
            if (n <= 0) break
        }
    }

    private fun nextTxId(): Int {
        txId += 1
        return txId
    }

    fun commandNoData(opcode: Int, params: IntArray, timeoutMs: Int): Int {
        val id = if (opcode == PtpConstants.OP_OPEN_SESSION) {
            txId = 0
            0
        } else {
            nextTxId()
        }
        sendContainer(PtpConstants.PTP_TYPE_COMMAND, opcode, id, params, null, timeoutMs)
        return receiveDataAndResponse(null, timeoutMs)
    }

    fun commandSendData(opcode: Int, params: IntArray, payload: ByteArray, timeoutMs: Int): Int {
        val id = nextTxId()
        sendContainer(PtpConstants.PTP_TYPE_COMMAND, opcode, id, params, null, timeoutMs)
        sendContainer(PtpConstants.PTP_TYPE_DATA, opcode, id, IntArray(0), payload, timeoutMs)
        return receiveDataAndResponse(null, timeoutMs)
    }

    fun commandGetData(opcode: Int, params: IntArray, timeoutMs: Int): PtpDataResponse {
        val id = nextTxId()
        sendContainer(PtpConstants.PTP_TYPE_COMMAND, opcode, id, params, null, timeoutMs)
        val baos = ByteArrayOutputStream(65536)
        val rc = receiveDataAndResponse(baos, timeoutMs)
        return PtpDataResponse(rc, baos.toByteArray())
    }

    fun commandGetDataToStream(
        opcode: Int,
        params: IntArray,
        out: OutputStream,
        timeoutMs: Int,
    ): Int {
        val id = nextTxId()
        sendContainer(PtpConstants.PTP_TYPE_COMMAND, opcode, id, params, null, timeoutMs)
        return receiveDataAndResponse(out, timeoutMs)
    }

    /**
     * Non-blocking/short-timeout read from the USB Interrupt IN endpoint (ISO 15740 Event Container).
     * Returns null on timeout or when no interrupt endpoint exists.
     */
    fun pollInterruptEvent(timeoutMs: Int = 25): PtpEventPacket? {
        if (!io.supportsInterrupt) return null
        val n = try {
            io.interruptIn(interruptBuf, interruptBuf.size, timeoutMs)
        } catch (_: Exception) {
            -1
        }
        if (n < 12) return null
        val containerLen = PtpBinary.readU32Le(interruptBuf, 0)
        val containerType = PtpBinary.readU16Le(interruptBuf, 4)
        if (containerType != PtpConstants.PTP_TYPE_EVENT || containerLen < 12) return null
        val eventCode = PtpBinary.readU16Le(interruptBuf, 6)
        val eventTxId = PtpBinary.readU32Le(interruptBuf, 8)
        val actualLen = minOf(n, containerLen)
        val paramCount = minOf(3, maxOf(0, (actualLen - 12) / 4))
        val params = IntArray(paramCount)
        for (i in 0 until paramCount) {
            params[i] = PtpBinary.readU32Le(interruptBuf, 12 + i * 4)
        }
        return PtpEventPacket(eventCode = eventCode, transactionId = eventTxId, params = params)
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
        PtpBinary.writeU32Le(pkt, 0, totalLen)
        PtpBinary.writeU16Le(pkt, 4, type)
        PtpBinary.writeU16Le(pkt, 6, code)
        PtpBinary.writeU32Le(pkt, 8, id)
        var off = 12
        for (p in params) {
            PtpBinary.writeU32Le(pkt, off, p)
            off += 4
        }
        if (payload != null && payloadLen > 0) {
            System.arraycopy(payload, 0, pkt, off, payloadLen)
        }
        var written = io.bulkOut(pkt, pkt.size, timeoutMs)
        if (written < 0) {
            io.clearOutEndpointHalt()
            written = io.bulkOut(pkt, pkt.size, timeoutMs)
        }
        if (written < 0) {
            throw IllegalStateException("USB bulkTransfer OUT 失败")
        }
    }

    private fun readPacketSkippingZlp(buf: ByteArray, maxLen: Int, timeoutMs: Int): Int {
        var retriedHalt = false
        for (zlpAttempt in 0 until 4) {
            val n = io.bulkIn(buf, maxLen, timeoutMs)
            if (n > 0) return n
            if (n == 0) continue
            if (!retriedHalt) {
                retriedHalt = true
                io.clearInEndpointHalt()
                continue
            }
            throw IllegalStateException("USB bulkTransfer IN 超时或端点断开")
        }
        throw IllegalStateException("USB 连续收到空包（ZLP）")
    }

    private fun receiveDataAndResponse(dataOut: OutputStream?, timeoutMs: Int): Int {
        val firstLen = readPacketSkippingZlp(headerBuf, epInMaxPacket, timeoutMs)
        if (firstLen < 12) {
            throw IllegalStateException("收到不完整的 PTP 容器头（$firstLen 字节）")
        }

        val totalLen = (
            (headerBuf[0].toLong() and 0xFFL) or
                ((headerBuf[1].toLong() and 0xFFL) shl 8) or
                ((headerBuf[2].toLong() and 0xFFL) shl 16) or
                ((headerBuf[3].toLong() and 0xFFL) shl 24)
            )
        val containerType = PtpBinary.readU16Le(headerBuf, 4)
        val code = PtpBinary.readU16Le(headerBuf, 6)

        if (containerType == PtpConstants.PTP_TYPE_RESPONSE) {
            return code
        }
        if (containerType != PtpConstants.PTP_TYPE_DATA) {
            throw IllegalStateException("意外的 PTP 容器类型：$containerType")
        }
        if (totalLen < 12L || totalLen > PtpConstants.MAX_PTP_PACKET_BYTES) {
            throw IllegalStateException("非法 PTP 数据长度：$totalLen")
        }

        val expectedBody = totalLen - 12L
        val firstBody = minOf((firstLen - 12).toLong(), expectedBody).toInt()
        if (firstBody > 0) {
            dataOut?.write(headerBuf, 12, firstBody)
        }

        // Rare case: tiny Data packet and trailing 12-byte Response arrived coalesced in one USB transfer.
        if (firstLen.toLong() >= totalLen + 12L) {
            val respOff = totalLen.toInt()
            val respType = PtpBinary.readU16Le(headerBuf, respOff + 4)
            val respCode = PtpBinary.readU16Le(headerBuf, respOff + 6)
            if (respType == PtpConstants.PTP_TYPE_RESPONSE) {
                return respCode
            }
        }

        var remaining = expectedBody - firstBody.toLong()
        val bodyChunkTimeoutMs = minOf(timeoutMs, 8000)
        var zeroReads = 0
        while (remaining > 0L) {
            val want = minOf(remaining, bulkChunkLimit.toLong()).toInt()
            var got = io.bulkIn(bulkChunkBuf, want, bodyChunkTimeoutMs)
            if (got < 0 &&
                bulkChunkLimit > PtpConstants.BULK_DATA_CHUNK_SAFE_BYTES &&
                want > PtpConstants.BULK_DATA_CHUNK_SAFE_BYTES
            ) {
                io.clearInEndpointHalt()
                bulkChunkLimit = PtpConstants.BULK_DATA_CHUNK_SAFE_BYTES
                val smallerWant = minOf(remaining, bulkChunkLimit.toLong()).toInt()
                got = io.bulkIn(bulkChunkBuf, smallerWant, bodyChunkTimeoutMs)
            }
            if (got < 0) {
                throw IllegalStateException("USB 读取 PTP 正文失败（剩余 $remaining 字节）")
            }
            if (got == 0) {
                zeroReads += 1
                if (zeroReads >= 2) {
                    throw IllegalStateException("PTP 数据流提前截断（缺失 $remaining 字节）")
                }
                continue
            }
            zeroReads = 0
            dataOut?.write(bulkChunkBuf, 0, got)
            remaining -= got.toLong()
        }

        val respLen = readPacketSkippingZlp(headerBuf, epInMaxPacket, timeoutMs)
        if (respLen < 12) {
            throw IllegalStateException("收到不完整的 PTP 响应包（$respLen 字节）")
        }
        val respType = PtpBinary.readU16Le(headerBuf, 4)
        val respCode = PtpBinary.readU16Le(headerBuf, 6)
        if (respType != PtpConstants.PTP_TYPE_RESPONSE) {
            throw IllegalStateException("期望 PTP Response，但收到类型 $respType")
        }
        return respCode
    }
}
