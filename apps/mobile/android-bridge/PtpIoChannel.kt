package dev.portraitcraft.mobile

import java.io.OutputStream
import java.util.Locale

/**
 * Hardware-independent USB PTP I/O channel so the entire PTP transport and every
 * camera brand adapter (Sony / Canon / Nikon / Fujifilm / Panasonic / Generic)
 * can be verified byte-for-byte on plain JVM without an Android device.
 */
interface PtpIoChannel {
    val epInMaxPacket: Int
    val initialBulkChunkLimit: Int
    val supportsInterrupt: Boolean

    fun bulkOut(data: ByteArray, length: Int, timeoutMs: Int): Int
    fun bulkIn(buffer: ByteArray, length: Int, timeoutMs: Int): Int
    fun interruptIn(buffer: ByteArray, length: Int, timeoutMs: Int): Int
    fun clearInEndpointHalt()
    fun clearOutEndpointHalt()
    fun sendPtpClassReset()
}

data class PtpDataResponse(
    val responseCode: Int,
    val data: ByteArray,
)

data class PtpEventPacket(
    val eventCode: Int,
    val transactionId: Int,
    val params: IntArray,
)

data class ParsedDeviceInfo(
    val manufacturer: String,
    val model: String,
    val deviceVersion: String = "",
    val serialNumber: String = "",
    val operations: Set<Int> = emptySet(),
    val events: Set<Int> = emptySet(),
    val deviceProperties: Set<Int> = emptySet(),
    val captureFormats: Set<Int> = emptySet(),
    val imageFormats: Set<Int> = emptySet(),
)

/** Null sink for draining filtered-out RAW/JPEG captures from camera SDRAM without disk/RAM overhead. */
class NullOutputStream : OutputStream() {
    override fun write(b: Int) {}
    override fun write(b: ByteArray, off: Int, len: Int) {}
}

/** ISO 15740 + vendor extension operation, event, property, and format constants (libgphoto2 aligned). */
object PtpConstants {
    // Vendor IDs (decimal)
    const val VENDOR_SONY = 0x054C      // 1356
    const val VENDOR_CANON = 0x04A9     // 1193
    const val VENDOR_NIKON = 0x04B0     // 1200
    const val VENDOR_FUJIFILM = 0x04CB  // 1227
    const val VENDOR_PANASONIC = 0x04DA // 1242
    const val VENDOR_OLYMPUS = 0x07B4   // 1972
    const val VENDOR_RICOH = 0x05CA     // 1482
    const val VENDOR_LEICA_A = 0x1A98   // 6808
    const val VENDOR_LEICA_B = 0x1993   // 6547
    const val VENDOR_HASSELBLAD = 0x270A // 9994
    const val VENDOR_SIGMA = 0x0586     // 1414

    val KNOWN_CAMERA_VENDOR_IDS = setOf(
        VENDOR_SONY,
        VENDOR_CANON,
        VENDOR_NIKON,
        VENDOR_FUJIFILM,
        VENDOR_PANASONIC,
        VENDOR_OLYMPUS,
        VENDOR_RICOH,
        VENDOR_LEICA_A,
        VENDOR_LEICA_B,
        VENDOR_HASSELBLAD,
        VENDOR_SIGMA,
    )

    const val BULK_DATA_CHUNK_HIGH_BYTES = 65536
    const val BULK_DATA_CHUNK_SAFE_BYTES = 16384
    const val MAX_PTP_PACKET_BYTES = 256L * 1024L * 1024L

    // PTP Container Types (ISO 15740)
    const val PTP_TYPE_COMMAND = 1
    const val PTP_TYPE_DATA = 2
    const val PTP_TYPE_RESPONSE = 3
    const val PTP_TYPE_EVENT = 4

    // Standard PTP Operation Codes
    const val OP_GET_DEVICE_INFO = 0x1001
    const val OP_OPEN_SESSION = 0x1002
    const val OP_CLOSE_SESSION = 0x1003
    const val OP_GET_STORAGE_IDS = 0x1004
    const val OP_GET_OBJECT_HANDLES = 0x1007
    const val OP_GET_OBJECT_INFO = 0x1008
    const val OP_GET_OBJECT = 0x1009
    const val OP_INITIATE_CAPTURE = 0x100E
    const val OP_GET_DEVICE_PROP_DESC = 0x1014
    const val OP_GET_DEVICE_PROP_VALUE = 0x1015
    const val OP_SET_DEVICE_PROP_VALUE = 0x1016

    // Standard PTP Event Codes
    const val EV_OBJECT_ADDED = 0x4002
    const val EV_CAPTURE_COMPLETE = 0x400D

    // Standard PTP Response Codes
    const val RC_OK = 0x2001
    const val RC_GENERAL_ERROR = 0x2002
    const val RC_OPERATION_NOT_SUPPORTED = 0x2005
    const val RC_INVALID_OBJECT_HANDLE = 0x2009
    const val RC_ACCESS_DENIED = 0x200F
    const val RC_DEVICE_BUSY = 0x2019
    const val RC_SESSION_ALREADY_OPEN = 0x201E

    // Sony SDIO Vendor Extension
    const val OP_SONY_SDIO_CONNECT = 0x9201
    const val OP_SONY_SDIO_GET_EXT_DEVICE_INFO = 0x9202
    const val OP_SONY_SDIO_CONTROL_DEVICE = 0x9207
    const val OP_SONY_SDIO_GET_ALL_EXT_PROP_INFO = 0x9209
    const val SONY_PROTOCOL_2_00 = 0x00C8
    const val SONY_PROTOCOL_3_00 = 0x012C
    val HANDLE_SONY_CAPTURED_IMAGE: Int = 0xFFFFC001.toInt()
    val HANDLE_SONY_LIVE_VIEW: Int = 0xFFFFC002.toInt()
    const val PROP_SONY_OBJECT_IN_MEMORY = 0xD215
    const val PROP_SONY_LIVE_VIEW_STATUS = 0xD221
    const val CTRL_SONY_SHUTTER_HALF = 0xD2C1
    const val CTRL_SONY_SHUTTER_FULL = 0xD2C2

    // Canon EOS Vendor Extension (libgphoto2 camlibs/ptp2/ptp.h)
    const val OP_CANON_GET_PARTIAL_OBJECT_EX = 0x9107
    const val OP_CANON_REMOTE_RELEASE = 0x910F
    const val OP_CANON_SET_DEVICE_PROP_VALUE_EX = 0x9110
    const val OP_CANON_SET_REMOTE_MODE = 0x9114
    const val OP_CANON_SET_EVENT_MODE = 0x9115
    const val OP_CANON_GET_EVENT = 0x9116
    const val OP_CANON_TRANSFER_COMPLETE = 0x9117
    const val OP_CANON_CANCEL_TRANSFER = 0x9118
    const val OP_CANON_REMOTE_RELEASE_ON = 0x9128
    const val OP_CANON_REMOTE_RELEASE_OFF = 0x9129
    const val OP_CANON_GET_VIEWFINDER_DATA = 0x9153
    const val PROP_CANON_CAPTURE_DESTINATION = 0xD11C
    const val PROP_CANON_EVF_OUTPUT_DEVICE = 0xD1B0
    const val PROP_CANON_EVF_MODE = 0xD1B3
    const val EV_CANON_DIR_ITEM_CREATED = 0xC181
    const val EV_CANON_DIR_ITEM_REQUEST_TRANSFER = 0xC186
    const val EV_CANON_DIR_ITEM_CREATED_DT = 0xC1A7
    const val EV_CANON_DIR_ITEM_REQUEST_TRANSFER_DT = 0xC1A9
    const val RC_CANON_OBJECT_NOT_READY = 0xA102

    // Nikon MTP / PTP Vendor Extension
    const val OP_NIKON_GET_EVENT = 0x90C7
    const val OP_NIKON_DEVICE_READY = 0x90C8
    const val OP_NIKON_START_LIVE_VIEW = 0x9201
    const val OP_NIKON_END_LIVE_VIEW = 0x9202
    const val OP_NIKON_GET_LIVE_VIEW_IMG = 0x9203
    const val OP_NIKON_INITIATE_CAPTURE_REC_IN_MEDIA = 0x9207
    const val EV_NIKON_OBJECT_ADDED_IN_SDRAM = 0xC101
    const val EV_NIKON_CAPTURE_COMPLETE_REC_IN_SDRAM = 0xC102
    val HANDLE_NIKON_SDRAM_DEFAULT: Int = 0xFFFF0001.toInt()
    const val RC_NIKON_NOT_IN_LIVE_VIEW = 0xA004
    const val RC_INVALID_PARAMETER = 0x201D

    // Fujifilm Tether Vendor Extension
    const val OP_FUJI_GET_EVENTS = 0x900C
    const val OP_FUJI_GET_LIVE_VIEW = 0x902C
    const val PROP_FUJI_PRIORITY_MODE = 0xD207
    const val PROP_FUJI_OBJECT_IN_MEMORY = 0xD212
    const val PROP_FUJI_CAPTURE_READY = 0xD222
    const val PROP_FUJI_IMAGE_DESTINATION = 0xD21C

    // Panasonic Lumix Tether Vendor Extension
    const val OP_PANASONIC_GET_EVENT = 0x9101
    const val OP_PANASONIC_GET_STATUS = 0x9102
    const val OP_PANASONIC_TRIGGER_SHUTTER = 0x9403
    const val OP_PANASONIC_GET_LIVE_VIEW = 0x9404

    // Object Format Codes
    const val OFC_UNDEFINED = 0x3000
    const val OFC_ASSOCIATION = 0x3001
    const val OFC_NIKON_NEF = 0x3800
    const val OFC_EXIF_JPEG = 0x3801
    const val OFC_TIFF_EP = 0x3802
    const val OFC_BMP = 0x3804
    const val OFC_PNG = 0x380B
    const val OFC_TIFF = 0x380D
    const val OFC_HEIF = 0x3812
    const val OFC_SONY_ARW = 0xB101
    const val OFC_CANON_CR2 = 0xB103
    const val OFC_CANON_CR3 = 0xB108
    const val OFC_FUJI_RAF = 0xF802

    val RAW_EXTENSIONS = setOf(
        ".arw", ".srf", ".sr2", ".cr2", ".cr3", ".nef", ".nrw",
        ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw", ".3fr", ".iiq",
    )
    val RASTER_EXTENSIONS = setOf(
        ".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif",
    )

    fun brandNameForVendor(vendorId: Int, manufacturer: String = ""): String {
        val m = manufacturer.lowercase(Locale.US)
        return when {
            vendorId == VENDOR_SONY || m.contains("sony") -> "sony"
            vendorId == VENDOR_CANON || m.contains("canon") -> "canon"
            vendorId == VENDOR_NIKON || m.contains("nikon") -> "nikon"
            vendorId == VENDOR_FUJIFILM || m.contains("fuji") -> "fujifilm"
            vendorId == VENDOR_PANASONIC || m.contains("panasonic") || m.contains("lumix") -> "panasonic"
            vendorId == VENDOR_LEICA_A || vendorId == VENDOR_LEICA_B || m.contains("leica") -> "leica"
            vendorId == VENDOR_OLYMPUS || m.contains("olympus") || m.contains("om digital") -> "olympus"
            vendorId == VENDOR_RICOH || m.contains("ricoh") || m.contains("pentax") -> "ricoh"
            vendorId == VENDOR_HASSELBLAD || m.contains("hasselblad") -> "hasselblad"
            vendorId == VENDOR_SIGMA || m.contains("sigma") -> "sigma"
            else -> "generic"
        }
    }

    fun menuSetupTipForBrand(brand: String): String = when (brand) {
        "sony" -> "请在相机 MENU → 网络/设置 →【PC 遥控功能】设为【开】，保存目的地选【电脑+拍摄装置】。"
        "canon" -> "请退出相机回放与菜单画面、保持拍照档并关闭机身内置 Wi-Fi，插线后按快门即可边拍边传。"
        "nikon" -> "请保持相机处于拍照档（M/A/S/P）且退出回放界面，插线即可触发事件边拍边传与实时取景。"
        "fujifilm" -> "请在相机菜单【设置 → 连接设置 → USB 联机拍摄】选【USB 联机拍摄自动/固定】后重新插线。"
        "panasonic" -> "请在相机菜单【设置 → USB → USB 模式】选择【PC (Tether)】后重新插线。"
        else -> "请将相机 USB 连接模式设为【PTP / MTP / 电脑联机】并退出相册回放模式。"
    }
}

/** Shared little-endian PTP binary decoding & JPEG frame slicing utilities. */
object PtpBinary {
    data class U16ArrayResult(val values: IntArray, val nextOffset: Int)
    data class StringResult(val value: String, val nextOffset: Int)

    fun readU16Le(buf: ByteArray, off: Int): Int {
        return (buf[off].toInt() and 0xFF) or ((buf[off + 1].toInt() and 0xFF) shl 8)
    }

    fun readU32Le(buf: ByteArray, off: Int): Int {
        return (buf[off].toInt() and 0xFF) or
            ((buf[off + 1].toInt() and 0xFF) shl 8) or
            ((buf[off + 2].toInt() and 0xFF) shl 16) or
            ((buf[off + 3].toInt() and 0xFF) shl 24)
    }

    fun writeU16Le(buf: ByteArray, off: Int, value: Int) {
        buf[off] = (value and 0xFF).toByte()
        buf[off + 1] = ((value ushr 8) and 0xFF).toByte()
    }

    fun writeU32Le(buf: ByteArray, off: Int, value: Int) {
        buf[off] = (value and 0xFF).toByte()
        buf[off + 1] = ((value ushr 8) and 0xFF).toByte()
        buf[off + 2] = ((value ushr 16) and 0xFF).toByte()
        buf[off + 3] = ((value ushr 24) and 0xFF).toByte()
    }

    fun u32LeBytes(vararg values: Int): ByteArray {
        val out = ByteArray(values.size * 4)
        for (i in values.indices) {
            writeU32Le(out, i * 4, values[i])
        }
        return out
    }

    fun readU16Array(data: ByteArray, offset: Int): U16ArrayResult {
        if (offset + 4 > data.size) return U16ArrayResult(IntArray(0), data.size)
        val count = readU32Le(data, offset)
        var off = offset + 4
        if (count <= 0 || count > 65536 || off + count * 2 > data.size) {
            return U16ArrayResult(IntArray(0), minOf(data.size, off))
        }
        val arr = IntArray(count)
        for (i in 0 until count) {
            arr[i] = readU16Le(data, off)
            off += 2
        }
        return U16ArrayResult(arr, off)
    }

    fun readU32Array(data: ByteArray, offset: Int): IntArray {
        if (offset + 4 > data.size) return IntArray(0)
        val count = readU32Le(data, offset)
        val start = offset + 4
        if (count <= 0 || count > 262144 || start + count.toLong() * 4L > data.size.toLong()) {
            return IntArray(0)
        }
        val arr = IntArray(count)
        var pos = start
        for (i in 0 until count) {
            arr[i] = readU32Le(data, pos)
            pos += 4
        }
        return arr
    }

    fun skipPtpString(data: ByteArray, offset: Int): Int {
        if (offset >= data.size) return data.size
        val numChars = data[offset].toInt() and 0xFF
        return minOf(data.size, offset + 1 + numChars * 2)
    }

    fun readPtpStringWithOffset(data: ByteArray, offset: Int): StringResult {
        if (offset >= data.size) return StringResult("", data.size)
        val numChars = data[offset].toInt() and 0xFF
        val start = offset + 1
        val end = minOf(data.size, start + numChars * 2)
        if (numChars <= 0) return StringResult("", end)
        val sb = StringBuilder(numChars)
        var pos = start
        while (pos + 1 < end) {
            val ch = readU16Le(data, pos)
            if (ch != 0) sb.append(ch.toChar())
            pos += 2
        }
        return StringResult(sb.toString(), end)
    }

    fun readPtpStringAt(data: ByteArray, offset: Int): String {
        return readPtpStringWithOffset(data, offset).value
    }

    fun readNullTerminatedAscii(data: ByteArray, offset: Int, maxOffset: Int): String {
        val end = minOf(data.size, maxOffset)
        if (offset >= end) return ""
        var pos = offset
        while (pos < end && data[pos].toInt() != 0) {
            pos += 1
        }
        return String(data, offset, pos - offset, Charsets.UTF_8).trim()
    }

    fun skipPtpValue(data: ByteArray, offset: Int, dataType: Int): Int? {
        if (offset > data.size) return null
        val elemSize = when (dataType and 0x3FFF) {
            0x0001, 0x0002 -> 1
            0x0003, 0x0004 -> 2
            0x0005, 0x0006 -> 4
            0x0007, 0x0008 -> 8
            0x0009, 0x000A -> 16
            else -> -1
        }
        if ((dataType and 0x4000) != 0 && elemSize > 0) {
            if (offset + 4 > data.size) return null
            val count = readU32Le(data, offset)
            if (count < 0 || count > 65536) return null
            val end = offset + 4 + count * elemSize
            return if (end <= data.size) end else null
        }
        if (dataType == 0xFFFF) {
            val end = skipPtpString(data, offset)
            return if (end <= data.size) end else null
        }
        if (elemSize <= 0) return null
        val end = offset + elemSize
        return if (end <= data.size) end else null
    }

    /**
     * Extract embedded JPEG frame (SOI 0xFF 0xD8 0xFF ... EOI 0xFF 0xD9) from vendor Live View blobs.
     * Works consistently across Nikon (128B / 384B / 512B headers), Canon EOS, Fujifilm, and Panasonic.
     */
    fun extractEmbeddedJpeg(data: ByteArray, maxHeaderScan: Int = 2048): ByteArray? {
        if (data.size < 16) return null
        val limit = minOf(data.size - 3, maxHeaderScan)
        var start = -1
        for (i in 0 until limit) {
            if ((data[i].toInt() and 0xFF) == 0xFF &&
                (data[i + 1].toInt() and 0xFF) == 0xD8 &&
                (data[i + 2].toInt() and 0xFF) == 0xFF
            ) {
                start = i
                break
            }
        }
        if (start < 0) return null

        // Scan backward for EOI 0xFF 0xD9 so trailing vendor metadata does not corrupt decoders.
        var end = data.size
        var j = data.size - 2
        while (j > start + 16) {
            if ((data[j].toInt() and 0xFF) == 0xFF && (data[j + 1].toInt() and 0xFF) == 0xD9) {
                end = j + 2
                break
            }
            j -= 1
        }
        return if (end - start >= 32) data.copyOfRange(start, end) else null
    }

    fun parseDeviceInfo(data: ByteArray): ParsedDeviceInfo {
        if (data.size < 12) return ParsedDeviceInfo("", "")
        var off = 0
        return try {
            off += 8 // StandardVersion(u16) + VendorExtID(u32) + VendorExtVersion(u16)
            off = skipPtpString(data, off) // VendorExtDesc
            off += 2 // FunctionalMode(u16)
            val ops = readU16Array(data, off)
            off = ops.nextOffset
            val events = readU16Array(data, off)
            off = events.nextOffset
            val props = readU16Array(data, off)
            off = props.nextOffset
            val captureFmts = readU16Array(data, off)
            off = captureFmts.nextOffset
            val imageFmts = readU16Array(data, off)
            off = imageFmts.nextOffset
            val manufacturer = readPtpStringWithOffset(data, off)
            off = manufacturer.nextOffset
            val model = readPtpStringWithOffset(data, off)
            off = model.nextOffset
            val devVer = readPtpStringWithOffset(data, off)
            off = devVer.nextOffset
            val serial = readPtpStringWithOffset(data, off)
            ParsedDeviceInfo(
                manufacturer = manufacturer.value.trim(),
                model = model.value.trim(),
                deviceVersion = devVer.value.trim(),
                serialNumber = serial.value.trim(),
                operations = ops.values.toHashSet(),
                events = events.values.toHashSet(),
                deviceProperties = props.values.toHashSet(),
                captureFormats = captureFmts.values.toHashSet(),
                imageFormats = imageFmts.values.toHashSet(),
            )
        } catch (_: Exception) {
            ParsedDeviceInfo("", "")
        }
    }
}
