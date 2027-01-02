// Host test of the Android library on the Mac JVM (android/build.sh host-test): the same Kotlin wrapper and JNI
// bridge as the APK, over the engine built as a macOS cdylib.
//   HostTest MODEL_DIR FILE.wav [EXPECTED.txt] [--stream] [--speakers=SPK.campp16 [--speakers-expected=TEXT]]
//            [--english=en-es-it-pt.tzf]
// Prints the text and the time taken; with EXPECTED.txt (the output of `bin/tinydam transcribe`), fails unless the
// text is the same. With --speakers: the words labelled too (auto count), printed in turns as `tinydam transcribe
// --speakers auto` prints them; with --speakers-expected (that output, `--cpu`), fails unless they are the same. With
// --stream and --speakers the live session labels its commits and its finish has the final labels. With --english the
// English words are on (EXPECTED.txt then from `bin/tinydam transcribe --cpu --mix-words en-es-it-pt.tzf:en`), and
// the same recording is transcribed again with them off.
import dev.tinydam.TinyDam
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.system.exitProcess

class Wav(val pcm: ShortArray, val rate: Int)

// A RIFF WAV of 16-bit PCM, channels averaged to mono.
fun readWav(f: File): Wav {
    val b = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
    require(b.remaining() >= 12 && b.getInt(0) == 0x46464952 && b.getInt(8) == 0x45564157) { "$f: not a WAV file" }
    var p = 12
    var rate = 0
    var ch = 0
    var bits = 0
    while (p + 8 <= b.limit()) {
        val id = b.getInt(p)
        val n = b.getInt(p + 4)
        val body = p + 8
        if (id == 0x20746d66) { // "fmt "
            require(b.getShort(body).toInt() == 1) { "$f: not PCM" }
            ch = b.getShort(body + 2).toInt()
            rate = b.getInt(body + 4)
            bits = b.getShort(body + 14).toInt()
        } else if (id == 0x61746164) { // "data"
            require(bits == 16 && ch >= 1) { "$f: need 16-bit PCM" }
            val frames = minOf(n, b.limit() - body) / (2 * ch)
            val out = ShortArray(frames)
            for (i in 0 until frames) {
                var s = 0
                for (c in 0 until ch) s += b.getShort(body + 2 * (i * ch + c))
                out[i] = (s / ch).toShort()
            }
            return Wav(out, rate)
        }
        p = body + n + (n and 1)
    }
    error("$f: no data chunk")
}

// The words in turns, as `tinydam transcribe --speakers` writes text: "[Speaker k] words", a blank line between.
fun turnsText(ws: List<TinyDam.Word>): String {
    val sb = StringBuilder()
    var i = 0
    while (i < ws.size) {
        var j = i
        while (j < ws.size && ws[j].speaker == ws[i].speaker) j++
        if (i > 0) sb.append("\n")
        sb.append("[Speaker ${ws[i].speaker}] ").append(ws.subList(i, j).joinToString(" ") { it.text }).append("\n")
        i = j
    }
    return sb.toString()
}

fun flag(args: Array<String>, name: String): String? =
    args.firstOrNull { it.startsWith("--$name=") }?.substringAfter("=")

fun main(args: Array<String>) {
    val pos = args.filter { !it.startsWith("--") }
    if (pos.size < 2) {
        System.err.println("usage: HostTest MODEL_DIR FILE.wav [EXPECTED.txt] [--stream]")
        exitProcess(2)
    }
    println("version: ${TinyDam.version()}")
    val wav = readWav(File(pos[1]))
    val secs = wav.pcm.size.toDouble() / wav.rate
    val t0 = System.nanoTime()
    TinyDam.open(pos[0]).use { asr ->
        val tLoad = (System.nanoTime() - t0) / 1_000_000
        val spkModel = flag(args, "speakers")
        val english = flag(args, "english")
        if (english != null) asr.loadEnglish(english)
        val r = if (spkModel == null) asr.transcribe(wav.pcm, wav.rate) else {
            asr.loadSpeakers(spkModel)
            asr.transcribe(wav.pcm, wav.rate, TinyDam.SPEAKERS_AUTO)
        }
        println("text: ${r.text}")
        if (english != null) {
            println("english words: ${r.englishMillis} ms")
            asr.setEnglish(false)
            val off = asr.transcribe(wav.pcm, wav.rate)
            println("text without: ${off.text}")
            asr.setEnglish(true)
        }
        println("words: ${r.words.size}, first ${r.words.firstOrNull()}, last ${r.words.lastOrNull()}")
        println("load $tLoad ms, transcribe ${r.millis} ms, audio ${"%.2f".format(secs)} s, RTF ${"%.3f".format(r.millis / 1000.0 / secs)}")
        var ok = r.words.isNotEmpty() && r.words.all { it.end >= it.start } &&
            r.words.zipWithNext().all { (a, b) -> b.start >= a.start }
        if (!ok) System.err.println("FAIL: no words, or word times out of order")
        if (pos.size > 2) {
            val want = File(pos[2]).readText().trim()
            if (want == r.text.trim()) {
                println("match: same text as ${pos[2]}")
            } else {
                System.err.println("FAIL: text differs from ${pos[2]}\n want: $want\n  got: ${r.text}")
                ok = false
            }
        }
        if (spkModel != null) {
            val got = turnsText(r.words)
            print(got)
            println("speakers: ${r.turns.size} turns, ${r.words.map { it.speaker }.toSet().size} speakers, ${r.speakerMillis} ms")
            if (r.turns.isEmpty() || r.words.any { it.speaker < 1 } ||
                r.turns.any { it.end < it.start || it.speaker < 1 }) {
                System.err.println("FAIL: no turns, or a word without a speaker")
                ok = false
            }
            flag(args, "speakers-expected")?.let { f ->
                val want = File(f).readText().trim()
                if (want == got.trim()) println("match: same turns as $f")
                else {
                    System.err.println("FAIL: turns differ from $f\n want: $want\n  got: $got")
                    ok = false
                }
            }
        }
        if ("--stream" in args) {
            require(wav.rate == 16000) { "--stream needs 16 kHz audio" }
            val t1 = System.nanoTime()
            asr.streamBegin(if (spkModel != null) TinyDam.SPEAKERS_AUTO else TinyDam.SPEAKERS_OFF)
            val chunk = 5120
            var commits = 0
            var first = ""
            var provisional = 0
            var i = 0
            while (i < wav.pcm.size) {
                val ev = asr.streamFeed(wav.pcm.copyOfRange(i, minOf(i + chunk, wav.pcm.size)))
                commits += Regex("\"type\":\"commit\"").findAll(ev).count()
                provisional += Regex("\"speaker\":[1-9]").findAll(ev).count()
                if (first.isEmpty()) first = Regex("\"text\":\"([^\"]*)\"").find(ev)?.groupValues?.get(1) ?: ""
                i += chunk
            }
            println("stream: first word $first")
            val fin = asr.streamFinish()
            commits += Regex("\"type\":\"commit\"").findAll(fin).count()
            provisional += Regex("\"speaker\":[1-9]").findAll(fin).count()
            println("stream: $commits commits, ${(System.nanoTime() - t1) / 1_000_000} ms")
            if (spkModel != null) {
                val settled = "\"type\":\"speakers\"" in fin
                println("stream: $provisional commits with a provisional speaker, final labels ${if (settled) "yes" else "no"}")
                if (provisional == 0 || !settled) {
                    System.err.println("FAIL: the live session did not label its speakers")
                    ok = false
                }
            }
            if (commits == 0) {
                System.err.println("FAIL: the live session committed nothing")
                ok = false
            }
        }
        if (!ok) exitProcess(1)
    }
    println("ok")
}
