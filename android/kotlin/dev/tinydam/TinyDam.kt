package dev.tinydam

import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * tinydam: Arabic speech to text, on the device. One engine per instance, loaded from a folder holding `ar.tzf`
 * and `silero_vad.onnx`. The text is Arabic in logical order: show it right to left.
 *
 * The engine is pinned to the thread that created it, so every call runs on this instance's own worker thread;
 * the methods block until the engine answers. Call them off the UI thread. Close it when done.
 */
class TinyDam private constructor(private val worker: ExecutorService, private var handle: Long) : AutoCloseable {

    /** A word and its place in the audio, in seconds; its speaker (1..) when speakers were on, else 0. */
    data class Word(val text: String, val start: Float, val end: Float, val speaker: Int = 0)

    /** A speaker turn: from [start] to [end] seconds, one [speaker] (1..). */
    data class Turn(val start: Float, val end: Float, val speaker: Int)

    /**
     * A transcription: the words joined with spaces, the words, and the time the engine took. With speakers on,
     * the speaker turns and the time of the speaker pass (part of [millis]).
     */
    data class Result(
        val text: String,
        val words: List<Word>,
        val millis: Long,
        val turns: List<Turn> = emptyList(),
        val speakerMillis: Long = 0,
        val englishMillis: Long = 0,
    )

    /**
     * Load the speaker model (campplus-16k-common-advanced.campp16, 14 MB) from [path], once, before a
     * [transcribe] or [streamBegin] with speakers on. Throws IllegalStateException with the reason if it cannot.
     */
    fun loadSpeakers(path: String) = onWorker { nativeLoadSpeakers(live(), path) }

    /**
     * English words inside Arabic sentences, as `tinydam transcribe --mix-words`: load the second model
     * (en-es-it-pt.tzf, 37 MB) from [path], with its language [lang], once; on from then on. The Arabic text stays as
     * it is where the Arabic model heard no other language. Throws IllegalStateException with the reason if it cannot.
     */
    fun loadEnglish(path: String, lang: String = "en") = onWorker { nativeLoadMix(live(), path, lang) }

    /** English words off or on again for the next [transcribe] calls (on needs [loadEnglish]). */
    fun setEnglish(on: Boolean) = onWorker { nativeMixEnable(live(), on) }

    /**
     * Transcribe a whole recording: mono 16-bit samples at [sampleRate] (16000 best; others are resampled).
     * [speakers]: [SPEAKERS_OFF], [SPEAKERS_AUTO] (the count found from the audio) or a count 1..12, as
     * `tinydam transcribe --speakers`; on needs [loadSpeakers].
     */
    fun transcribe(
        pcm: ShortArray,
        sampleRate: Int = 16000,
        speakers: Int = SPEAKERS_OFF,
    ): Result = onWorker {
        val t0 = System.nanoTime()
        val text = nativeTranscribe(live(), pcm, sampleRate, speakers)
        val ws = nativeWords(handle)
        val ts = nativeTimes(handle)
        val sp = nativeSpeakers(handle)
        val words = ws.indices.map { Word(ws[it], ts[2 * it], ts[2 * it + 1], sp.getOrElse(it) { 0 }) }
        val tr = nativeTurns(handle)
        val turns = (0 until tr.size / 3).map { Turn(tr[3 * it], tr[3 * it + 1], tr[3 * it + 2].toInt()) }
        Result(
            text, words, (System.nanoTime() - t0) / 1_000_000, turns, nativeSpeakersMs(handle).toLong(),
            nativeMixMs(handle).toLong(),
        )
    }

    /** The last transcription's words as the engine's JSON ([{"text","start","end"}, ...]). */
    fun wordsJson(): String = onWorker { nativeWordsJson(live()) }

    /**
     * Live decoding: [streamBegin], then [streamFeed] 16 kHz mono chunks (about 0.3 s each), then [streamFinish].
     * Feed and finish return the new events as a JSON array of TinyASR's shapes (`partial` with `open` and `tail`
     * words, `commit` with `words`); the full passes decode greedily, as `tinydam live --cpu`. With [speakers] on (needs [loadSpeakers]) each commit has a provisional `speaker`, and the finish events end
     * with `{"type":"speakers","labels":[..]}`, the final speaker of every committed word.
     */
    fun streamBegin(speakers: Int = SPEAKERS_OFF) = onWorker { nativeStreamBegin(live(), speakers) }

    fun streamFeed(pcm16k: ShortArray): String = onWorker { nativeStreamFeed(live(), pcm16k) }

    fun streamFinish(): String = onWorker { nativeStreamFinish(live()) }

    override fun close() {
        if (worker.isShutdown) return
        try {
            onWorker {
                if (handle != 0L) nativeClose(handle)
                handle = 0L
                nativeThreadExit()
            }
        } finally {
            worker.shutdown()
        }
    }

    private fun live(): Long {
        check(handle != 0L) { "TinyDam is closed" }
        return handle
    }

    private fun <T> onWorker(f: () -> T): T = call(worker, f)

    companion object {
        /** Speakers off, or the count found from the audio; 1..12 asks for that many. */
        const val SPEAKERS_OFF = -1
        const val SPEAKERS_AUTO = 0

        init {
            System.loadLibrary("tinydam")
            System.loadLibrary("tinydam_jni")
        }

        /** The engine's version and ABI, e.g. "tinydam 0.1.0 abi 3". */
        @JvmStatic
        fun version(): String = nativeVersion()

        /** Load the engine from [modelDir]; throws IllegalStateException with the reason if it cannot. */
        @JvmStatic
        fun open(modelDir: String): TinyDam {
            val w = Executors.newSingleThreadExecutor { r -> Thread(r, "tinydam").apply { isDaemon = true } }
            try {
                return TinyDam(w, call(w) { nativeOpen(modelDir) })
            } catch (e: Throwable) {
                w.shutdown()
                throw e
            }
        }

        private fun <T> call(w: ExecutorService, f: () -> T): T =
            try {
                w.submit(Callable { f() }).get()
            } catch (e: ExecutionException) {
                throw e.cause ?: e
            }

        @JvmStatic private external fun nativeVersion(): String
        @JvmStatic private external fun nativeOpen(dir: String): Long
        @JvmStatic private external fun nativeClose(h: Long)
        @JvmStatic private external fun nativeThreadExit()
        @JvmStatic private external fun nativeTranscribe(h: Long, pcm: ShortArray, rate: Int, speakers: Int): String
        @JvmStatic private external fun nativeLoadSpeakers(h: Long, path: String)
        @JvmStatic private external fun nativeSpeakers(h: Long): IntArray
        @JvmStatic private external fun nativeTurns(h: Long): FloatArray
        @JvmStatic private external fun nativeSpeakersMs(h: Long): Double
        @JvmStatic private external fun nativeWords(h: Long): Array<String>
        @JvmStatic private external fun nativeTimes(h: Long): FloatArray
        @JvmStatic private external fun nativeWordsJson(h: Long): String
        @JvmStatic private external fun nativeLoadMix(h: Long, path: String, lang: String)
        @JvmStatic private external fun nativeMixEnable(h: Long, on: Boolean)
        @JvmStatic private external fun nativeMixMs(h: Long): Double
        @JvmStatic private external fun nativeStreamBegin(h: Long, speakers: Int)
        @JvmStatic private external fun nativeStreamFeed(h: Long, pcm: ShortArray): String
        @JvmStatic private external fun nativeStreamFinish(h: Long): String
    }
}
