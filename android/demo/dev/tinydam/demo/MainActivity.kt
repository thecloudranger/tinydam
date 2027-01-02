package dev.tinydam.demo

import android.Manifest
import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaRecorder
import android.net.Uri
import android.os.Bundle
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.text.style.StyleSpan
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import dev.tinydam.TinyDam
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors

/**
 * One screen: pick an audio file or record 20 s, see the Arabic text (right to left) and the time taken, with
 * speaker labels when Speakers is on, and English words inside the Arabic when English words is on.
 *
 * The model folder (ar.tzf, silero_vad.onnx, for speakers campplus-16k-common-advanced.campp16, for English words
 * en-es-it-pt.tzf) is pushed with adb into getExternalFilesDir(null)/model (android/README.md). For tests without
 * taps: `am start -n <pkg>/.MainActivity --es wav <path> [--es speakers auto|2|off] [--es english on|off]`
 * transcribes that file and logs the text, the turns and the timing under the tag DamDemo.
 */
class MainActivity : Activity() {
    private val bg = Executors.newSingleThreadExecutor()
    private var asr: TinyDam? = null
    /** TinyDam.SPEAKERS_OFF, SPEAKERS_AUTO or a count */
    @Volatile private var speakers = TinyDam.SPEAKERS_OFF
    private var spkLoaded = false
    @Volatile private var english = false
    @Volatile private var snap: String? = null
    private var enLoaded = false
    @Volatile private var last: Pair<ShortArray, Int>? = null
    private lateinit var status: TextView
    private lateinit var timing: TextView
    private lateinit var out: TextView
    private lateinit var copy: Button
    private lateinit var spkButtons: List<Pair<Button, Int>>
    private lateinit var enButtons: List<Pair<Button, Boolean>>
    private lateinit var actions: List<Button>

    private val modelDir: File get() = File(getExternalFilesDir(null), "model")
    private val spkModel: File get() = File(modelDir, SPK_MODEL)
    private val enModel: File get() = File(modelDir, EN_MODEL)

    private fun dp(v: Int) =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()

    private fun box(fill: Int, stroke: Int = fill) = GradientDrawable().apply {
        cornerRadius = dp(14).toFloat()
        setColor(fill)
        setStroke(dp(1), stroke)
    }

    private fun button(label: String, fill: Int, ink: Int) = Button(this).apply {
        text = label
        isAllCaps = false
        textSize = 17f
        setTextColor(ink)
        background = box(fill, LINE)
        stateListAnimator = null
        setPadding(dp(12), dp(12), dp(12), dp(12))
    }

    /** The text view: Arabic, right to left, the paragraph starting at the right, in the system's Arabic font. */
    private fun textView() = TextView(this).apply {
        textSize = 22f
        setTextColor(CREAM)
        setHintTextColor(FAINT)
        setLineSpacing(0f, 1.3f)
        setTextIsSelectable(true)
        layoutDirection = View.LAYOUT_DIRECTION_RTL
        textDirection = View.TEXT_DIRECTION_RTL
        textAlignment = View.TEXT_ALIGNMENT_VIEW_START
        gravity = Gravity.START or Gravity.TOP
        textLocale = java.util.Locale("ar")
        background = box(SURFACE, LINE)
        setPadding(dp(16), dp(14), dp(16), dp(14))
        minHeight = dp(160)
        hint = "يظهر النص هنا."
    }

    /**
     * The text as the text view draws it, into files/<name>.png, 1080 px wide (`--es snap <name>`: a look at the
     * layout, right to left with Latin words inside, without the screen).
     */
    private fun snapshot(text: CharSequence, line: String, name: String) {
        val v = textView().apply { this.text = text }
        val t = TextView(this).apply { this.text = line; textSize = 16f; typeface = Typeface.DEFAULT_BOLD; setTextColor(LIGHT) }
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(BG)
            setPadding(dp(20), dp(20), dp(20), dp(20))
            addView(t)
            addView(View(context), LinearLayout.LayoutParams(1, dp(10)))
            addView(v)
        }
        val w = 1080
        col.measure(View.MeasureSpec.makeMeasureSpec(w, View.MeasureSpec.EXACTLY), View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED))
        col.layout(0, 0, w, col.measuredHeight)
        val bmp = android.graphics.Bitmap.createBitmap(w, col.measuredHeight, android.graphics.Bitmap.Config.ARGB_8888)
        col.draw(android.graphics.Canvas(bmp))
        File(getExternalFilesDir(null), "$name.png").outputStream().use { bmp.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, it) }
        Log.i(TAG, "snap $name.png")
    }

    private fun row(vararg vs: View) = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        vs.forEachIndexed { i, v ->
            addView(v, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                if (i > 0) marginStart = dp(10)
            })
        }
    }

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        @Suppress("DEPRECATION")
        window.statusBarColor = BG
        @Suppress("DEPRECATION")
        window.navigationBarColor = BG
        // the دم logo (site/brand/logo-dark.png), drawn for dark pages
        val title = ImageView(this).apply {
            setImageResource(resources.getIdentifier("logo", "drawable", packageName))
            adjustViewBounds = true
            scaleType = ImageView.ScaleType.FIT_START
            contentDescription = "tinydam"
        }
        val sub = TextView(this).apply {
            text = "Arabic speech to text, on this phone."
            textSize = 14f
            setTextColor(MUTED)
        }
        val subAr = TextView(this).apply {
            text = "تفريغ الكلام العربي إلى نص، على هذا الهاتف"
            textSize = 15f
            setTextColor(MUTED)
            textDirection = View.TEXT_DIRECTION_RTL
            textLocale = java.util.Locale("ar")
        }
        val pick = button("Pick audio", RED, CREAM)
        val rec = button("Record 20 s", RED, CREAM)
        copy = button("Copy", SURFACE, CREAM)
        spkButtons = listOf(
            button("Off", SURFACE, CREAM) to TinyDam.SPEAKERS_OFF,
            button("Auto", SURFACE, CREAM) to TinyDam.SPEAKERS_AUTO,
            button("2", SURFACE, CREAM) to 2,
            button("3", SURFACE, CREAM) to 3,
        )
        val spkLabel = TextView(this).apply {
            text = "Speakers"
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(MUTED)
        }
        enButtons = listOf(button("Off", SURFACE, CREAM) to false, button("On", SURFACE, CREAM) to true)
        val enLabel = TextView(this).apply {
            text = "English words"
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(MUTED)
        }
        actions = listOf(pick, rec) + spkButtons.map { it.first } + enButtons.map { it.first }
        status = TextView(this).apply { textSize = 14f; setTextColor(MUTED) }
        timing = TextView(this).apply { textSize = 16f; typeface = Typeface.DEFAULT_BOLD; setTextColor(LIGHT) }
        out = textView()
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(28), dp(20), dp(28))
            fun gap(h: Int) = addView(View(context), LinearLayout.LayoutParams(1, dp(h)))
            addView(title, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(52))); gap(8)
            addView(sub); gap(2)
            addView(subAr); gap(20)
            addView(row(pick, rec)); gap(14)
            addView(spkLabel); gap(6)
            addView(row(*spkButtons.map { it.first }.toTypedArray())); gap(14)
            addView(enLabel); gap(6)
            addView(row(*enButtons.map { it.first }.toTypedArray(), View(context), View(context))); gap(16)
            addView(status); gap(4)
            addView(timing); gap(10)
            addView(out); gap(12)
            addView(copy, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { gravity = Gravity.END })
        }
        setContentView(ScrollView(this).apply {
            setBackgroundColor(BG)
            isFillViewport = true
            fitsSystemWindows = true
            addView(col)
        })
        // the page's own dark colours: no recolouring by the system's dark mode for apps (Samsung)
        if (android.os.Build.VERSION.SDK_INT >= 29) window.decorView.isForceDarkAllowed = false

        pick.setOnClickListener {
            startActivityForResult(
                Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("audio/*"), PICK
            )
        }
        rec.setOnClickListener {
            if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), MIC)
            } else record()
        }
        spkButtons.forEach { (b, n) -> b.setOnClickListener { setSpeakers(n) } }
        enButtons.forEach { (b, on) -> b.setOnClickListener { setEnglish(on) } }
        copy.setOnClickListener {
            val t = out.text?.toString().orEmpty()
            if (t.isNotEmpty()) {
                (getSystemService(CLIPBOARD_SERVICE) as ClipboardManager)
                    .setPrimaryClip(ClipData.newPlainText("tinydam", t))
                Toast.makeText(this, "Copied", Toast.LENGTH_SHORT).show()
            }
        }
        paintSpeakers()
        paintEnglish()
        status.text = if (File(modelDir, "ar.tzf").canRead()) "Ready. ${TinyDam.version()}"
        else "No model yet. Push it to $modelDir (see android/README.md)."
        handleDebug(intent)
    }

    override fun onNewIntent(i: Intent) {
        super.onNewIntent(i)
        handleDebug(i)
    }

    /** `--es wav <path> [--es speakers auto|N|off] [--es english on|off]`: transcribe that file, log the result. */
    private fun handleDebug(i: Intent?) {
        val path = i?.getStringExtra("wav") ?: return
        i.getStringExtra("speakers")?.let {
            speakers = if (it == "auto") TinyDam.SPEAKERS_AUTO else it.toIntOrNull()?.takeIf { n -> n in 1..12 }
                ?: TinyDam.SPEAKERS_OFF
        }
        i.getStringExtra("english")?.let { english = it == "on" }
        snap = i.getStringExtra("snap")
        paintSpeakers()
        paintEnglish()
        work("reading $path") { decode(File(path).readBytes(), Uri.fromFile(File(path))) }
    }

    private fun setSpeakers(n: Int) {
        if (n == speakers) return
        speakers = n
        paintSpeakers()
        last?.let { pr -> work("writing it again") { pr } }
    }

    private fun setEnglish(on: Boolean) {
        if (on == english) return
        english = on
        paintEnglish()
        last?.let { pr -> work("writing it again") { pr } }
    }

    private fun paintEnglish() {
        enButtons.forEach { (b, v) ->
            val on = v == english
            b.background = box(if (on) CREAM else SURFACE, if (on) CREAM else LINE)
            b.setTextColor(if (on) INK else CREAM)
        }
    }

    private fun paintSpeakers() {
        spkButtons.forEach { (b, n) ->
            val on = n == speakers
            b.background = box(if (on) CREAM else SURFACE, if (on) CREAM else LINE)
            b.setTextColor(if (on) INK else CREAM)
        }
    }

    /** The words in turns: "المتحدث k:" and that speaker's words, a blank line between turns (as the page writes them). */
    private fun turns(ws: List<TinyDam.Word>): List<Pair<Int, String>> {
        val out = ArrayList<Pair<Int, String>>()
        var i = 0
        while (i < ws.size) {
            var j = i
            while (j < ws.size && ws[j].speaker == ws[i].speaker) j++
            out.add(ws[i].speaker to ws.subList(i, j).joinToString(" ") { it.text })
            i = j
        }
        return out
    }

    private fun who(k: Int) = "المتحدث ${arDigits(k)}:"

    private fun plain(ts: List<Pair<Int, String>>) = ts.joinToString("\n\n") { (k, t) -> "${who(k)} $t" }

    /** The turns with each label in bold, coloured by speaker. */
    private fun styled(ts: List<Pair<Int, String>>): CharSequence {
        val sb = SpannableStringBuilder()
        ts.forEachIndexed { n, (k, t) ->
            if (n > 0) sb.append("\n\n")
            val a = sb.length
            sb.append(who(k))
            sb.setSpan(StyleSpan(Typeface.BOLD), a, sb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            sb.setSpan(ForegroundColorSpan(SPK_INK[(k - 1).mod(SPK_INK.size)]), a, sb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            sb.append(" ").append(t)
        }
        return sb
    }

    override fun onRequestPermissionsResult(code: Int, perms: Array<String>, res: IntArray) {
        if (code == MIC && res.firstOrNull() == PackageManager.PERMISSION_GRANTED) record()
    }

    @Deprecated("startActivityForResult is enough for one screen")
    override fun onActivityResult(code: Int, result: Int, data: Intent?) {
        val uri = data?.data
        if (code != PICK || result != RESULT_OK || uri == null) return
        work("reading the file") {
            decode(contentResolver.openInputStream(uri)!!.use { it.readBytes() }, uri)
        }
    }

    /** A 16-bit PCM WAV directly; anything else through MediaExtractor + MediaCodec. */
    private fun decode(bytes: ByteArray, uri: Uri): Pair<ShortArray, Int> =
        if (isPcmWav(bytes)) wav(bytes) else codec(uri)

    /** Decode any audio Android can read to mono 16-bit samples at the file's rate (the engine resamples). */
    private fun codec(uri: Uri): Pair<ShortArray, Int> {
        show("decoding")
        val ex = MediaExtractor()
        try {
            if (uri.scheme == "file") ex.setDataSource(uri.path!!) else ex.setDataSource(this, uri, null)
            val track = (0 until ex.trackCount).firstOrNull {
                ex.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
            } ?: error("no audio track in this file")
            ex.selectTrack(track)
            val fmt = ex.getTrackFormat(track)
            val dec = MediaCodec.createDecoderByType(fmt.getString(MediaFormat.KEY_MIME)!!)
            dec.configure(fmt, null, null, 0)
            dec.start()
            var rate = fmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            var ch = fmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            val mono = ShortBuilder()
            val info = MediaCodec.BufferInfo()
            var inDone = false
            try {
                while (true) {
                    if (!inDone) {
                        val ii = dec.dequeueInputBuffer(10_000)
                        if (ii >= 0) {
                            val n = ex.readSampleData(dec.getInputBuffer(ii)!!, 0)
                            if (n < 0) {
                                dec.queueInputBuffer(ii, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                inDone = true
                            } else {
                                dec.queueInputBuffer(ii, 0, n, ex.sampleTime, 0)
                                ex.advance()
                            }
                        }
                    }
                    val oi = dec.dequeueOutputBuffer(info, 10_000)
                    if (oi == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                        val of = dec.outputFormat
                        rate = of.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                        ch = of.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                    } else if (oi >= 0) {
                        val b = dec.getOutputBuffer(oi)!!.order(ByteOrder.LITTLE_ENDIAN)
                        b.position(info.offset)
                        val s = b.asShortBuffer()
                        val frames = info.size / 2 / ch
                        for (f in 0 until frames) {
                            var sum = 0
                            for (c in 0 until ch) sum += s.get(f * ch + c)
                            mono.add((sum / ch).toShort())
                        }
                        dec.releaseOutputBuffer(oi, false)
                        if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
                    }
                }
            } finally {
                dec.stop()
                dec.release()
            }
            return mono.toArray() to rate
        } finally {
            ex.release()
        }
    }

    private fun record() = work("recording 20 s, speak now") {
        val rate = 16000
        val n = rate * 20
        val min = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        @Suppress("MissingPermission")
        val ar = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION, rate, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT, maxOf(min, rate)
        )
        val pcm = ShortArray(n)
        try {
            ar.startRecording()
            var got = 0
            while (got < n) {
                val r = ar.read(pcm, got, minOf(4096, n - got))
                if (r <= 0) error("the microphone gave $r")
                got += r
            }
        } finally {
            ar.stop()
            ar.release()
        }
        var peak = 0
        var sum = 0.0
        for (s in pcm) { val a = kotlin.math.abs(s.toInt()); if (a > peak) peak = a; sum += a.toDouble() * a }
        Log.i(TAG, "mic peak=%d rms=%.0f".format(peak, kotlin.math.sqrt(sum / n)))
        pcm to rate
    }

    /** Get audio off the UI thread with f, transcribe it, show the text and the timing. */
    private fun work(what: String, f: () -> Pair<ShortArray, Int>) {
        actions.forEach { it.isEnabled = false }
        show(what)
        val spk = speakers
        val en = english
        bg.execute {
            var text = ""
            var shown: CharSequence = ""
            var line = ""
            var err: String? = null
            try {
                val (pcm, rate) = f()
                last = pcm to rate
                val a = asr ?: run {
                    show("loading the model")
                    val t0 = System.nanoTime()
                    TinyDam.open(modelDir.path).also {
                        asr = it
                        Log.i(TAG, "model load ${(System.nanoTime() - t0) / 1_000_000} ms")
                    }
                }
                if (spk != TinyDam.SPEAKERS_OFF && !spkLoaded) {
                    if (!spkModel.canRead()) error("no speaker model: push $SPK_MODEL to $modelDir (android/README.md)")
                    show("loading the speaker model")
                    val t0 = System.nanoTime()
                    a.loadSpeakers(spkModel.path)
                    spkLoaded = true
                    Log.i(TAG, "speaker model load ${(System.nanoTime() - t0) / 1_000_000} ms")
                }
                if (en && !enLoaded) {
                    if (!enModel.canRead()) error("no English model: push $EN_MODEL to $modelDir (android/README.md)")
                    show("loading the English model")
                    val t0 = System.nanoTime()
                    a.loadEnglish(enModel.path)
                    enLoaded = true
                    Log.i(TAG, "english model load ${(System.nanoTime() - t0) / 1_000_000} ms")
                }
                if (enLoaded) a.setEnglish(en)
                show(if (spk == TinyDam.SPEAKERS_OFF) "transcribing" else "transcribing, then the speakers")
                val r = a.transcribe(pcm, rate, spk)
                val secs = pcm.size.toDouble() / rate
                text = r.text
                shown = text
                line = "%.0f s of audio in %.1f s".format(secs, r.millis / 1000.0)
                if (en) line += ", English words %.1f s".format(r.englishMillis / 1000.0)
                Log.i(TAG, "audio=%.2fs ms=%d rtf=%.3f english=%s en_ms=%d".format(
                    secs, r.millis, r.millis / 1000.0 / secs, if (en) "on" else "off", r.englishMillis))
                if (spk != TinyDam.SPEAKERS_OFF && r.words.isNotEmpty()) {
                    val ts = turns(r.words)
                    text = plain(ts)
                    shown = styled(ts)
                    val n = r.words.map { it.speaker }.toSet().size
                    line += ", speakers %.1f s (%d)".format(r.speakerMillis / 1000.0, n)
                    Log.i(TAG, "speakers=%d turns=%d spk_ms=%d".format(n, r.turns.size, r.speakerMillis))
                    Log.i(TAG, "turns:\n$text")
                } else Log.i(TAG, "text: $text")
            } catch (e: Throwable) {
                err = "error: ${e.message ?: e}"
                Log.e(TAG, err, e)
            }
            runOnUiThread {
                if (err == null) {
                    snap?.let { snapshot(shown, line, it); snap = null }
                    out.text = shown
                    if (text.isBlank()) out.hint = "No speech heard."
                    timing.text = line
                    status.text = "Done"
                } else status.text = err
                actions.forEach { it.isEnabled = true }
            }
        }
    }

    private fun show(s: String) = runOnUiThread { status.text = s }

    override fun onDestroy() {
        bg.execute { asr?.close(); asr = null }
        bg.shutdown()
        super.onDestroy()
    }

    private class ShortBuilder {
        private var a = ShortArray(1 shl 16)
        private var n = 0
        fun add(s: Short) {
            if (n == a.size) a = a.copyOf(a.size * 2)
            a[n++] = s
        }
        fun toArray() = a.copyOf(n)
    }

    companion object {
        const val TAG = "DamDemo"
        const val PICK = 1
        const val MIC = 2
        const val SPK_MODEL = "campplus-16k-common-advanced.campp16"
        const val EN_MODEL = "en-es-it-pt.tzf"
        // the page's colours (site/app.css)
        val BG = Color.rgb(0x07, 0x05, 0x0C)
        val SURFACE = Color.rgb(0x12, 0x10, 0x16)
        val LINE = Color.rgb(0x2A, 0x25, 0x30)
        val INK = Color.rgb(0x1C, 0x1D, 0x1F)
        val CREAM = Color.rgb(0xF4, 0xF1, 0xE6)
        val RED = Color.rgb(0xC8, 0x10, 0x2E)
        val LIGHT = Color.rgb(0xF2, 0xB8, 0xC0)
        val MUTED = Color.rgb(0xB9, 0xB3, 0xA6)
        val FAINT = Color.rgb(0x7D, 0x78, 0x6F)
        /** speaker label colours: rose, gold, teal, pale red, then again (none of them the text's cream) */
        val SPK_INK = intArrayOf(
            Color.rgb(0xE0, 0x60, 0x6F), Color.rgb(0xE3, 0xB3, 0x41), Color.rgb(0x6F, 0xB7, 0xA8), LIGHT
        )

        /** Arabic-Indic digits, as the page writes speaker numbers. */
        fun arDigits(k: Int) = k.toString().map { if (it in '0'..'9') '\u0660' + (it - '0') else it }.joinToString("")

        private fun le(bytes: ByteArray) = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

        /** A RIFF WAV whose fmt chunk says 16-bit integer PCM. */
        fun isPcmWav(bytes: ByteArray): Boolean {
            val b = le(bytes)
            if (b.limit() < 12 || b.getInt(0) != 0x46464952 || b.getInt(8) != 0x45564157) return false
            var p = 12
            while (p + 8 <= b.limit()) {
                val id = b.getInt(p)
                val n = b.getInt(p + 4)
                if (id == 0x20746d66) return b.getShort(p + 8).toInt() == 1 && b.getShort(p + 22).toInt() == 16
                p += 8 + n + (n and 1)
            }
            return false
        }

        /** A RIFF WAV of 16-bit PCM, channels averaged to mono: the samples and the rate. */
        fun wav(bytes: ByteArray): Pair<ShortArray, Int> {
            val b = le(bytes)
            var p = 12
            var rate = 0
            var ch = 0
            var bits = 0
            while (p + 8 <= b.limit()) {
                val id = b.getInt(p)
                val n = b.getInt(p + 4)
                val body = p + 8
                if (id == 0x20746d66) {
                    ch = b.getShort(body + 2).toInt()
                    rate = b.getInt(body + 4)
                    bits = b.getShort(body + 14).toInt()
                } else if (id == 0x61746164) {
                    require(bits == 16 && ch >= 1) { "need 16-bit PCM" }
                    val frames = minOf(n, b.limit() - body) / (2 * ch)
                    val pcm = ShortArray(frames)
                    for (i in 0 until frames) {
                        var s = 0
                        for (c in 0 until ch) s += b.getShort(body + 2 * (i * ch + c))
                        pcm[i] = (s / ch).toShort()
                    }
                    return pcm to rate
                }
                p = body + n + (n and 1)
            }
            error("no data chunk")
        }
    }
}
