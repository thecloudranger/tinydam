/* The C ABI of include/dam.h over the engine's dam_web_* exports (the header blood build --emit-header writes for
 * the cdylib). The file path does what web/tinydam-worker.js does for a file: hand the samples in, cut and decode
 * piece by piece (Arabic, beam 1, as `tinydam transcribe --cpu`), then the speakers. C11. */
#define _POSIX_C_SOURCE 200809L
#include "dam.h"
#include "dam_web.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef DAM_ENGINE_VERSION
#define DAM_ENGINE_VERSION "0.0.0"
#endif
#define STR2(x) #x
#define STR(x) STR2(x)

enum { ERR_LEN = 512, PIECE = 1 << 20, BEAM_FILE = 1, BEAM_LIVE = 1 };

typedef struct {
    char *text;
    float start, end;
    int speaker;
} word;

typedef struct {
    float start, end;
    int speaker;
} turn;

struct dam_engine {
    uint64_t h;
    char err[ERR_LEN];
    /* the last transcription */
    char *text;
    char *json;
    word *words;
    size_t nwords;
    turn *turns;
    size_t nturns;
    double spk_ms;
    int spk_loaded;
    double mix_ms;
    int mix_on;
    /* the last events (live) */
    char *events;
    int live;
};

static _Thread_local int entered;

static void enter(void) {
    if (!entered) {
        blood_thread_enter();
        entered = 1;
    }
}

void dam_thread_exit(void) {
    if (entered) {
        blood_thread_leave();
        entered = 0;
    }
}

const char *dam_version(void) { return "tinydam " DAM_ENGINE_VERSION " abi " STR(DAM_ABI_VERSION); }

static void put_err(char *err, size_t len, const char *a, const char *b) {
    if (err && len > 0) snprintf(err, len, "%s%s", a, b ? b : "");
}

/* 1 when the last engine call trapped (the reason into err). */
static int trapped(char *err, size_t len) {
    if (blood_last_trap_code() == 0) return 0;
    const char *m = blood_last_trap_msg();
    put_err(err, len, "engine trap: ", m ? m : "?");
    return 1;
}

static unsigned char *read_file(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    unsigned char *b = NULL;
    size_t cap = 0, len = 0;
    for (;;) {
        if (len == cap) {
            size_t c = cap ? cap * 2 : (1 << 16);
            unsigned char *nb = realloc(b, c);
            if (!nb) {
                free(b);
                fclose(f);
                return NULL;
            }
            b = nb;
            cap = c;
        }
        size_t r = fread(b + len, 1, cap - len, f);
        len += r;
        if (r == 0) break;
    }
    fclose(f);
    *n = len;
    return b;
}

static char *join_path(const char *dir, const char *name) {
    size_t a = strlen(dir), b = strlen(name);
    char *p = malloc(a + b + 2);
    if (!p) return NULL;
    memcpy(p, dir, a);
    p[a] = '/';
    memcpy(p + a + 1, name, b + 1);
    return p;
}

static unsigned char *read_in(const char *dir, const char *name, size_t *n, char *err, size_t len) {
    char *p = join_path(dir, name);
    unsigned char *b = p ? read_file(p, n) : NULL;
    if (!b) put_err(err, len, "cannot read ", p ? p : name);
    free(p);
    return b;
}

/* The JSON of the last engine call (n bytes), NUL-terminated, or NULL. */
static char *read_json(dam_engine *e, uint32_t n) {
    char *b = malloc((size_t)n + 1);
    if (!b) return NULL;
    uint32_t got = n ? dam_web_read(e->h, (uint8_t *)b, n) : 0;
    b[got] = 0;
    return b;
}

static void clear_result(dam_engine *e) {
    for (size_t i = 0; i < e->nwords; i++) free(e->words[i].text);
    free(e->words);
    free(e->text);
    free(e->json);
    free(e->turns);
    e->words = NULL;
    e->nwords = 0;
    e->turns = NULL;
    e->nturns = 0;
    e->spk_ms = 0;
    e->mix_ms = 0;
    e->text = NULL;
    e->json = NULL;
}

dam_engine *dam_create(const char *model_dir, char *err, size_t err_len) {
    enter();
    put_err(err, err_len, "", "");
    if (!model_dir) {
        put_err(err, err_len, "no model folder", NULL);
        return NULL;
    }
    size_t nm = 0, nv = 0;
    unsigned char *m = read_in(model_dir, "ar.tzf", &nm, err, err_len);
    if (!m) return NULL;
    unsigned char *v = read_in(model_dir, "silero_vad.onnx", &nv, err, err_len);
    if (!v) {
        free(m);
        return NULL;
    }
    dam_engine *e = NULL;
    /* the model into a buffer of the engine's own, a piece at a time */
    uint64_t b = dam_web_bytes_new(nm);
    if (!b || trapped(err, err_len)) {
        if (!b) put_err(err, err_len, "no room for the model", NULL);
        goto out;
    }
    for (size_t o = 0; o < nm; o += PIECE) {
        size_t k = nm - o < PIECE ? nm - o : PIECE;
        if (!dam_web_bytes_put(b, m + o, k) || trapped(err, err_len)) {
            /* the bytes handle stays behind: the engine exports no way to drop one without loading it */
            put_err(err, err_len, "could not hand the model in", NULL);
            goto out;
        }
    }
    free(m);
    m = NULL;
    char why[ERR_LEN] = {0};
    uint64_t h = dam_web_load(b, v, nv, (uint8_t *)why, sizeof why);
    if (!h) {
        if (!trapped(err, err_len)) put_err(err, err_len, why[0] ? why : "could not load the model", NULL);
        goto out;
    }
    e = calloc(1, sizeof *e);
    if (!e) {
        dam_web_free(h);
        put_err(err, err_len, "out of memory", NULL);
        goto out;
    }
    e->h = h;
out:
    free(m);
    free(v);
    return e;
}

void dam_destroy(dam_engine *e) {
    if (!e) return;
    enter();
    clear_result(e);
    free(e->events);
    dam_web_free(e->h);
    free(e);
}

const char *dam_error(dam_engine *e) { return e ? e->err : "no engine"; }

/* ------------------------------------------------------------------------------------------------ words JSON */

/* A JSON string at *p (after its opening quote) into a new UTF-8 string; *p after the closing quote. */
static char *parse_str(const char **p) {
    const char *s = *p;
    size_t cap = 16, n = 0;
    char *o = malloc(cap);
    if (!o) return NULL;
    while (*s && *s != '"') {
        if (n + 5 > cap) {
            cap *= 2;
            char *no = realloc(o, cap);
            if (!no) {
                free(o);
                return NULL;
            }
            o = no;
        }
        if (*s != '\\') {
            o[n++] = *s++;
            continue;
        }
        s++;
        switch (*s) {
        case 'n': o[n++] = '\n'; s++; break;
        case 't': o[n++] = '\t'; s++; break;
        case 'r': o[n++] = '\r'; s++; break;
        case 'b': o[n++] = '\b'; s++; break;
        case 'f': o[n++] = '\f'; s++; break;
        case 'u': {
            unsigned c = 0;
            int i;
            for (i = 1; i <= 4 && s[i]; i++) {
                char x = s[i];
                c = c * 16 + (unsigned)(x >= 'a' ? x - 'a' + 10 : x >= 'A' ? x - 'A' + 10 : x - '0');
            }
            s += i;
            if (c < 0x80) {
                o[n++] = (char)c;
            } else if (c < 0x800) {
                o[n++] = (char)(0xc0 | (c >> 6));
                o[n++] = (char)(0x80 | (c & 0x3f));
            } else {
                o[n++] = (char)(0xe0 | (c >> 12));
                o[n++] = (char)(0x80 | ((c >> 6) & 0x3f));
                o[n++] = (char)(0x80 | (c & 0x3f));
            }
            break;
        }
        default:
            if (*s) o[n++] = *s++;
        }
    }
    o[n] = 0;
    *p = *s ? s + 1 : s;
    return o;
}

/* The engine's word arrays, [{"text":"..","start":x,"end":y},...], into e->words. 0, or -1. */
static int parse_words(dam_engine *e, const char *j) {
    size_t cap = 0;
    const char *p = j;
    while (*p) {
        if (*p != '{') {
            p++;
            continue;
        }
        word w = {NULL, 0, 0, 0};
        p++;
        while (*p && *p != '}') {
            if (*p != '"') {
                p++;
                continue;
            }
            p++;
            char *key = parse_str(&p);
            if (!key) return -1;
            while (*p == ':' || *p == ' ') p++;
            if (*p == '"') {
                p++;
                char *val = parse_str(&p);
                if (!val) {
                    free(key);
                    return -1;
                }
                if (!strcmp(key, "text") && !w.text) w.text = val;
                else free(val);
            } else {
                char *end;
                float f = strtof(p, &end);
                if (end == p) end = (char *)p + 1;
                if (!strcmp(key, "start")) w.start = f;
                else if (!strcmp(key, "end")) w.end = f;
                p = end;
            }
            free(key);
        }
        if (*p == '}') p++;
        if (e->nwords == cap) {
            cap = cap ? cap * 2 : 64;
            word *nw = realloc(e->words, cap * sizeof *nw);
            if (!nw) {
                free(w.text);
                return -1;
            }
            e->words = nw;
        }
        if (!w.text) {
            w.text = malloc(1);
            if (!w.text) return -1;
            w.text[0] = 0;
        }
        e->words[e->nwords++] = w;
    }
    size_t len = 0;
    for (size_t i = 0; i < e->nwords; i++) len += strlen(e->words[i].text) + 1;
    e->text = malloc(len + 1);
    if (!e->text) return -1;
    size_t o = 0;
    for (size_t i = 0; i < e->nwords; i++) {
        if (i) e->text[o++] = ' ';
        size_t k = strlen(e->words[i].text);
        memcpy(e->text + o, e->words[i].text, k);
        o += k;
    }
    e->text[o] = 0;
    return 0;
}

/* Append a JSON array (without its brackets) to the growing array in *acc. */
static int append_array(char **acc, size_t *len, const char *a) {
    const char *s = strchr(a, '[');
    const char *t = strrchr(a, ']');
    if (!s || !t || t <= s + 1) return 0;
    size_t k = (size_t)(t - s - 1);
    char *n = realloc(*acc, *len + k + 3);
    if (!n) return -1;
    *acc = n;
    if (*len > 1) n[(*len)++] = ',';
    memcpy(n + *len, s + 1, k);
    *len += k;
    n[*len] = 0;
    return 0;
}

/* ------------------------------------------------------------------------------------------------ speakers */

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}

int dam_speakers_load(dam_engine *e, const char *path) {
    if (!e) return -1;
    enter();
    e->err[0] = 0;
    size_t n = 0;
    unsigned char *m = path ? read_file(path, &n) : NULL;
    if (!m) {
        put_err(e->err, ERR_LEN, "cannot read ", path ? path : "(no path)");
        return -1;
    }
    uint64_t b = dam_web_bytes_new(n);
    int ok = b && !trapped(e->err, ERR_LEN);
    for (size_t o = 0; ok && o < n; o += PIECE) {
        size_t k = n - o < PIECE ? n - o : PIECE;
        ok = dam_web_bytes_put(b, m + o, k) && !trapped(e->err, ERR_LEN);
    }
    free(m);
    char why[ERR_LEN] = {0};
    if (ok && (!dam_web_speakers_load(e->h, b, (uint8_t *)why, sizeof why) || trapped(e->err, ERR_LEN))) ok = 0;
    if (!ok) {
        if (!e->err[0]) put_err(e->err, ERR_LEN, why[0] ? why : "could not load the speaker model", NULL);
        return -1;
    }
    e->spk_loaded = 1;
    return 0;
}

int dam_mix_load(dam_engine *e, const char *path, const char *lang) {
    if (!e) return -1;
    enter();
    e->err[0] = 0;
    size_t n = 0;
    unsigned char *m = path ? read_file(path, &n) : NULL;
    if (!m) {
        put_err(e->err, ERR_LEN, "cannot read ", path ? path : "(no path)");
        return -1;
    }
    uint64_t b = dam_web_bytes_new(n);
    int ok = b && !trapped(e->err, ERR_LEN);
    for (size_t o = 0; ok && o < n; o += PIECE) {
        size_t k = n - o < PIECE ? n - o : PIECE;
        ok = dam_web_bytes_put(b, m + o, k) && !trapped(e->err, ERR_LEN);
    }
    free(m);
    const char *l = lang ? lang : "en";
    char why[ERR_LEN] = {0};
    if (ok && (!dam_web_mix_load(e->h, b, (const uint8_t *)l, strlen(l), (uint8_t *)why, sizeof why) ||
               trapped(e->err, ERR_LEN)))
        ok = 0;
    if (!ok) {
        if (!e->err[0]) put_err(e->err, ERR_LEN, why[0] ? why : "could not load the second model", NULL);
        return -1;
    }
    e->mix_on = 1;
    return 0;
}

int dam_mix_enable(dam_engine *e, int on) {
    if (!e) return -1;
    enter();
    e->err[0] = 0;
    if (!dam_web_mix_set(e->h, on ? 1 : 0) || trapped(e->err, ERR_LEN)) {
        if (!e->err[0]) put_err(e->err, ERR_LEN, "no second model (dam_mix_load)", NULL);
        return -1;
    }
    e->mix_on = on ? 1 : 0;
    return 0;
}

double dam_mix_ms(dam_engine *e) { return e ? e->mix_ms : 0; }

/* The numbers of the JSON array that follows key in j (nested arrays flattened) into a new array; *n their count. */
static long *numbers_after(const char *j, const char *key, size_t *n) {
    *n = 0;
    const char *p = strstr(j, key);
    if (!p) return NULL;
    p = strchr(p, '[');
    if (!p) return NULL;
    size_t cap = 64;
    long *o = malloc(cap * sizeof *o);
    if (!o) return NULL;
    int depth = 0;
    for (; *p; p++) {
        if (*p == '[') depth++;
        else if (*p == ']') {
            if (--depth == 0) break;
        } else if ((*p >= '0' && *p <= '9') || *p == '-') {
            char *end;
            long v = strtol(p, &end, 10);
            if (*n == cap) {
                cap *= 2;
                long *no = realloc(o, cap * sizeof *no);
                if (!no) {
                    free(o);
                    return NULL;
                }
                o = no;
            }
            o[(*n)++] = v;
            p = end - 1;
        }
    }
    return o;
}

/* The speaker pass's JSON ({"labels":[..],"turns":[[a,b,s],..]}, samples) into labels and e->turns. 0, or -1. */
static int parse_speakers(dam_engine *e, const char *j, long **labels, size_t *nl) {
    *labels = numbers_after(j, "\"labels\"", nl);
    size_t nt = 0;
    long *t = numbers_after(j, "\"turns\"", &nt);
    if (!*labels || !t) {
        free(*labels);
        free(t);
        *labels = NULL;
        return -1;
    }
    e->nturns = nt / 3;
    e->turns = malloc((e->nturns ? e->nturns : 1) * sizeof *e->turns);
    if (!e->turns) {
        free(t);
        return -1;
    }
    for (size_t i = 0; i < e->nturns; i++) {
        e->turns[i].start = (float)t[3 * i] / 16000.0f;
        e->turns[i].end = (float)t[3 * i + 1] / 16000.0f;
        e->turns[i].speaker = (int)t[3 * i + 2];
    }
    free(t);
    return 0;
}

/* ------------------------------------------------------------------------------------------------ transcription */

/* n samples at rate -> 16 kHz floats in [-1, 1) (linear interpolation for other rates); *m their count. */
static float *to_16k(const int16_t *x, size_t n, int rate, size_t *m) {
    if (rate == 16000) {
        float *y = malloc((n ? n : 1) * sizeof *y);
        if (!y) return NULL;
        for (size_t i = 0; i < n; i++) y[i] = (float)x[i] / 32768.0f;
        *m = n;
        return y;
    }
    size_t k = (size_t)((double)n * 16000.0 / (double)rate);
    float *y = malloc((k ? k : 1) * sizeof *y);
    if (!y) return NULL;
    double step = (double)rate / 16000.0;
    for (size_t i = 0; i < k; i++) {
        double t = (double)i * step;
        size_t a = (size_t)t;
        double f = t - (double)a;
        double va = x[a < n ? a : n - 1], vb = x[a + 1 < n ? a + 1 : n - 1];
        y[i] = (float)((va + (vb - va) * f) / 32768.0);
    }
    *m = k;
    return y;
}

int dam_transcribe_pcm16(dam_engine *e, const int16_t *samples, size_t n, int sample_rate) {
    return dam_transcribe_pcm16_speakers(e, samples, n, sample_rate, DAM_SPEAKERS_OFF);
}

int dam_transcribe_pcm16_speakers(dam_engine *e, const int16_t *samples, size_t n, int sample_rate, int speakers) {
    if (!e) return -1;
    enter();
    e->err[0] = 0;
    clear_result(e);
    if (speakers > 12 || (speakers >= 0 && !e->spk_loaded)) {
        put_err(e->err, ERR_LEN,
                speakers > 12 ? "speakers: auto, off or 1..12" : "no speaker model (dam_speakers_load)", NULL);
        return -1;
    }
    if (sample_rate < 8000 || sample_rate > 192000 || (n > 0 && !samples)) {
        put_err(e->err, ERR_LEN, "bad audio: need mono 16-bit samples at 8000..192000 Hz", NULL);
        return -1;
    }
    size_t m = 0;
    float *x = to_16k(samples, n, sample_rate, &m);
    if (!x) {
        put_err(e->err, ERR_LEN, "out of memory", NULL);
        return -1;
    }
    int ok = dam_web_file_begin(e->h, m) && !trapped(e->err, ERR_LEN);
    ok = ok && dam_web_file_push(e->h, m ? x : NULL, m) && !trapped(e->err, ERR_LEN);
    free(x);
    char why[ERR_LEN] = {0};
    if (ok && (!dam_web_file_new(e->h, (const uint8_t *)"ar", 2, BEAM_FILE, (uint8_t *)why, sizeof why) ||
               trapped(e->err, ERR_LEN))) {
        ok = 0;
        if (!e->err[0]) put_err(e->err, ERR_LEN, why[0] ? why : "could not start recognition", NULL);
    }
    char *acc = NULL;
    size_t len = 0;
    if (ok) {
        acc = malloc(3);
        if (!acc) ok = 0;
        else {
            acc[0] = '[';
            acc[1] = 0;
            len = 1;
        }
    }
    while (ok) {
        uint32_t k = dam_web_file_next(e->h);
        if (trapped(e->err, ERR_LEN)) {
            ok = 0;
            break;
        }
        if (!k) break;
        char *j = read_json(e, k);
        if (!j || append_array(&acc, &len, j) != 0) ok = 0;
        free(j);
    }
    if (ok) {
        acc[len++] = ']';
        acc[len] = 0;
    }
    /* English words: all the words again */
    if (ok && e->mix_on) {
        double t0 = now_ms();
        uint32_t k = dam_web_file_mix(e->h);
        e->mix_ms = now_ms() - t0;
        if (trapped(e->err, ERR_LEN)) ok = 0;
        else if (k) {
            char *j = read_json(e, k);
            if (!j) ok = 0;
            else {
                free(acc);
                acc = j;
                len = strlen(j);
            }
        }
    }
    /* the speakers: one label per word the file gave */
    long *labels = NULL;
    size_t nl = 0;
    if (ok && speakers >= 0) {
        double t0 = now_ms();
        uint32_t k = dam_web_file_speakers(e->h, speakers);
        e->spk_ms = now_ms() - t0;
        char *j = k && !trapped(e->err, ERR_LEN) ? read_json(e, k) : NULL;
        if (!j || parse_speakers(e, j, &labels, &nl) != 0) {
            ok = 0;
            if (!e->err[0]) put_err(e->err, ERR_LEN, "could not label the speakers", NULL);
        }
        free(j);
    }
    dam_web_file_free(e->h);
    if (ok && parse_words(e, acc) != 0) ok = 0;
    if (ok && labels) {
        if (nl != e->nwords) {
            ok = 0;
            put_err(e->err, ERR_LEN, "speaker labels do not match the words", NULL);
        } else
            for (size_t i = 0; i < nl; i++) e->words[i].speaker = (int)labels[i];
    }
    free(labels);
    if (!ok) {
        free(acc);
        clear_result(e);
        if (!e->err[0]) put_err(e->err, ERR_LEN, "transcription failed", NULL);
        return -1;
    }
    e->json = acc;
    return 0;
}

const char *dam_text(dam_engine *e) { return e && e->text ? e->text : ""; }
const char *dam_words_json(dam_engine *e) { return e && e->json ? e->json : "[]"; }
size_t dam_word_count(dam_engine *e) { return e ? e->nwords : 0; }
const char *dam_word_text(dam_engine *e, size_t i) { return e && i < e->nwords ? e->words[i].text : ""; }
float dam_word_start(dam_engine *e, size_t i) { return e && i < e->nwords ? e->words[i].start : 0.0f; }
float dam_word_end(dam_engine *e, size_t i) { return e && i < e->nwords ? e->words[i].end : 0.0f; }
int dam_word_speaker(dam_engine *e, size_t i) { return e && i < e->nwords ? e->words[i].speaker : 0; }
size_t dam_turn_count(dam_engine *e) { return e ? e->nturns : 0; }
float dam_turn_start(dam_engine *e, size_t i) { return e && i < e->nturns ? e->turns[i].start : 0.0f; }
float dam_turn_end(dam_engine *e, size_t i) { return e && i < e->nturns ? e->turns[i].end : 0.0f; }
int dam_turn_speaker(dam_engine *e, size_t i) { return e && i < e->nturns ? e->turns[i].speaker : 0; }
double dam_speakers_ms(dam_engine *e) { return e ? e->spk_ms : 0; }

/* ------------------------------------------------------------------------------------------------ live */

int dam_stream_begin(dam_engine *e) {
    if (!e) return -1;
    enter();
    e->err[0] = 0;
    char why[ERR_LEN] = {0};
    /* greedy full passes, as `tinydam live --cpu` */
    if (!dam_web_session_new(e->h, (const uint8_t *)"ar", 2, BEAM_LIVE, 0, (uint8_t *)why, sizeof why) ||
        trapped(e->err, ERR_LEN)) {
        if (!e->err[0]) put_err(e->err, ERR_LEN, why[0] ? why : "could not start a live session", NULL);
        return -1;
    }
    e->live = 1;
    return 0;
}

int dam_stream_speakers(dam_engine *e, int speakers) {
    if (!e) return -1;
    enter();
    e->err[0] = 0;
    if (!e->live) {
        put_err(e->err, ERR_LEN, "no live session (dam_stream_begin)", NULL);
        return -1;
    }
    if (speakers > 12 || (speakers >= 0 && !e->spk_loaded)) {
        put_err(e->err, ERR_LEN,
                speakers > 12 ? "speakers: auto, off or 1..12" : "no speaker model (dam_speakers_load)", NULL);
        return -1;
    }
    if (!dam_web_session_speakers(e->h, speakers < 0 ? -1 : speakers) || trapped(e->err, ERR_LEN)) {
        if (!e->err[0]) put_err(e->err, ERR_LEN, "could not start speaker labels", NULL);
        return -1;
    }
    return 0;
}

static const char *events_out(dam_engine *e, uint32_t k) {
    if (trapped(e->err, ERR_LEN)) return NULL;
    free(e->events);
    e->events = k ? read_json(e, k) : NULL;
    if (!e->events) {
        e->events = malloc(3);
        if (!e->events) return NULL;
        memcpy(e->events, "[]", 3);
    }
    return e->events;
}

const char *dam_stream_feed_pcm16(dam_engine *e, const int16_t *samples, size_t n) {
    if (!e) return NULL;
    enter();
    e->err[0] = 0;
    if (!e->live) {
        put_err(e->err, ERR_LEN, "no live session (dam_stream_begin)", NULL);
        return NULL;
    }
    size_t m = 0;
    float *x = to_16k(samples, n, 16000, &m);
    if (!x) {
        put_err(e->err, ERR_LEN, "out of memory", NULL);
        return NULL;
    }
    uint32_t k = dam_web_session_push(e->h, m ? x : NULL, m);
    free(x);
    return events_out(e, k);
}

const char *dam_stream_finish(dam_engine *e) {
    if (!e) return NULL;
    enter();
    e->err[0] = 0;
    if (!e->live) {
        put_err(e->err, ERR_LEN, "no live session (dam_stream_begin)", NULL);
        return NULL;
    }
    e->live = 0;
    return events_out(e, dam_web_session_finish(e->h));
}
