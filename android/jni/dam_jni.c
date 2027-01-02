/* JNI bridge: the natives of dev.tinydam.TinyDam over include/dam.h. C11, no C++.
 * The Kotlin side makes every call for one engine from one thread (see dam.h). */
#include <jni.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "dam.h"

#define FN(name) Java_dev_tinydam_TinyDam_##name

static void throw_state(JNIEnv *env, const char *msg) {
    jclass c = (*env)->FindClass(env, "java/lang/IllegalStateException");
    if (c) (*env)->ThrowNew(env, c, msg && msg[0] ? msg : "tinydam failed");
}

static dam_engine *eng(jlong h) { return (dam_engine *)(intptr_t)h; }

/* A Java string from real UTF-8 (NewStringUTF takes Java's modified UTF-8, which differs beyond the BMP). */
static jstring str(JNIEnv *env, const char *s) {
    size_t n = strlen(s);
    jbyteArray b = (*env)->NewByteArray(env, (jsize)n);
    if (!b) return NULL;
    (*env)->SetByteArrayRegion(env, b, 0, (jsize)n, (const jbyte *)s);
    jclass sc = (*env)->FindClass(env, "java/lang/String");
    jmethodID init = sc ? (*env)->GetMethodID(env, sc, "<init>", "([BLjava/lang/String;)V") : NULL;
    jstring cs = init ? (*env)->NewStringUTF(env, "UTF-8") : NULL;
    jstring r = cs ? (jstring)(*env)->NewObject(env, sc, init, b, cs) : NULL;
    (*env)->DeleteLocalRef(env, b);
    if (cs) (*env)->DeleteLocalRef(env, cs);
    if (sc) (*env)->DeleteLocalRef(env, sc);
    return r;
}

JNIEXPORT jstring JNICALL FN(nativeVersion)(JNIEnv *env, jclass cls) {
    (void)cls;
    return str(env, dam_version());
}

JNIEXPORT jlong JNICALL FN(nativeOpen)(JNIEnv *env, jclass cls, jstring dir) {
    (void)cls;
    if (!dir) {
        throw_state(env, "no model folder");
        return 0;
    }
    const char *d = (*env)->GetStringUTFChars(env, dir, NULL);
    if (!d) return 0;
    char err[512] = {0};
    dam_engine *e = dam_create(d, err, sizeof err);
    (*env)->ReleaseStringUTFChars(env, dir, d);
    if (!e) {
        throw_state(env, err);
        return 0;
    }
    return (jlong)(intptr_t)e;
}

JNIEXPORT void JNICALL FN(nativeClose)(JNIEnv *env, jclass cls, jlong h) {
    (void)env;
    (void)cls;
    dam_destroy(eng(h));
}

JNIEXPORT void JNICALL FN(nativeThreadExit)(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    dam_thread_exit();
}

/* Transcribe; the text, or null with an IllegalStateException pending. */
JNIEXPORT jstring JNICALL FN(nativeTranscribe)(JNIEnv *env, jclass cls, jlong h, jshortArray pcm, jint rate,
                                                jint speakers) {
    (void)cls;
    dam_engine *e = eng(h);
    if (!e || !pcm) {
        throw_state(env, "closed engine or no audio");
        return NULL;
    }
    jsize n = (*env)->GetArrayLength(env, pcm);
    jshort *x = (*env)->GetShortArrayElements(env, pcm, NULL);
    if (!x) return NULL;
    int r = dam_transcribe_pcm16_speakers(e, (const int16_t *)x, (size_t)n, rate, speakers);
    (*env)->ReleaseShortArrayElements(env, pcm, x, JNI_ABORT);
    if (r != 0) {
        throw_state(env, dam_error(e));
        return NULL;
    }
    return str(env, dam_text(e));
}

/* The last transcription's words. */
JNIEXPORT jobjectArray JNICALL FN(nativeWords)(JNIEnv *env, jclass cls, jlong h) {
    (void)cls;
    dam_engine *e = eng(h);
    size_t n = dam_word_count(e);
    jclass sc = (*env)->FindClass(env, "java/lang/String");
    if (!sc) return NULL;
    jobjectArray a = (*env)->NewObjectArray(env, (jsize)n, sc, NULL);
    if (!a) return NULL;
    for (size_t i = 0; i < n; i++) {
        jstring s = str(env, dam_word_text(e, i));
        if (!s) return NULL;
        (*env)->SetObjectArrayElement(env, a, (jsize)i, s);
        (*env)->DeleteLocalRef(env, s);
    }
    return a;
}

/* The last transcription's word times: start and end of each word, in seconds. */
JNIEXPORT jfloatArray JNICALL FN(nativeTimes)(JNIEnv *env, jclass cls, jlong h) {
    (void)cls;
    dam_engine *e = eng(h);
    size_t n = dam_word_count(e);
    jfloatArray a = (*env)->NewFloatArray(env, (jsize)(2 * n));
    if (!a || n == 0) return a;
    float *t = malloc(2 * n * sizeof *t);
    if (!t) {
        throw_state(env, "out of memory");
        return NULL;
    }
    for (size_t i = 0; i < n; i++) {
        t[2 * i] = dam_word_start(e, i);
        t[2 * i + 1] = dam_word_end(e, i);
    }
    (*env)->SetFloatArrayRegion(env, a, 0, (jsize)(2 * n), t);
    free(t);
    return a;
}

JNIEXPORT void JNICALL FN(nativeLoadSpeakers)(JNIEnv *env, jclass cls, jlong h, jstring path) {
    (void)cls;
    dam_engine *e = eng(h);
    if (!e || !path) {
        throw_state(env, "closed engine or no path");
        return;
    }
    const char *p = (*env)->GetStringUTFChars(env, path, NULL);
    if (!p) return;
    int r = dam_speakers_load(e, p);
    (*env)->ReleaseStringUTFChars(env, path, p);
    if (r != 0) throw_state(env, dam_error(e));
}

/* The last transcription's speaker of each word (0 each when speakers were off). */
JNIEXPORT jintArray JNICALL FN(nativeSpeakers)(JNIEnv *env, jclass cls, jlong h) {
    (void)cls;
    dam_engine *e = eng(h);
    size_t n = dam_word_count(e);
    jintArray a = (*env)->NewIntArray(env, (jsize)n);
    for (size_t i = 0; a && i < n; i++) {
        jint v = dam_word_speaker(e, i);
        (*env)->SetIntArrayRegion(env, a, (jsize)i, 1, &v);
    }
    return a;
}

/* Its speaker turns: start, end (seconds) and speaker of each, three floats a turn. */
JNIEXPORT jfloatArray JNICALL FN(nativeTurns)(JNIEnv *env, jclass cls, jlong h) {
    (void)cls;
    dam_engine *e = eng(h);
    size_t n = dam_turn_count(e);
    jfloatArray a = (*env)->NewFloatArray(env, (jsize)(3 * n));
    for (size_t i = 0; a && i < n; i++) {
        jfloat v[3] = {dam_turn_start(e, i), dam_turn_end(e, i), (jfloat)dam_turn_speaker(e, i)};
        (*env)->SetFloatArrayRegion(env, a, (jsize)(3 * i), 3, v);
    }
    return a;
}

JNIEXPORT jdouble JNICALL FN(nativeSpeakersMs)(JNIEnv *env, jclass cls, jlong h) {
    (void)env;
    (void)cls;
    return dam_speakers_ms(eng(h));
}

JNIEXPORT void JNICALL FN(nativeLoadMix)(JNIEnv *env, jclass cls, jlong h, jstring path, jstring lang) {
    (void)cls;
    dam_engine *e = eng(h);
    if (!e || !path || !lang) {
        throw_state(env, "closed engine, no path or no language");
        return;
    }
    const char *p = (*env)->GetStringUTFChars(env, path, NULL);
    if (!p) return;
    const char *l = (*env)->GetStringUTFChars(env, lang, NULL);
    if (!l) {
        (*env)->ReleaseStringUTFChars(env, path, p);
        return;
    }
    int r = dam_mix_load(e, p, l);
    (*env)->ReleaseStringUTFChars(env, lang, l);
    (*env)->ReleaseStringUTFChars(env, path, p);
    if (r != 0) throw_state(env, dam_error(e));
}

JNIEXPORT void JNICALL FN(nativeMixEnable)(JNIEnv *env, jclass cls, jlong h, jboolean on) {
    (void)cls;
    dam_engine *e = eng(h);
    if (!e || dam_mix_enable(e, on ? 1 : 0) != 0) throw_state(env, e ? dam_error(e) : "closed engine");
}

JNIEXPORT jdouble JNICALL FN(nativeMixMs)(JNIEnv *env, jclass cls, jlong h) {
    (void)env;
    (void)cls;
    return dam_mix_ms(eng(h));
}

JNIEXPORT jstring JNICALL FN(nativeWordsJson)(JNIEnv *env, jclass cls, jlong h) {
    (void)cls;
    return str(env, dam_words_json(eng(h)));
}

JNIEXPORT void JNICALL FN(nativeStreamBegin)(JNIEnv *env, jclass cls, jlong h, jint speakers) {
    (void)cls;
    dam_engine *e = eng(h);
    if (!e || dam_stream_begin(e) != 0 ||
        (speakers >= 0 && dam_stream_speakers(e, speakers) != 0))
        throw_state(env, dam_error(e));
}

JNIEXPORT jstring JNICALL FN(nativeStreamFeed)(JNIEnv *env, jclass cls, jlong h, jshortArray pcm) {
    (void)cls;
    dam_engine *e = eng(h);
    if (!e || !pcm) {
        throw_state(env, "closed engine or no audio");
        return NULL;
    }
    jsize n = (*env)->GetArrayLength(env, pcm);
    jshort *x = (*env)->GetShortArrayElements(env, pcm, NULL);
    if (!x) return NULL;
    const char *j = dam_stream_feed_pcm16(e, (const int16_t *)x, (size_t)n);
    (*env)->ReleaseShortArrayElements(env, pcm, x, JNI_ABORT);
    if (!j) {
        throw_state(env, dam_error(e));
        return NULL;
    }
    return str(env, j);
}

JNIEXPORT jstring JNICALL FN(nativeStreamFinish)(JNIEnv *env, jclass cls, jlong h) {
    (void)cls;
    dam_engine *e = eng(h);
    const char *j = e ? dam_stream_finish(e) : NULL;
    if (!j) {
        throw_state(env, dam_error(e));
        return NULL;
    }
    return str(env, j);
}
