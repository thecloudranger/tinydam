/* tinydam for apps: a small C ABI over the engine's dam_web_* exports (src/web.blood), for the JNI bridge and any
 * other native caller. Implemented in android/c/dam.c; the engine itself is the Blood cdylib (libtinydam).
 *
 * Threads: an engine belongs to the thread that created it (the engine keeps its state in Blood's thread-pinned
 * std.hot boxes). Make every call for one engine from that one thread, and call dam_thread_exit() on it before the
 * thread ends. All calls block.
 *
 * Strings are UTF-8 and NUL-terminated. A `const char *` returned by an engine call stays valid until the next call
 * on the same engine.
 */
#ifndef DAM_H
#define DAM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DAM_ABI_VERSION 3

typedef struct dam_engine dam_engine;

/* "tinydam <version> abi <DAM_ABI_VERSION>". */
const char *dam_version(void);

/* Load the engine from a folder holding ar.tzf and silero_vad.onnx.
 * NULL on failure, with the reason in err (err_len bytes at most, NUL-terminated; err may be NULL). */
dam_engine *dam_create(const char *model_dir, char *err, size_t err_len);

/* Transcribe a whole recording: n mono 16-bit samples at sample_rate (16000 is used as is; any other rate is
 * resampled linearly). 0 on success, then dam_text / dam_word_* / dam_words_json give the result; -1 on failure,
 * with the reason in dam_error. */
int dam_transcribe_pcm16(dam_engine *h, const int16_t *samples, size_t n, int sample_rate);

/* The last transcription: the words joined with spaces (as `tinydam transcribe` prints them, without the newline).
 * Arabic text in logical order; show it right to left. */
const char *dam_text(dam_engine *h);
/* Its words: count, text of word i, and word i's start and end in seconds of audio (2 decimals). */
size_t dam_word_count(dam_engine *h);
const char *dam_word_text(dam_engine *h, size_t i);
float dam_word_start(dam_engine *h, size_t i);
float dam_word_end(dam_engine *h, size_t i);
/* The same words as JSON: [{"text":..,"start":..,"end":..}, ...]. */
const char *dam_words_json(dam_engine *h);

/* Live decoding (microphone): begin a session, feed 16 kHz mono 16-bit chunks, finish. Feed and finish return the
 * events the audio produced as a JSON array of TinyASR's shapes ({"type":"partial","open":[words],"tail":[words]},
 * {"type":"commit","words":[words]}), or NULL on failure (reason in dam_error). The full passes decode greedily,
 * as `tinydam live --cpu`. begin: 0 or -1. */
int dam_stream_begin(dam_engine *h);
const char *dam_stream_feed_pcm16(dam_engine *h, const int16_t *samples, size_t n);
const char *dam_stream_finish(dam_engine *h);

/* Speaker labels (who speaks when), with the CAM++ model file campplus-16k-common-advanced.campp16 (14 MB, from
 * tinydam's release). Load it once: 0, or -1 with the reason in dam_error. */
int dam_speakers_load(dam_engine *h, const char *path);

/* The speakers option: off, a count found from the audio, or a count 1..12 given. */
#define DAM_SPEAKERS_OFF (-1)
#define DAM_SPEAKERS_AUTO 0

/* dam_transcribe_pcm16 with speaker labels, as `tinydam transcribe --speakers auto|N` (needs dam_speakers_load
 * unless speakers is DAM_SPEAKERS_OFF). Then each word has a speaker (1..) and the recording has turns. */
int dam_transcribe_pcm16_speakers(dam_engine *h, const int16_t *samples, size_t n, int sample_rate, int speakers);
/* The last transcription's speaker of word i (0: speakers were off). */
int dam_word_speaker(dam_engine *h, size_t i);
/* Its speaker turns: count, and turn i's start and end in seconds and its speaker. */
size_t dam_turn_count(dam_engine *h);
float dam_turn_start(dam_engine *h, size_t i);
float dam_turn_end(dam_engine *h, size_t i);
int dam_turn_speaker(dam_engine *h, size_t i);
/* The time the speaker pass of the last transcription took, in milliseconds (0 when off). */
double dam_speakers_ms(dam_engine *h);

/* Speaker labels for the live session just begun (dam_stream_begin), as `tinydam live --speakers`: each commit
 * event then has a provisional "speaker", and the finish events end with {"type":"speakers","labels":[..]}, the
 * final speaker of every committed word. 0, or -1. */
int dam_stream_speakers(dam_engine *h, int speakers);

/* English words inside Arabic sentences (ABI 3), as `tinydam transcribe --mix-words`: load the second model from
 * path (en-es-it-pt.tzf, 37 MB, from TinyASR's models) with its language ("en"), once. 0, and on from then on, or -1
 * with the reason in dam_error. Off until it is loaded. The Arabic text stays as it is where the Arabic model
 * heard no other language; the stretches where it likely missed words are decoded again by both models. */
int dam_mix_load(dam_engine *h, const char *path, const char *lang);
/* Turn it off (0) or on again (1) for the next transcriptions: 0, or -1 (on without dam_mix_load). */
int dam_mix_enable(dam_engine *h, int on);
/* The time the English words took in the last transcription, in milliseconds (0 when off). */
double dam_mix_ms(dam_engine *h);

/* The reason for the engine's last failure ("" when none). */
const char *dam_error(dam_engine *h);

/* Free the engine (NULL is fine). */
void dam_destroy(dam_engine *h);

/* Before a thread that called into the engine ends. */
void dam_thread_exit(void);

#ifdef __cplusplus
}
#endif

#endif /* DAM_H */
