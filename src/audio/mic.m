// The microphone for tinydam live: AVAudioEngine's input node, converted to 16 kHz mono f32 and kept in a ring buffer
// that dam_mic_read drains. macOS asks the user for microphone access the first time (the terminal app running
// tinydam gets the permission: System Settings > Privacy & Security > Microphone).
#import <AVFoundation/AVFoundation.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

#define RING (16000 * 30)

static AVAudioEngine *engine;
static AVAudioConverter *conv;
static AVAudioFormat *out_fmt;
static float ring[RING];
static _Atomic uint64_t wr, rd;
static _Atomic int running;

static void put(const float *x, uint64_t n) {
    uint64_t w = atomic_load(&wr);
    for (uint64_t i = 0; i < n; i++) {
        ring[(w + i) % RING] = x[i];
    }
    atomic_store(&wr, w + n);
    // the reader fell more than the ring behind: drop the oldest audio
    uint64_t r = atomic_load(&rd);
    if (w + n - r > RING) {
        atomic_store(&rd, w + n - RING);
    }
}

int32_t dam_mic_start(void) {
    if (atomic_load(&running)) {
        return 0;
    }
    if (@available(macOS 10.14, *)) {
        AVAuthorizationStatus st = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
        if (st == AVAuthorizationStatusNotDetermined) {
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            __block BOOL ok = NO;
            [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL granted) {
                ok = granted;
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            if (!ok) {
                return 2;
            }
        } else if (st != AVAuthorizationStatusAuthorized) {
            return 2;
        }
    }
    engine = [[AVAudioEngine alloc] init];
    AVAudioInputNode *in = [engine inputNode];
    AVAudioFormat *in_fmt = [in outputFormatForBus:0];
    if (in_fmt.sampleRate <= 0 || in_fmt.channelCount == 0) {
        engine = nil;
        return 1;
    }
    out_fmt = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatFloat32 sampleRate:16000 channels:1 interleaved:NO];
    conv = [[AVAudioConverter alloc] initFromFormat:in_fmt toFormat:out_fmt];
    if (conv == nil) {
        engine = nil;
        return 3;
    }
    double ratio = 16000.0 / in_fmt.sampleRate;
    [in installTapOnBus:0 bufferSize:4096 format:in_fmt block:^(AVAudioPCMBuffer *buf, AVAudioTime *when) {
        (void)when;
        AVAudioFrameCount cap = (AVAudioFrameCount)(buf.frameLength * ratio) + 32;
        AVAudioPCMBuffer *out = [[AVAudioPCMBuffer alloc] initWithPCMFormat:out_fmt frameCapacity:cap];
        __block BOOL given = NO;
        NSError *err = nil;
        [conv convertToBuffer:out error:&err withInputFromBlock:^AVAudioBuffer *(AVAudioPacketCount n, AVAudioConverterInputStatus *status) {
            (void)n;
            if (given) {
                *status = AVAudioConverterInputStatus_NoDataNow;
                return nil;
            }
            given = YES;
            *status = AVAudioConverterInputStatus_HaveData;
            return buf;
        }];
        if (err == nil && out.frameLength > 0) {
            put(out.floatChannelData[0], out.frameLength);
        }
    }];
    NSError *err = nil;
    [engine prepare];
    if (![engine startAndReturnError:&err]) {
        [in removeTapOnBus:0];
        engine = nil;
        return 4;
    }
    atomic_store(&running, 1);
    return 0;
}

int64_t dam_mic_read(float *x, uint64_t n) {
    uint64_t r = atomic_load(&rd), w = atomic_load(&wr);
    if (r == w) {
        return atomic_load(&running) ? 0 : -1;
    }
    uint64_t k = w - r < n ? w - r : n;
    for (uint64_t i = 0; i < k; i++) {
        x[i] = ring[(r + i) % RING];
    }
    atomic_store(&rd, r + k);
    return (int64_t)k;
}

void dam_mic_stop(void) {
    if (!atomic_load(&running)) {
        return;
    }
    [[engine inputNode] removeTapOnBus:0];
    [engine stop];
    engine = nil;
    conv = nil;
    atomic_store(&running, 0);
}
