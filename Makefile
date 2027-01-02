BLOOD ?= .toolchain/blood-0.0.26/blood

.PHONY: build test test-live check clean

build:
	mkdir -p bin
	$(BLOOD) build dam.main -o bin/tinydam

test:
	$(BLOOD) test

# Live mode against file transcription on a recording (not in git): LIVE_WAV, a 16 kHz mono WAV of Arabic speech,
# at least 20 s, speech from the start; models/ar.tzf and models/silero_vad.onnx.
LIVE_WAV ?=
test-live:
	@test -n "$(LIVE_WAV)" || { echo "test-live: set LIVE_WAV=FILE.wav"; exit 1; }
	TINYDAM_LIVE_WAV=$(LIVE_WAV) $(BLOOD) test --release src/live_tests.blood

check:
	$(BLOOD) check
	$(BLOOD) lint

clean:
	rm -rf bin
