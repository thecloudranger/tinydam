BLOOD ?= .toolchain/blood-0.0.26/blood

.PHONY: build test check clean

build:
	mkdir -p bin
	$(BLOOD) build dam.main -o bin/tinydam

test:
	$(BLOOD) test

check:
	$(BLOOD) check
	$(BLOOD) lint

clean:
	rm -rf bin
