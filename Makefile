ifeq ($(OS),Windows_NT)
EXE ?= duckfish.exe
else
EXE ?= duckfish
endif

.PHONY: all

all:
	$(MAKE) -C src EXE="$(EXE)" build
