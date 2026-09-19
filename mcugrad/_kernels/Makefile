# Builds libmcugrad.dylib (macOS) / libmcugrad.so (Linux) next to this file.
CC     ?= cc
CFLAGS  = -O2 -std=c99 -fPIC -shared -Wall -Wextra -pedantic
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  LIB = libmcugrad.dylib
else
  LIB = libmcugrad.so
endif

all: $(LIB)

$(LIB): kernels.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f libmcugrad.dylib libmcugrad.so

.PHONY: all clean
