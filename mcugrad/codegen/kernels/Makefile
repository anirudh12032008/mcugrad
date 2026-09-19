CC ?= cc
EXT := $(if $(filter Darwin,$(shell uname -s)),dylib,so)
LIB := libmgint8.$(EXT)

all: $(LIB)

$(LIB): mg_int8.c mg_int8.h
	$(CC) -O2 -std=c99 -fPIC -shared -Wall -Wextra -pedantic -o $@ mg_int8.c

clean:
	rm -f libmgint8.dylib libmgint8.so

.PHONY: all clean
