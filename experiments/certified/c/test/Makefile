# Regression tests of the failure mark of the certificate programs. They are not certificates and
# are not built by the Makefile of the programs.
#   make ENV=<prefix of the FLINT installation>        builds failtest and bandtest into BUILD
#   make run                                           runs both; a failed requirement gives status 1
# failtest.c includes ../nseries.c and bandtest.c includes ../c16fam.c, each with some calls renamed, so
# these two sources are not linked a second time.
ENV ?= $(CONDA_PREFIX)
BUILD ?= $(abspath ../../../../build/certified_test)
SRC := $(abspath ..)
CC := $(if $(wildcard $(ENV)/bin/x86_64-conda-linux-gnu-gcc),$(ENV)/bin/x86_64-conda-linux-gnu-gcc,cc)
CFLAGS := -O2 -Wall -Wextra -fopenmp -std=gnu11 -I$(ENV)/include -I$(SRC) -DCERT_DIR='"$(abspath ../..)"'
LDLIBS := -L$(ENV)/lib -Wl,-rpath,$(ENV)/lib -lflint -lmpfr -lgmp -lm
SOURCES := $(wildcard $(SRC)/*.c $(SRC)/*.h)

all: $(BUILD)/failtest $(BUILD)/bandtest

$(BUILD)/failtest: failtest.c $(SOURCES) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ failtest.c $(SRC)/arbcert.c $(SRC)/c16fam.c $(SRC)/planar.c $(LDLIBS)

$(BUILD)/bandtest: bandtest.c $(SOURCES) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ bandtest.c $(SRC)/arbcert.c $(SRC)/nseries.c $(SRC)/planar.c $(LDLIBS)

$(BUILD):
	mkdir -p $(BUILD)

# bandtest: tolerance 1e-2, initial grid 8^3, three rounds in its second test (about half a minute on one core)
run: all
	$(BUILD)/failtest
	$(BUILD)/bandtest 1e-2 8 3

clean:
	rm -f $(BUILD)/failtest $(BUILD)/bandtest

.PHONY: all run clean
