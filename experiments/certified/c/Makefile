# Validated computations in Arb (FLINT >= 3). Build: make ENV=<prefix of the FLINT installation>
# (headers in ENV/include, libraries in ENV/lib); binaries go to BUILD.
ENV ?= $(CONDA_PREFIX)
BUILD ?= $(abspath ../../../build/certified)
CERT_DIR := $(abspath ..)
CC := $(if $(wildcard $(ENV)/bin/x86_64-conda-linux-gnu-gcc),$(ENV)/bin/x86_64-conda-linux-gnu-gcc,cc)
# -fopenmp: the planar covers (planar_cover, planar_cover_plan) use OpenMP; the other programs have no pragmas.
CFLAGS := -O2 -Wall -Wextra -fopenmp -std=gnu11 -I$(ENV)/include -DCERT_DIR='"$(CERT_DIR)"'
LDLIBS := -L$(ENV)/lib -Wl,-rpath,$(ENV)/lib -lflint -lmpfr -lgmp -lm

PROGRAMS := certify_point planar_optimum planar_full_hessian run_farfield lipschitz_bnb \
            family_optimum family_global_inner family_global_outer family_global_plan fam_enclosures \
            k16_hessian_certified cap_dual_certified c16_4d_full_hessian \
            planar_cover planar_cover_plan planar_inner_cover planar_inner_hessian planar_farfield
COMMON := arbcert.c nseries.c c16fam.c planar.c
HEADERS := arbcert.h nseries.h c16fam.h c16fam_eval.h planar.h planar_tree.h certread.h

all: $(addprefix $(BUILD)/,$(PROGRAMS))

$(BUILD)/%: %.c $(COMMON) $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $< $(COMMON) $(LDLIBS)

$(BUILD):
	mkdir -p $@

clean:
	rm -f $(addprefix $(BUILD)/,$(PROGRAMS))

.PHONY: all clean
