MPICC ?= mpicc
CFLAGS ?= -O2 -fPIC -Wall

all: librma_scratch_pool.so

librma_scratch_pool.so: rma_scratch_pool.c
	$(MPICC) -shared $(CFLAGS) -o $@ $< -lpthread -ldl

clean:
	rm -f librma_scratch_pool.so

.PHONY: all clean
