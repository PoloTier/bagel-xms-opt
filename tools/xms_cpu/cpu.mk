# SPDX-License-Identifier: GPL-3.0-or-later
# Append to the configured src/Makefile. Use the same compiler, ABI and library.
ifeq ($(strip $(CPU_DIR)),)
$(error Set CPU_DIR to the directory produced by tools/xms_cpu/prepare.py)
endif
cpu_dir := $(abspath $(CPU_DIR))
cpu_guess := $(cpu_dir)/src/wfn/active_guess
cpu_units := CASPT2 MSCASPT2 cpcasscf ao_panels gradeval_base gcompute caspt2grad_eval driver
cpu_objects := $(addprefix $(cpu_dir)/,$(addsuffix .o,$(cpu_units)))
cpu_selector := $(addprefix $(cpu_guess)/,active_guess.o targets.o select.o)
cpu_cxx = $(CXX) -I"$(cpu_dir)" $(DEFS) $(DEFAULT_INCLUDES) $(INCLUDES) \
          $(AM_CPPFLAGS) $(CPPFLAGS) $(AM_CXXFLAGS) $(CXXFLAGS) -MMD -MP

.PHONY: xms-cpu
xms-cpu: $(cpu_dir)/xms-cpu

# The pinned selector expects a Reference constructor with one extra argument.
# Adapt only its local copy. Keep its headers private to the comparison driver.
$(cpu_guess)/.prepared:
	test -f "$(FORK)/src/wfn/active_guess/active_guess.cc"
	mkdir -p "$(cpu_guess)"
	cp "$(FORK)"/src/wfn/active_guess/* "$(cpu_guess)/"
	sed 's/rhf.geom(),rhf.hcore(),rotated/rhf.geom(),rotated/' \
	  "$(FORK)/src/wfn/active_guess/active_guess.cc" > "$(cpu_guess)/active_guess.cc"
	touch "$@"

$(cpu_dir)/driver.o: $(cpu_guess)/.prepared
$(cpu_objects): $(cpu_dir)/%.o: $(cpu_dir)/%.cc
	$(cpu_cxx) -c "$<" -o "$@"
$(cpu_selector): $(cpu_guess)/%.o: $(cpu_guess)/.prepared
	$(cpu_cxx) -c "$(cpu_guess)/$*.cc" -o "$@"
$(cpu_guess)/%.h: ;
$(cpu_dir)/xms-cpu: $(cpu_objects) $(cpu_selector) $(libdir)/libbagel.so
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -rdynamic -o "$@" $(filter %.o,$^) \
	  -Wl,-rpath,"$(libdir)" "$(libdir)/libbagel.so" $(LIBS)

-include $(cpu_objects:.o=.d) $(cpu_selector:.o=.d)
