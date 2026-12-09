CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++20 -Wall -Wextra -fext-numeric-literals -D_GLIBCXX_ASSERTIONS -fstack-protector-strong
LDLIBS   ?= -lquadmath

all: rys_tmax rys_chebyshev

rys_tmax: rys_tmax.cpp rys_quad_quadmath.hpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDLIBS)

rys_chebyshev: rys_chebyshev.cpp rys_quad_quadmath.hpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDLIBS)

run: rys_tmax
	./rys_tmax

verify: rys_tmax
	./rys_tmax --verbose

cheb: rys_chebyshev
	./rys_chebyshev

clean:
	rm -f rys_tmax rys_chebyshev

.PHONY: all run verify cheb clean
