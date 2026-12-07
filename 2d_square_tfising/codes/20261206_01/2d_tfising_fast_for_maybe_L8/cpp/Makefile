# Portable Makefile for projected_vmc_2d_tfising_mpi
#
# Examples:
#   macOS / MacPorts OpenMPI:
#     make PROFILE=mac EIGEN=/opt/local/include/eigen3
#
#   macOS / Homebrew OpenMPI + custom Eigen:
#     make PROFILE=mac EIGEN=$HOME/Documents/eigen/eigen-5.0.1
#
#   ohtaka, GCC + OpenMPI:
#     module purge
#     module load gcc/10.1.0 openmpi/4.0.4-gcc-10.1.0
#     make PROFILE=ohtaka-gcc EIGEN=$HOME/local/include/eigen3
#
#   ohtaka, Intel compiler + Intel MPI:
#     module purge
#     module load intel_compiler/2020.4.304 intel_mpi/2020.4.304
#     make PROFILE=ohtaka-intel EIGEN=$HOME/local/include/eigen3

PROFILE ?= mac
TARGET = projected_vmc_2d_tfising_mpi
SOURCE = projected_vmc_2d_tfising_mpi.cpp

ifeq ($(PROFILE),mac)
CXX = mpicxx
EIGEN ?= /opt/local/include/eigen3
OMPFLAG ?=
ARCHFLAGS ?=
else ifeq ($(PROFILE),ohtaka-gcc)
CXX = mpicxx
EIGEN ?= $(HOME)/local/include/eigen3
OMPFLAG ?= -fopenmp
ARCHFLAGS ?= -march=znver2
else ifeq ($(PROFILE),ohtaka-intel)
CXX = mpiicpc
EIGEN ?= $(HOME)/local/include/eigen3
OMPFLAG ?= -qopenmp
# Intel classic compiler examples on ohtaka use AVX2-class targeting.
ARCHFLAGS ?= -march=core-avx2
else
$(error Unknown PROFILE=$(PROFILE). Use mac, ohtaka-gcc, or ohtaka-intel)
endif

CPPFLAGS += -I$(EIGEN) -DEIGEN_DONT_PARALLELIZE
CXXFLAGS ?= -O3 -std=c++17 -DNDEBUG
CXXFLAGS += $(ARCHFLAGS) $(OMPFLAG)
LDFLAGS += $(OMPFLAG)

.PHONY: all check clean serial serial-check self-test
all: check $(TARGET)

check:
	@test -f "$(EIGEN)/Eigen/Dense" || (echo "ERROR: $(EIGEN)/Eigen/Dense not found"; echo "Set EIGEN=/path/to/eigen3"; exit 1)
	@command -v $(CXX) >/dev/null || (echo "ERROR: $(CXX) not found"; exit 1)
	@echo "Profile: $(PROFILE)"
	@echo "MPI compiler: $$(command -v $(CXX))"
	@echo "Eigen root: $(EIGEN)"
	@echo "CXXFLAGS: $(CXXFLAGS)"

$(TARGET): $(SOURCE)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# Convenience single-process build for debugging on a machine without MPI.
CXX_SERIAL ?= c++
serial:
	$(CXX_SERIAL) -DVMC_SERIAL $(CPPFLAGS) -O2 -std=c++17 -DNDEBUG $(SOURCE) -o projected_vmc_2d_tfising_serial

serial-check: serial
	./projected_vmc_2d_tfising_serial --self-test

# Run the MPI binary's built-in self-test after a normal build.
self-test: all
	./$(TARGET) --self-test

clean:
	rm -f $(TARGET) projected_vmc_2d_tfising_serial *.o
