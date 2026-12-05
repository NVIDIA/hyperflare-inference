NVCC ?= nvcc
ARCH ?= sm_120
BUILD_DIR ?= build

BINS := \
	$(BUILD_DIR)/sm120_caps_and_green_ctx \
	$(BUILD_DIR)/pcie_dma_vs_sm_zerocopy \
	$(BUILD_DIR)/doorbell_ce_latency

.PHONY: all clean

all: $(BINS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/sm120_caps_and_green_ctx: sm120_caps_and_green_ctx.cu | $(BUILD_DIR)
	$(NVCC) -O3 -arch=$(ARCH) $< -o $@ -lcuda

$(BUILD_DIR)/pcie_dma_vs_sm_zerocopy: pcie_dma_vs_sm_zerocopy.cu | $(BUILD_DIR)
	$(NVCC) -O3 -arch=$(ARCH) $< -o $@ -lcuda -lcublas

$(BUILD_DIR)/doorbell_ce_latency: doorbell_ce_latency.cu | $(BUILD_DIR)
	$(NVCC) -O3 -arch=$(ARCH) $< -o $@ -lcuda -lpthread

clean:
	rm -rf $(BUILD_DIR)
