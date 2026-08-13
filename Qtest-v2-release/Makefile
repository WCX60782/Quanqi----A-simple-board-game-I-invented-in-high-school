CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic
BIN_DIR ?= /tmp

.PHONY: all clean test test-gpu

all: $(BIN_DIR)/quanqi-search $(BIN_DIR)/quanqi-mcts

$(BIN_DIR)/quanqi-search: quanqi_search.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BIN_DIR)/quanqi-mcts: quanqi_mcts.cpp
	$(CXX) $(CXXFLAGS) -pthread -o $@ $<

test: all
	$(BIN_DIR)/quanqi-search --self-test
	$(BIN_DIR)/quanqi-mcts --self-test
	$(BIN_DIR)/quanqi-mcts --simulations 100 --threads 2 --rollout-plies 20

test-gpu:
	python3 quanqi_zero.py test-route-features
	python3 quanqi_zero.py test-advanced-game
	python3 quanqi_zero.py test-search-safety --simulations 2048 --batch-size 128
	python3 quanqi_mcts_gpu.py --self-test --devices 0,1
	python3 quanqi_mcts_gpu.py --simulations 64 --batch-size 16 --rollout-plies 12 --devices 0,1
	python3 quanqi_zero.py evaluate --simulations 16 --batch-size 4 --devices 0

clean:
	rm -f $(BIN_DIR)/quanqi-search $(BIN_DIR)/quanqi-mcts
