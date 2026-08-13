#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef QUANQI_PYTHON
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#endif

namespace {

constexpr int kSize = 65;
constexpr int kCells = kSize * kSize;
constexpr int kCenter = 33;
constexpr int kWhite = 1;
constexpr int kBlack = 2;
constexpr int kDraw = 3;
// After WHITE completes a ring the game continues for this many plies
// (5 rounds = both players move five times).
constexpr int kExtensionPlies = 8;
// v2 rules:
//   * a move that would create a "plus" of five same-colour stones (a centre
//     stone with four orthogonally adjacent stones) is illegal for both players
//   * WHITE completing a ring opens an 8-ply extension: BLACK may counter-kill
//     with a larger ring (equal = draw, fewer/none = WHITE wins); the largest
//     ring score is used; BLACK completing a ring during normal play wins.

struct Move {
    int x;
    int y;
};

int otherPlayer(int player) {
    return player == kWhite ? kBlack : kWhite;
}

class GameState {
public:
    GameState() {
        play({kCenter, kCenter}, kWhite);
    }

    bool createsCross(Move move, int color) const {
        auto cell = [&](int dx, int dy) -> int {
            const int x = move.x + dx;
            const int y = move.y + dy;
            return inBounds(x, y) ? board_[indexOf(x, y)] : 0;
        };
        // A plus centred on the newly placed stone.
        if (cell(-1, 0) == color && cell(1, 0) == color
                && cell(0, -1) == color && cell(0, 1) == color) {
            return true;
        }
        // A plus centred on an orthogonally adjacent own stone; the new stone
        // is the fourth arm, so the other three arms must already be `color`.
        constexpr std::array<Move, 4> directions{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
        for (const Move direction : directions) {
            const int cx = move.x + direction.x;
            const int cy = move.y + direction.y;
            if (!inBounds(cx, cy) || board_[indexOf(cx, cy)] != color) {
                continue;
            }
            int arms = 0;
            for (const Move arm : directions) {
                const int ax = cx + arm.x;
                const int ay = cy + arm.y;
                if (ax == move.x && ay == move.y) {
                    continue;
                }
                if (inBounds(ax, ay) && board_[indexOf(ax, ay)] == color) {
                    ++arms;
                }
            }
            if (arms == 3) {
                return true;
            }
        }
        return false;
    }

    bool isLegal(Move move, int color) const {
        if (!inBounds(move.x, move.y) || board_[indexOf(move.x, move.y)] != 0) {
            return false;
        }
        constexpr std::array<Move, 4> directions{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
        bool adjacent = false;
        for (const Move direction : directions) {
            const int x = move.x + direction.x;
            const int y = move.y + direction.y;
            if (inBounds(x, y) && board_[indexOf(x, y)] != 0) {
                adjacent = true;
                break;
            }
        }
        if (!adjacent) {
            return false;
        }
        // A plus of five same-colour stones is forbidden for both players.
        return !createsCross(move, color);
    }

    void play(Move move, int color) {
        extensionStack_.push_back(
                {extensionActive_, extensionPliesLeft_, whiteRingScore_});
        board_[indexOf(move.x, move.y)] = static_cast<std::uint8_t>(color);
        stones_.push_back(move);
    }

    void undo(Move move) {
        board_[indexOf(move.x, move.y)] = 0;
        stones_.pop_back();
        const std::array<int, 3> snapshot = extensionStack_.back();
        extensionStack_.pop_back();
        extensionActive_ = snapshot[0] != 0;
        extensionPliesLeft_ = snapshot[1];
        whiteRingScore_ = snapshot[2];
    }

    std::vector<Move> legalMoves(int color) const {
        std::vector<Move> moves;
        std::array<std::uint8_t, kCells> added{};
        constexpr std::array<Move, 4> directions{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
        for (const Move stone : stones_) {
            for (const Move direction : directions) {
                const Move candidate{stone.x + direction.x, stone.y + direction.y};
                if (!inBounds(candidate.x, candidate.y)) {
                    continue;
                }
                const int index = indexOf(candidate.x, candidate.y);
                if (board_[index] == 0 && !added[index]) {
                    added[index] = 1;
                    if (!createsCross(candidate, color)) {
                        moves.push_back(candidate);
                    }
                }
            }
        }
        return moves;
    }

    int adjacentCount(Move move, int color) const {
        int count = 0;
        constexpr std::array<Move, 4> directions{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
        for (const Move direction : directions) {
            const int x = move.x + direction.x;
            const int y = move.y + direction.y;
            if (inBounds(x, y) && board_[indexOf(x, y)] == color) {
                ++count;
            }
        }
        return count;
    }

    bool hasRing(int targetColor, bool useLocal = true) const {
        int minX = kSize;
        int maxX = -1;
        int minY = kSize;
        int maxY = -1;
        for (const Move stone : stones_) {
            minX = std::min(minX, stone.x);
            maxX = std::max(maxX, stone.x);
            minY = std::min(minY, stone.y);
            maxY = std::max(maxY, stone.y);
        }
        if (useLocal && minX > 0 && maxX < kSize - 1
                && minY > 0 && maxY < kSize - 1) {
            --minX;
            ++maxX;
            --minY;
            ++maxY;
            const int height = maxX - minX + 1;
            const int width = maxY - minY + 1;
            std::array<std::uint8_t, kCells> localExternal{};
            std::array<int, kCells> localQueue{};
            int localHead = 0;
            int localTail = 0;
            auto localIndex = [width](int x, int y) {
                return x * width + y;
            };
            auto addLocalExternal = [&](int localX, int localY) {
                const int index = localIndex(localX, localY);
                if (board_[indexOf(minX + localX, minY + localY)] != targetColor
                        && !localExternal[index]) {
                    localExternal[index] = 1;
                    localQueue[localTail++] = index;
                }
            };
            for (int localX = 0; localX < height; ++localX) {
                addLocalExternal(localX, 0);
                addLocalExternal(localX, width - 1);
            }
            for (int localY = 0; localY < width; ++localY) {
                addLocalExternal(0, localY);
                addLocalExternal(height - 1, localY);
            }

            constexpr std::array<Move, 4> localDirections{{
                {-1, 0}, {1, 0}, {0, -1}, {0, 1},
            }};
            while (localHead < localTail) {
                const int index = localQueue[localHead++];
                const int localX = index / width;
                const int localY = index % width;
                for (const Move direction : localDirections) {
                    const int nextX = localX + direction.x;
                    const int nextY = localY + direction.y;
                    if (nextX < 0 || nextX >= height || nextY < 0 || nextY >= width) {
                        continue;
                    }
                    const int next = localIndex(nextX, nextY);
                    if (!localExternal[next]
                            && board_[indexOf(minX + nextX, minY + nextY)] != targetColor) {
                        localExternal[next] = 1;
                        localQueue[localTail++] = next;
                    }
                }
            }

            for (int localX = 1; localX < height - 1; ++localX) {
                for (int localY = 1; localY < width - 1; ++localY) {
                    const int index = localIndex(localX, localY);
                    if (board_[indexOf(minX + localX, minY + localY)] != targetColor) {
                        if (!localExternal[index]) {
                            return true;
                        }
                        continue;
                    }
                    bool touchesExternal = false;
                    for (const Move direction : localDirections) {
                        if (localExternal[localIndex(
                                    localX + direction.x, localY + direction.y)]) {
                            touchesExternal = true;
                            break;
                        }
                    }
                    if (!touchesExternal) {
                        return true;
                    }
                }
            }
            return false;
        }

        std::array<std::uint8_t, kCells> external{};
        std::array<std::uint8_t, kCells> visited{};
        std::array<int, kCells> queue{};
        std::array<int, kCells> component{};
        int head = 0;
        int tail = 0;

        auto addExternal = [&](int x, int y) {
            const int index = indexOf(x, y);
            if (board_[index] != targetColor && !external[index]) {
                external[index] = 1;
                queue[tail++] = index;
            }
        };
        for (int coordinate = 0; coordinate < kSize; ++coordinate) {
            addExternal(coordinate, 0);
            addExternal(coordinate, kSize - 1);
            addExternal(0, coordinate);
            addExternal(kSize - 1, coordinate);
        }

        constexpr std::array<Move, 4> directions{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
        while (head < tail) {
            const int index = queue[head++];
            const int x = index / kSize;
            const int y = index % kSize;
            for (const Move direction : directions) {
                const int nx = x + direction.x;
                const int ny = y + direction.y;
                if (!inBounds(nx, ny)) {
                    continue;
                }
                const int neighbor = indexOf(nx, ny);
                if (!external[neighbor] && board_[neighbor] != targetColor) {
                    external[neighbor] = 1;
                    queue[tail++] = neighbor;
                }
            }
        }

        for (int start = 0; start < kCells; ++start) {
            if (external[start] || visited[start]) {
                continue;
            }
            head = 0;
            tail = 0;
            queue[tail++] = start;
            visited[start] = 1;
            int componentSize = 0;
            bool touchesBorder = false;
            while (head < tail) {
                const int index = queue[head++];
                component[componentSize++] = index;
                const int x = index / kSize;
                const int y = index % kSize;
                if (x == 0 || x == kSize - 1 || y == 0 || y == kSize - 1) {
                    touchesBorder = true;
                }
                for (const Move direction : directions) {
                    const int nx = x + direction.x;
                    const int ny = y + direction.y;
                    if (!inBounds(nx, ny)) {
                        continue;
                    }
                    const int neighbor = indexOf(nx, ny);
                    if (!external[neighbor] && !visited[neighbor]) {
                        visited[neighbor] = 1;
                        queue[tail++] = neighbor;
                    }
                }
            }
            if (touchesBorder) {
                continue;
            }

            int boundarySize = 0;
            for (int offset = 0; offset < componentSize; ++offset) {
                const int index = component[offset];
                if (board_[index] != targetColor) {
                    continue;
                }
                const int x = index / kSize;
                const int y = index % kSize;
                for (const Move direction : directions) {
                    const int nx = x + direction.x;
                    const int ny = y + direction.y;
                    if (inBounds(nx, ny) && external[indexOf(nx, ny)]) {
                        ++boundarySize;
                        break;
                    }
                }
            }
            if (boundarySize > 0 && componentSize > boundarySize) {
                return true;
            }
        }
        return false;
    }

    std::size_t stoneCount() const {
        return stones_.size();
    }

    const std::array<std::uint8_t, kCells>& board() const {
        return board_;
    }

    bool extensionActive() const {
        return extensionActive_;
    }

    int extensionPliesLeft() const {
        return extensionPliesLeft_;
    }

    int whiteRingScore() const {
        return whiteRingScore_;
    }

    int ringScore(int targetColor) const {
        if (!hasRing(targetColor)) {
            return 0;
        }
        std::array<std::uint8_t, kCells> external{};
        std::array<int, kCells> queue{};
        int head = 0;
        int tail = 0;
        auto addExternal = [&](int x, int y) {
            const int index = indexOf(x, y);
            if (board_[index] != targetColor && !external[index]) {
                external[index] = 1;
                queue[tail++] = index;
            }
        };
        for (int coordinate = 0; coordinate < kSize; ++coordinate) {
            addExternal(coordinate, 0);
            addExternal(coordinate, kSize - 1);
            addExternal(0, coordinate);
            addExternal(kSize - 1, coordinate);
        }
        constexpr std::array<Move, 4> directions{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
        while (head < tail) {
            const int index = queue[head++];
            const int x = index / kSize;
            const int y = index % kSize;
            for (const Move direction : directions) {
                const int nx = x + direction.x;
                const int ny = y + direction.y;
                if (!inBounds(nx, ny)) {
                    continue;
                }
                const int neighbor = indexOf(nx, ny);
                if (!external[neighbor] && board_[neighbor] != targetColor) {
                    external[neighbor] = 1;
                    queue[tail++] = neighbor;
                }
            }
        }
        std::array<std::uint8_t, kCells> visited{};
        int best = 0;
        for (int start = 0; start < kCells; ++start) {
            if (external[start] || visited[start] || board_[start] == targetColor) {
                continue;
            }
            head = 0;
            tail = 0;
            queue[tail++] = start;
            visited[start] = 1;
            int count = 0;
            while (head < tail) {
                const int index = queue[head++];
                ++count;
                const int x = index / kSize;
                const int y = index % kSize;
                for (const Move direction : directions) {
                    const int nx = x + direction.x;
                    const int ny = y + direction.y;
                    if (!inBounds(nx, ny)) {
                        continue;
                    }
                    const int neighbor = indexOf(nx, ny);
                    if (!external[neighbor] && !visited[neighbor]
                            && board_[neighbor] != targetColor) {
                        visited[neighbor] = 1;
                        queue[tail++] = neighbor;
                    }
                }
            }
            best = std::max(best, count);
        }
        return best;
    }

    // Resolve the game after `color` just placed a stone. Returns 0 (keep
    // playing), kWhite, kBlack, or kDraw. Advances the extension state, so it
    // is only used in forward game play / search paths, never with undo.
    int resultAfterPlay(int color) {
        if (extensionActive_) {
            --extensionPliesLeft_;
            if (color == kWhite && hasRing(kWhite)) {
                whiteRingScore_ = std::max(whiteRingScore_, ringScore(kWhite));
            }
            if (color == kBlack && hasRing(kBlack)) {
                const int blackScore = ringScore(kBlack);
                if (blackScore > whiteRingScore_) {
                    return kBlack;
                }
                if (blackScore == whiteRingScore_) {
                    return kDraw;
                }
                return kWhite;
            }
            if (extensionPliesLeft_ <= 0) {
                return kWhite;  // BLACK never counter-killed -> 判黑负
            }
            return 0;
        }
        if (color == kBlack && hasRing(kBlack)) {
            return kBlack;
        }
        if (color == kWhite && hasRing(kWhite)) {
            extensionActive_ = true;
            extensionPliesLeft_ = kExtensionPlies;
            whiteRingScore_ = ringScore(kWhite);
            return 0;
        }
        return 0;
    }

private:
    static bool inBounds(int x, int y) {
        return x >= 0 && x < kSize && y >= 0 && y < kSize;
    }

    static int indexOf(int x, int y) {
        return x * kSize + y;
    }

    std::array<std::uint8_t, kCells> board_{};
    std::vector<Move> stones_;
    bool extensionActive_ = false;
    int extensionPliesLeft_ = 0;
    int whiteRingScore_ = 0;
    std::vector<std::array<int, 3>> extensionStack_;
};

struct TacticalMoves {
    std::vector<Move> moves;
    int forcedWinner = 0;
    bool immediateWin = false;
    bool forcedBlock = false;
    bool doubleThreat = false;
    bool forkAttack = false;
    bool forkDefense = false;
};

std::vector<Move> winningMoves(GameState& state, int color,
                               const std::vector<Move>& legal) {
    std::vector<Move> result;
    for (const Move move : legal) {
        if (!state.isLegal(move, color)) {
            continue;
        }
        state.play(move, color);
        // v2: only BLACK completing a ring is an immediate win; WHITE's ring
        // opens the 10-ply extension instead.
        const bool wins = color == kBlack && state.hasRing(color);
        state.undo(move);
        if (wins) {
            result.push_back(move);
        }
    }
    return result;
}

std::vector<Move> forkingMoves(GameState& state, int player,
                               const std::vector<Move>& legal) {
    std::vector<Move> result;
    const int opponent = otherPlayer(player);
    for (const Move move : legal) {
        if (!state.isLegal(move, player)) {
            continue;
        }
        state.play(move, player);
        const std::vector<Move> replies = state.legalMoves(opponent);
        const std::vector<Move> opponentWins = winningMoves(state, opponent, replies);
        if (opponentWins.empty()) {
            const std::vector<Move> ownWins = winningMoves(state, player, replies);
            if (ownWins.size() >= 2) {
                result.push_back(move);
            }
        }
        state.undo(move);
    }
    return result;
}

std::vector<Move> forcingChainMoves(GameState& state, int player,
                                    const std::vector<Move>& legal) {
    std::vector<Move> result;
    const int opponent = otherPlayer(player);
    for (const Move move : legal) {
        if (!state.isLegal(move, player)) {
            continue;
        }
        state.play(move, player);
        if (!state.hasRing(player)) {
            const std::vector<Move> replies = state.legalMoves(opponent);
            const std::vector<Move> opponentWins = winningMoves(state, opponent, replies);
            const std::vector<Move> ownWins = winningMoves(state, player, replies);
            if (opponentWins.empty() && ownWins.size() == 1) {
                const Move forcedBlock = ownWins.front();
                if (!state.isLegal(forcedBlock, opponent)) {
                    state.undo(move);
                    continue;
                }
                state.play(forcedBlock, opponent);
                const std::vector<Move> continuations = state.legalMoves(player);
                if (!state.hasRing(opponent)
                        && (!winningMoves(state, player, continuations).empty()
                            || !forkingMoves(state, player, continuations).empty())) {
                    result.push_back(move);
                }
                state.undo(forcedBlock);
            }
        }
        state.undo(move);
    }
    return result;
}

TacticalMoves pruneMoves(GameState& state, int player, bool rootSymmetry,
                         bool findForkAttack) {
    TacticalMoves result;
    const int opponent = otherPlayer(player);
    std::vector<Move> legal = state.legalMoves(player);
    std::vector<Move> wins = winningMoves(state, player, legal);
    if (!wins.empty()) {
        result.moves = std::move(wins);
        result.immediateWin = true;
        return result;
    }

    // Opponent wins among the player's own legal moves (blockable threats).
    std::vector<Move> opponentWins = winningMoves(state, opponent, legal);
    // Also scan the few opponent-legal cells the player cannot occupy (e.g.
    // they would form a forbidden cross for the player). Such a threat is
    // unblockable -> forced loss, so it must be seen even though it is not in
    // the player's legal list.
    const std::vector<Move> opponentLegal = state.legalMoves(opponent);
    for (const Move threat : opponentLegal) {
        const bool playerPlayable = std::find_if(legal.begin(), legal.end(),
                [&](const Move& candidate) {
                    return candidate.x == threat.x && candidate.y == threat.y;
                }) != legal.end();
        if (playerPlayable) {
            continue;
        }
        state.play(threat, opponent);
        const bool wins = opponent == kBlack && state.hasRing(opponent);
        state.undo(threat);
        if (wins) {
            opponentWins.push_back(threat);
        }
    }
    if (opponentWins.size() >= 2) {
        result.forcedWinner = opponent;
        result.doubleThreat = true;
        return result;
    }
    if (opponentWins.size() == 1) {
        const Move block = opponentWins.front();
        const bool playable = std::find_if(legal.begin(), legal.end(),
                [&](const Move& candidate) {
                    return candidate.x == block.x && candidate.y == block.y;
                }) != legal.end();
        if (!playable) {
            // The only opponent threat cannot be occupied by the player.
            result.forcedWinner = opponent;
            result.doubleThreat = true;
            return result;
        }
        state.play(block, player);
        const std::vector<Move> replies = state.legalMoves(opponent);
        const bool blockSurvives = winningMoves(state, opponent, replies).empty();
        state.undo(block);
        if (blockSurvives) {
            result.moves.assign(1, block);
            result.forcedBlock = true;
        } else {
            result.forcedWinner = opponent;
            result.doubleThreat = true;
        }
        return result;
    }

    if (findForkAttack) {
        const std::vector<Move> allLegal = legal;
        std::vector<Move> nonSuicidal;
        for (const Move move : allLegal) {
            state.play(move, player);
            const std::vector<Move> replies = state.legalMoves(opponent);
            if (winningMoves(state, opponent, replies).empty()) {
                nonSuicidal.push_back(move);
            }
            state.undo(move);
        }
        if (!nonSuicidal.empty()) {
            legal = std::move(nonSuicidal);
        }

        std::vector<Move> forks = forkingMoves(state, player, legal);
        if (!forks.empty()) {
            result.moves = std::move(forks);
            result.forkAttack = true;
            return result;
        }

        std::vector<Move> safeFromForcedAttacks;
        for (const Move move : legal) {
            state.play(move, player);
            const std::vector<Move> replies = state.legalMoves(opponent);
            if (forkingMoves(state, opponent, replies).empty()
                    && forcingChainMoves(state, opponent, replies).empty()) {
                safeFromForcedAttacks.push_back(move);
            }
            state.undo(move);
        }
        if (!safeFromForcedAttacks.empty()) {
            legal = std::move(safeFromForcedAttacks);
        }

        std::vector<Move> opponentForks = forkingMoves(state, opponent, allLegal);
        std::vector<Move> opponentChains;
        if (opponentForks.empty()) {
            opponentChains = forcingChainMoves(state, opponent, allLegal);
        }
        if (!opponentForks.empty() || !opponentChains.empty()) {
            std::vector<Move> safeBlocks;
            for (const Move block : legal) {
                state.play(block, player);
                const std::vector<Move> replies = state.legalMoves(opponent);
                if (winningMoves(state, opponent, replies).empty()
                        && forkingMoves(state, opponent, replies).empty()
                        && forcingChainMoves(state, opponent, replies).empty()) {
                    safeBlocks.push_back(block);
                }
                state.undo(block);
            }
            if (!safeBlocks.empty()) {
                result.moves = std::move(safeBlocks);
                result.forkDefense = true;
                return result;
            }
        }
    }

    if (rootSymmetry && state.stoneCount() == 1 && !legal.empty()) {
        result.moves.assign(1, legal.front());
    } else {
        result.moves = std::move(legal);
    }
    return result;
}

struct Node {
    explicit Node(Move nodeMove = {-1, -1}, double nodePrior = 1.0)
            : move(nodeMove), prior(nodePrior) {}

    Move move;
    double prior;
    std::atomic<std::uint64_t> visits{0};
    std::atomic<double> valueSum{0.0};
    std::atomic<int> virtualLoss{0};
    std::mutex mutex;
    bool initialized = false;
    bool evaluated = false;
    bool evaluationPending = false;
    int forcedWinner = 0;
    std::vector<Move> unexpanded;
    std::vector<std::unique_ptr<Node>> children;
};

void atomicAdd(std::atomic<double>& target, double increment) {
    double current = target.load(std::memory_order_relaxed);
    while (!target.compare_exchange_weak(current, current + increment,
                                         std::memory_order_relaxed,
                                         std::memory_order_relaxed)) {
    }
}

struct Config {
    std::uint64_t simulations = 100000;
    int threads = std::max(1u, std::thread::hardware_concurrency());
    int rolloutPlies = 128;
    int rolloutTacticalPlies = 8;
    double exploration = std::sqrt(2.0);
    double virtualLossWeight = 1.0;
    std::uint64_t seed = 0x60782ULL;
    bool rootSymmetry = true;
    std::vector<Move> initialMoves;
};

struct MctsStats {
    std::atomic<std::uint64_t> completed{0};
    std::atomic<std::uint64_t> blackWins{0};
    std::atomic<std::uint64_t> whiteWins{0};
    std::atomic<std::uint64_t> draws{0};
    std::atomic<std::uint64_t> immediateWinNodes{0};
    std::atomic<std::uint64_t> forcedBlockNodes{0};
    std::atomic<std::uint64_t> doubleThreatNodes{0};
    std::atomic<std::uint64_t> forkAttackNodes{0};
    std::atomic<std::uint64_t> forkDefenseNodes{0};
};

class Mcts {
public:
    explicit Mcts(Config config) : config_(std::move(config)) {
        int player = kBlack;
        for (const Move move : config_.initialMoves) {
            if (!rootState_.isLegal(move, player)) {
                throw std::runtime_error("illegal initial move (" + std::to_string(move.x)
                                         + "," + std::to_string(move.y) + ")");
            }
            rootState_.play(move, player);
            const int result = rootState_.resultAfterPlay(player);
            if (result == kBlack || result == kWhite || result == kDraw) {
                throw std::runtime_error("initial move sequence already contains a winner");
            }
            player = otherPlayer(player);
        }
        rootPlayer_ = player;
    }

    void run() {
        std::atomic<std::uint64_t> nextSimulation{0};
        std::vector<std::thread> workers;
        workers.reserve(config_.threads);
        for (int threadIndex = 0; threadIndex < config_.threads; ++threadIndex) {
            workers.emplace_back([&, threadIndex] {
                std::mt19937_64 random(config_.seed
                        + 0x9e3779b97f4a7c15ULL * static_cast<std::uint64_t>(threadIndex + 1));
                while (nextSimulation.fetch_add(1, std::memory_order_relaxed)
                        < config_.simulations) {
                    simulate(random);
                }
            });
        }
        for (std::thread& worker : workers) {
            worker.join();
        }
    }

    void printResults(double seconds) {
        std::lock_guard<std::mutex> lock(root_.mutex);
        std::vector<Node*> children;
        for (const auto& child : root_.children) {
            children.push_back(child.get());
        }
        std::sort(children.begin(), children.end(), [](const Node* left, const Node* right) {
            return left->visits.load() > right->visits.load();
        });

        std::cout << "simulations=" << stats_.completed.load()
                  << " threads=" << config_.threads
                  << " seconds=" << std::fixed << std::setprecision(3) << seconds
                  << " simulations_per_second="
                  << (seconds > 0.0 ? stats_.completed.load() / seconds : 0.0) << '\n';
        std::cout << "black_rollout_wins=" << stats_.blackWins.load()
                  << " white_rollout_wins=" << stats_.whiteWins.load()
                  << " draws=" << stats_.draws.load() << '\n';
        std::cout << "pruned_immediate_win_nodes=" << stats_.immediateWinNodes.load()
                  << " pruned_forced_block_nodes=" << stats_.forcedBlockNodes.load()
                  << " pruned_double_threat_nodes=" << stats_.doubleThreatNodes.load()
                  << " root_fork_attack_nodes=" << stats_.forkAttackNodes.load()
                  << " root_fork_defense_nodes=" << stats_.forkDefenseNodes.load() << '\n';
        std::cout << "move,visits,black_value\n";
        for (const Node* child : children) {
            const std::uint64_t visits = child->visits.load();
            const double value = visits == 0 ? 0.0 : child->valueSum.load() / visits;
            std::cout << child->move.x << ':' << child->move.y << ',' << visits << ','
                      << std::setprecision(6) << value << '\n';
        }
    }

private:
    void initializeNode(Node& node, GameState& state, int player, bool root) {
        if (node.initialized) {
            return;
        }
        TacticalMoves tactical = pruneMoves(
                state, player,
                root && config_.rootSymmetry && config_.initialMoves.empty(), root);
        node.forcedWinner = tactical.forcedWinner;
        node.unexpanded = std::move(tactical.moves);
        if (tactical.immediateWin) {
            stats_.immediateWinNodes.fetch_add(1, std::memory_order_relaxed);
        }
        if (tactical.forcedBlock) {
            stats_.forcedBlockNodes.fetch_add(1, std::memory_order_relaxed);
        }
        if (tactical.doubleThreat) {
            stats_.doubleThreatNodes.fetch_add(1, std::memory_order_relaxed);
        }
        if (tactical.forkAttack) {
            stats_.forkAttackNodes.fetch_add(1, std::memory_order_relaxed);
        }
        if (tactical.forkDefense) {
            stats_.forkDefenseNodes.fetch_add(1, std::memory_order_relaxed);
        }
        node.initialized = true;
    }

    Node* selectChild(Node& node, int player) const {
        Node* best = nullptr;
        double bestScore = -std::numeric_limits<double>::infinity();
        const double parentLog = std::log(static_cast<double>(
                std::max<std::uint64_t>(1, node.visits.load(std::memory_order_relaxed))));
        for (const auto& childOwner : node.children) {
            Node* child = childOwner.get();
            const std::uint64_t visits = child->visits.load(std::memory_order_relaxed);
            const double mean = visits == 0 ? 0.0
                    : child->valueSum.load(std::memory_order_relaxed) / visits;
            const double exploitation = player == kBlack ? mean : -mean;
            const double exploration = config_.exploration
                    * std::sqrt(parentLog / std::max<std::uint64_t>(1, visits));
            const double virtualPenalty = config_.virtualLossWeight
                    * child->virtualLoss.load(std::memory_order_relaxed);
            const double score = exploitation + exploration - virtualPenalty;
            if (score > bestScore) {
                bestScore = score;
                best = child;
            }
        }
        return best;
    }

    Move weightedRolloutMove(GameState& state, int player,
                             const std::vector<Move>& legal,
                             std::mt19937_64& random) const {
        std::vector<int> weights;
        weights.reserve(legal.size());
        for (const Move move : legal) {
            const int own = state.adjacentCount(move, player);
            const int opponent = state.adjacentCount(move, otherPlayer(player));
            weights.push_back(1 + own * own * 4 + opponent * 2);
        }
        std::discrete_distribution<std::size_t> distribution(weights.begin(), weights.end());
        return legal[distribution(random)];
    }

    int rollout(GameState& state, int player, std::mt19937_64& random) const {
        for (int ply = 0; ply < config_.rolloutPlies; ++ply) {
            std::vector<Move> legal = state.legalMoves(player);
            if (legal.empty()) {
                return 0;
            }

            Move selected{-1, -1};
            if (ply < config_.rolloutTacticalPlies) {
                std::vector<Move> wins = winningMoves(state, player, legal);
                if (!wins.empty()) {
                    std::uniform_int_distribution<std::size_t> pick(0, wins.size() - 1);
                    return player;
                }
                std::vector<Move> opponentWins = winningMoves(state, otherPlayer(player), legal);
                if (opponentWins.size() >= 2) {
                    return otherPlayer(player);
                }
                if (opponentWins.size() == 1) {
                    selected = opponentWins.front();
                }
            }
            if (selected.x < 0) {
                selected = weightedRolloutMove(state, player, legal, random);
            }
            state.play(selected, player);
            const int result = state.resultAfterPlay(player);
            if (result == kBlack) {
                return kBlack;
            }
            if (result == kWhite) {
                return kWhite;
            }
            if (result == kDraw) {
                return 0;
            }
            player = otherPlayer(player);
        }
        return 0;
    }

    void simulate(std::mt19937_64& random) {
        GameState state = rootState_;
        Node* node = &root_;
        int player = rootPlayer_;
        std::vector<Node*> path;
        path.push_back(node);
        int winner = 0;

        while (true) {
            Move selected{-1, -1};
            Node* child = nullptr;
            bool expanded = false;
            {
                std::lock_guard<std::mutex> lock(node->mutex);
                initializeNode(*node, state, player, node == &root_);
                if (node->forcedWinner != 0) {
                    winner = node->forcedWinner;
                    break;
                }
                if (!node->unexpanded.empty()) {
                    std::uniform_int_distribution<std::size_t> pick(
                            0, node->unexpanded.size() - 1);
                    const std::size_t index = pick(random);
                    selected = node->unexpanded[index];
                    node->unexpanded[index] = node->unexpanded.back();
                    node->unexpanded.pop_back();
                    node->children.push_back(std::make_unique<Node>(selected));
                    child = node->children.back().get();
                    expanded = true;
                } else if (!node->children.empty()) {
                    child = selectChild(*node, player);
                    selected = child->move;
                } else {
                    break;
                }
                child->virtualLoss.fetch_add(1, std::memory_order_relaxed);
            }

            state.play(selected, player);
            node = child;
            path.push_back(node);
            const int result = state.resultAfterPlay(player);
            if (result == kBlack || result == kWhite || result == kDraw) {
                winner = result == kDraw ? 0 : result;
                break;
            }
            player = otherPlayer(player);
            if (expanded) {
                winner = rollout(state, player, random);
                break;
            }
        }

        const double value = winner == kBlack ? 1.0 : winner == kWhite ? -1.0 : 0.0;
        for (std::size_t index = 0; index < path.size(); ++index) {
            Node* visited = path[index];
            visited->visits.fetch_add(1, std::memory_order_relaxed);
            atomicAdd(visited->valueSum, value);
            if (index > 0) {
                visited->virtualLoss.fetch_sub(1, std::memory_order_relaxed);
            }
        }
        stats_.completed.fetch_add(1, std::memory_order_relaxed);
        if (winner == kBlack) {
            stats_.blackWins.fetch_add(1, std::memory_order_relaxed);
        } else if (winner == kWhite) {
            stats_.whiteWins.fetch_add(1, std::memory_order_relaxed);
        } else {
            stats_.draws.fetch_add(1, std::memory_order_relaxed);
        }
    }

    Config config_;
    GameState rootState_;
    int rootPlayer_ = kBlack;
    Node root_;
    MctsStats stats_;
};

#ifdef QUANQI_PYTHON

class GpuTree {
public:
    GpuTree(const std::vector<std::pair<int, int>>& initialMoves,
            double exploration, double virtualLossWeight, std::uint64_t seed,
            bool rootSymmetry)
            : exploration_(exploration),
              virtualLossWeight_(virtualLossWeight),
              random_(seed),
              rootSymmetry_(rootSymmetry),
              hasInitialMoves_(!initialMoves.empty()) {
        int player = kBlack;
        for (const auto& coordinates : initialMoves) {
            const Move move{coordinates.first, coordinates.second};
            if (!rootState_.isLegal(move, player)) {
                throw std::runtime_error("illegal initial move ("
                        + std::to_string(move.x) + "," + std::to_string(move.y) + ")");
            }
            rootState_.play(move, player);
            const int result = rootState_.resultAfterPlay(player);
            if (result == kBlack || result == kWhite || result == kDraw) {
                throw std::runtime_error("initial move sequence already contains a winner");
            }
            player = otherPlayer(player);
        }
        rootPlayer_ = player;
    }

    pybind11::tuple selectBatch(int count) {
        if (count <= 0) {
            throw std::runtime_error("batch size must be positive");
        }
        if (!pendingPaths_.empty()) {
            throw std::runtime_error("previous GPU batch has not been backed up");
        }

        std::vector<GameState> states;
        std::vector<int> players;
        states.reserve(count);
        players.reserve(count);
        for (int attempt = 0; attempt < count; ++attempt) {
            Selection selection = selectOne();
            if (selection.winner != 0) {
                backup(selection.path, selection.winner);
                continue;
            }
            states.push_back(std::move(selection.state));
            players.push_back(selection.player);
            pendingPaths_.push_back(std::move(selection.path));
        }

        pybind11::array_t<std::uint8_t> boards(
                {static_cast<pybind11::ssize_t>(states.size()),
                 static_cast<pybind11::ssize_t>(kSize),
                 static_cast<pybind11::ssize_t>(kSize)});
        auto boardsView = boards.mutable_unchecked<3>();
        for (pybind11::ssize_t batch = 0;
             batch < static_cast<pybind11::ssize_t>(states.size()); ++batch) {
            const auto& board = states[batch].board();
            for (int x = 0; x < kSize; ++x) {
                for (int y = 0; y < kSize; ++y) {
                    boardsView(batch, x, y) = board[x * kSize + y];
                }
            }
        }
        pybind11::array_t<std::uint8_t> playerArray(players.size());
        auto playersView = playerArray.mutable_unchecked<1>();
        for (pybind11::ssize_t index = 0;
             index < static_cast<pybind11::ssize_t>(players.size()); ++index) {
            playersView(index) = static_cast<std::uint8_t>(players[index]);
        }
        return pybind11::make_tuple(std::move(boards), std::move(playerArray));
    }

    void backupBatch(const std::vector<int>& winners) {
        if (winners.size() != pendingPaths_.size()) {
            throw std::runtime_error("winner batch size does not match selected leaves");
        }
        for (std::size_t index = 0; index < winners.size(); ++index) {
            backup(pendingPaths_[index], winners[index]);
        }
        pendingPaths_.clear();
    }

    std::uint64_t completed() const {
        return stats_.completed.load(std::memory_order_relaxed);
    }

    pybind11::dict results() const {
        pybind11::dict result;
        result["completed"] = stats_.completed.load();
        result["black_wins"] = stats_.blackWins.load();
        result["white_wins"] = stats_.whiteWins.load();
        result["draws"] = stats_.draws.load();
        result["immediate_win_nodes"] = stats_.immediateWinNodes.load();
        result["forced_block_nodes"] = stats_.forcedBlockNodes.load();
        result["double_threat_nodes"] = stats_.doubleThreatNodes.load();
        result["fork_attack_nodes"] = stats_.forkAttackNodes.load();
        result["fork_defense_nodes"] = stats_.forkDefenseNodes.load();
        pybind11::list children;
        for (const auto& child : root_.children) {
            pybind11::dict childResult;
            childResult["move"] = pybind11::make_tuple(child->move.x, child->move.y);
            childResult["visits"] = child->visits.load();
            childResult["value_sum"] = child->valueSum.load();
            children.append(std::move(childResult));
        }
        result["children"] = std::move(children);
        return result;
    }

private:
    struct Selection {
        GameState state;
        int player = kBlack;
        int winner = 0;
        std::vector<Node*> path;
    };

    void initializeNode(Node& node, GameState& state, int player, bool root) {
        if (node.initialized) {
            return;
        }
        TacticalMoves tactical = pruneMoves(
                state, player, root && rootSymmetry_ && !hasInitialMoves_, root);
        node.forcedWinner = tactical.forcedWinner;
        node.unexpanded = std::move(tactical.moves);
        if (tactical.immediateWin) {
            stats_.immediateWinNodes.fetch_add(1, std::memory_order_relaxed);
        }
        if (tactical.forcedBlock) {
            stats_.forcedBlockNodes.fetch_add(1, std::memory_order_relaxed);
        }
        if (tactical.doubleThreat) {
            stats_.doubleThreatNodes.fetch_add(1, std::memory_order_relaxed);
        }
        if (tactical.forkAttack) {
            stats_.forkAttackNodes.fetch_add(1, std::memory_order_relaxed);
        }
        if (tactical.forkDefense) {
            stats_.forkDefenseNodes.fetch_add(1, std::memory_order_relaxed);
        }
        node.initialized = true;
    }

    Node* selectChild(Node& node, int player) const {
        Node* best = nullptr;
        double bestScore = -std::numeric_limits<double>::infinity();
        const double parentLog = std::log(static_cast<double>(
                std::max<std::uint64_t>(1, node.visits.load(std::memory_order_relaxed))));
        for (const auto& childOwner : node.children) {
            Node* child = childOwner.get();
            const std::uint64_t visits = child->visits.load(std::memory_order_relaxed);
            const double mean = visits == 0 ? 0.0
                    : child->valueSum.load(std::memory_order_relaxed) / visits;
            const double exploitation = player == kBlack ? mean : -mean;
            const double exploration = exploration_
                    * std::sqrt(parentLog / std::max<std::uint64_t>(1, visits));
            const double virtualPenalty = virtualLossWeight_
                    * child->virtualLoss.load(std::memory_order_relaxed);
            const double score = exploitation + exploration - virtualPenalty;
            if (score > bestScore) {
                bestScore = score;
                best = child;
            }
        }
        return best;
    }

    Selection selectOne() {
        Selection selection;
        selection.state = rootState_;
        selection.player = rootPlayer_;
        Node* node = &root_;
        selection.path.push_back(node);

        while (true) {
            initializeNode(*node, selection.state, selection.player, node == &root_);
            if (node->forcedWinner != 0) {
                selection.winner = node->forcedWinner;
                return selection;
            }

            Move move{-1, -1};
            Node* child = nullptr;
            bool expanded = false;
            if (!node->unexpanded.empty()) {
                std::uniform_int_distribution<std::size_t> pick(
                        0, node->unexpanded.size() - 1);
                const std::size_t index = pick(random_);
                move = node->unexpanded[index];
                node->unexpanded[index] = node->unexpanded.back();
                node->unexpanded.pop_back();
                node->children.push_back(std::make_unique<Node>(move));
                child = node->children.back().get();
                expanded = true;
            } else if (!node->children.empty()) {
                child = selectChild(*node, selection.player);
                move = child->move;
            } else {
                return selection;
            }

            child->virtualLoss.fetch_add(1, std::memory_order_relaxed);
            selection.state.play(move, selection.player);
            node = child;
            selection.path.push_back(node);
            const int result = selection.state.resultAfterPlay(selection.player);
            if (result == kBlack || result == kWhite || result == kDraw) {
                selection.winner = result == kDraw ? 0 : result;
                return selection;
            }
            selection.player = otherPlayer(selection.player);
            if (expanded) {
                return selection;
            }
        }
    }

    void backup(const std::vector<Node*>& path, int winner) {
        const double value = winner == kBlack ? 1.0 : winner == kWhite ? -1.0 : 0.0;
        for (std::size_t index = 0; index < path.size(); ++index) {
            Node* node = path[index];
            node->visits.fetch_add(1, std::memory_order_relaxed);
            atomicAdd(node->valueSum, value);
            if (index > 0) {
                node->virtualLoss.fetch_sub(1, std::memory_order_relaxed);
            }
        }
        stats_.completed.fetch_add(1, std::memory_order_relaxed);
        if (winner == kBlack) {
            stats_.blackWins.fetch_add(1, std::memory_order_relaxed);
        } else if (winner == kWhite) {
            stats_.whiteWins.fetch_add(1, std::memory_order_relaxed);
        } else {
            stats_.draws.fetch_add(1, std::memory_order_relaxed);
        }
    }

    GameState rootState_;
    int rootPlayer_ = kBlack;
    Node root_;
    MctsStats stats_;
    double exploration_;
    double virtualLossWeight_;
    std::mt19937_64 random_;
    bool rootSymmetry_;
    bool hasInitialMoves_;
    std::vector<std::vector<Node*>> pendingPaths_;
};

class NeuralTree {
public:
    NeuralTree(const std::vector<std::pair<int, int>>& initialMoves,
               double cPuct, double virtualLossWeight, bool rootSymmetry)
            : cPuct_(cPuct),
              virtualLossWeight_(virtualLossWeight),
              rootSymmetry_(rootSymmetry),
              hasInitialMoves_(!initialMoves.empty()) {
        int player = kBlack;
        for (const auto& coordinates : initialMoves) {
            const Move move{coordinates.first, coordinates.second};
            if (!rootState_.isLegal(move, player)) {
                throw std::runtime_error("illegal initial move ("
                        + std::to_string(move.x) + "," + std::to_string(move.y) + ")");
            }
            rootState_.play(move, player);
            const int result = rootState_.resultAfterPlay(player);
            if (result == kBlack || result == kWhite || result == kDraw) {
                throw std::runtime_error("initial move sequence already contains a winner");
            }
            player = otherPlayer(player);
        }
        rootPlayer_ = player;
    }

    pybind11::tuple selectBatch(int count) {
        if (count <= 0) {
            throw std::runtime_error("batch size must be positive");
        }
        if (!pending_.empty()) {
            throw std::runtime_error("previous neural batch has not been evaluated");
        }

        int attempts = 0;
        int resolved = 0;
        while (static_cast<int>(pending_.size()) + resolved < count
                && attempts < count * 4) {
            ++attempts;
            Selection selection = selectOne();
            if (selection.blocked) {
                releaseVirtualLoss(selection.path);
                break;
            }
            if (selection.winner != 0) {
                backupValue(selection.path, winnerValue(selection.winner));
                ++resolved;
                continue;
            }
            pending_.push_back(std::move(selection));
        }

        pybind11::array_t<std::uint8_t> boards(
                {static_cast<pybind11::ssize_t>(pending_.size()),
                 static_cast<pybind11::ssize_t>(kSize),
                 static_cast<pybind11::ssize_t>(kSize)});
        pybind11::array_t<std::uint8_t> players(pending_.size());
        auto boardsView = boards.mutable_unchecked<3>();
        auto playersView = players.mutable_unchecked<1>();
        for (pybind11::ssize_t batch = 0;
             batch < static_cast<pybind11::ssize_t>(pending_.size()); ++batch) {
            const auto& board = pending_[batch].state.board();
            for (int x = 0; x < kSize; ++x) {
                for (int y = 0; y < kSize; ++y) {
                    boardsView(batch, x, y) = board[x * kSize + y];
                }
            }
            playersView(batch) = static_cast<std::uint8_t>(pending_[batch].player);
        }
        return pybind11::make_tuple(std::move(boards), std::move(players));
    }

    void evaluateBatch(
            pybind11::array_t<float, pybind11::array::c_style | pybind11::array::forcecast> policies,
            pybind11::array_t<float, pybind11::array::c_style | pybind11::array::forcecast> values) {
        if (policies.ndim() != 2 || policies.shape(0) != static_cast<pybind11::ssize_t>(pending_.size())
                || policies.shape(1) != kCells) {
            throw std::runtime_error("policies must have shape [batch, 4225]");
        }
        if (values.ndim() != 1 || values.shape(0) != static_cast<pybind11::ssize_t>(pending_.size())) {
            throw std::runtime_error("values must have shape [batch]");
        }
        auto policyView = policies.unchecked<2>();
        auto valueView = values.unchecked<1>();

        for (pybind11::ssize_t batch = 0;
             batch < static_cast<pybind11::ssize_t>(pending_.size()); ++batch) {
            Selection& selection = pending_[batch];
            Node* node = selection.path.back();
            TacticalMoves tactical = pruneMoves(
                    selection.state,
                    selection.player,
                    node == &root_ && rootSymmetry_ && !hasInitialMoves_,
                    node == &root_);

            if (tactical.immediateWin) {
                node->forcedWinner = selection.player;
                node->evaluated = true;
                node->evaluationPending = false;
                stats_.immediateWinNodes.fetch_add(1, std::memory_order_relaxed);
                backupValue(selection.path, winnerValue(selection.player));
                continue;
            }
            if (tactical.forcedWinner != 0) {
                node->forcedWinner = tactical.forcedWinner;
                node->evaluated = true;
                node->evaluationPending = false;
                stats_.doubleThreatNodes.fetch_add(1, std::memory_order_relaxed);
                backupValue(selection.path, winnerValue(tactical.forcedWinner));
                continue;
            }
            if (tactical.forcedBlock) {
                stats_.forcedBlockNodes.fetch_add(1, std::memory_order_relaxed);
            }
            if (tactical.forkAttack) {
                stats_.forkAttackNodes.fetch_add(1, std::memory_order_relaxed);
            }
            if (tactical.forkDefense) {
                stats_.forkDefenseNodes.fetch_add(1, std::memory_order_relaxed);
            }

            double priorTotal = 0.0;
            for (const Move move : tactical.moves) {
                priorTotal += std::max(0.0f, policyView(batch, move.x * kSize + move.y));
            }
            const double uniform = tactical.moves.empty()
                    ? 0.0 : 1.0 / static_cast<double>(tactical.moves.size());
            for (const Move move : tactical.moves) {
                const double prior = priorTotal > 1e-12
                        ? std::max(0.0f, policyView(batch, move.x * kSize + move.y)) / priorTotal
                        : uniform;
                node->children.push_back(std::make_unique<Node>(move, prior));
            }
            node->evaluated = true;
            node->evaluationPending = false;

            double value = std::clamp(static_cast<double>(valueView(batch)), -1.0, 1.0);
            if (selection.player == kWhite) {
                value = -value;
            }
            backupValue(selection.path, value);
        }
        pending_.clear();
    }

    std::uint64_t completed() const {
        return stats_.completed.load(std::memory_order_relaxed);
    }

    pybind11::dict results() const {
        pybind11::dict result;
        result["completed"] = stats_.completed.load();
        result["black_wins"] = stats_.blackWins.load();
        result["white_wins"] = stats_.whiteWins.load();
        result["draws"] = stats_.draws.load();
        result["immediate_win_nodes"] = stats_.immediateWinNodes.load();
        result["forced_block_nodes"] = stats_.forcedBlockNodes.load();
        result["double_threat_nodes"] = stats_.doubleThreatNodes.load();
        result["fork_attack_nodes"] = stats_.forkAttackNodes.load();
        result["fork_defense_nodes"] = stats_.forkDefenseNodes.load();
        result["depth_sum"] = depthSum_;
        result["max_depth"] = maxDepth_;
        pybind11::list children;
        for (const auto& child : root_.children) {
            pybind11::dict childResult;
            childResult["move"] = pybind11::make_tuple(child->move.x, child->move.y);
            childResult["prior"] = child->prior;
            childResult["visits"] = child->visits.load();
            childResult["value_sum"] = child->valueSum.load();
            children.append(std::move(childResult));
        }
        result["children"] = std::move(children);
        return result;
    }

private:
    struct Selection {
        GameState state;
        int player = kBlack;
        int winner = 0;
        bool blocked = false;
        std::vector<Node*> path;
    };

    static double winnerValue(int winner) {
        return winner == kBlack ? 1.0 : winner == kWhite ? -1.0 : 0.0;
    }

    Node* selectChild(Node& node, int player) const {
        Node* best = nullptr;
        double bestScore = -std::numeric_limits<double>::infinity();
        const double parentScale = std::sqrt(
                static_cast<double>(std::max<std::uint64_t>(1, node.visits.load())));
        for (const auto& childOwner : node.children) {
            Node* child = childOwner.get();
            const std::uint64_t visits = child->visits.load(std::memory_order_relaxed);
            const double mean = visits == 0 ? 0.0
                    : child->valueSum.load(std::memory_order_relaxed) / visits;
            const double exploitation = player == kBlack ? mean : -mean;
            const double exploration = cPuct_ * child->prior * parentScale
                    / static_cast<double>(1 + visits);
            const double virtualPenalty = virtualLossWeight_
                    * child->virtualLoss.load(std::memory_order_relaxed);
            const double score = exploitation + exploration - virtualPenalty;
            if (score > bestScore) {
                bestScore = score;
                best = child;
            }
        }
        return best != nullptr && best->evaluationPending ? nullptr : best;
    }

    Selection selectOne() {
        Selection selection;
        selection.state = rootState_;
        selection.player = rootPlayer_;
        Node* node = &root_;
        selection.path.push_back(node);

        while (true) {
            if (node->evaluationPending) {
                selection.blocked = true;
                return selection;
            }
            if (!node->evaluated) {
                node->evaluationPending = true;
                return selection;
            }
            if (node->forcedWinner != 0) {
                selection.winner = node->forcedWinner;
                return selection;
            }
            if (node->children.empty()) {
                return selection;
            }

            Node* child = selectChild(*node, selection.player);
            if (child == nullptr) {
                selection.blocked = true;
                return selection;
            }
            child->virtualLoss.fetch_add(1, std::memory_order_relaxed);
            selection.state.play(child->move, selection.player);
            node = child;
            selection.path.push_back(node);
            const int result = selection.state.resultAfterPlay(selection.player);
            if (result == kBlack || result == kWhite || result == kDraw) {
                selection.winner = result == kDraw ? 0 : result;
                return selection;
            }
            selection.player = otherPlayer(selection.player);
        }
    }

    static void releaseVirtualLoss(const std::vector<Node*>& path) {
        for (std::size_t index = 1; index < path.size(); ++index) {
            path[index]->virtualLoss.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    void backupValue(const std::vector<Node*>& path, double value) {
        const std::uint64_t depth = path.empty() ? 0 : path.size() - 1;
        depthSum_ += depth;
        maxDepth_ = std::max(maxDepth_, depth);
        for (std::size_t index = 0; index < path.size(); ++index) {
            Node* node = path[index];
            node->visits.fetch_add(1, std::memory_order_relaxed);
            atomicAdd(node->valueSum, value);
            if (index > 0) {
                node->virtualLoss.fetch_sub(1, std::memory_order_relaxed);
            }
        }
        stats_.completed.fetch_add(1, std::memory_order_relaxed);
        if (value >= 0.999) {
            stats_.blackWins.fetch_add(1, std::memory_order_relaxed);
        } else if (value <= -0.999) {
            stats_.whiteWins.fetch_add(1, std::memory_order_relaxed);
        } else if (std::abs(value) < 1e-12) {
            stats_.draws.fetch_add(1, std::memory_order_relaxed);
        }
    }

    GameState rootState_;
    int rootPlayer_ = kBlack;
    Node root_;
    MctsStats stats_;
    double cPuct_;
    double virtualLossWeight_;
    bool rootSymmetry_;
    bool hasInitialMoves_;
    std::vector<Selection> pending_;
    std::uint64_t depthSum_ = 0;
    std::uint64_t maxDepth_ = 0;
};

#endif

std::vector<Move> parseMoves(const std::string& input) {
    std::vector<Move> moves;
    if (input.empty()) {
        return moves;
    }
    std::stringstream stream(input);
    std::string token;
    while (std::getline(stream, token, ';')) {
        const std::size_t comma = token.find(',');
        if (comma == std::string::npos) {
            throw std::runtime_error("move must use x,y format: " + token);
        }
        moves.push_back({std::stoi(token.substr(0, comma)),
                         std::stoi(token.substr(comma + 1))});
    }
    return moves;
}

bool runSelfTest() {
    {
        GameState state;
        const std::array<std::pair<Move, int>, 6> moves{{
            {{34, 33}, kBlack},
            {{35, 33}, kWhite},
            {{33, 32}, kBlack},
            {{34, 32}, kWhite},
            {{32, 33}, kBlack},
            {{34, 34}, kWhite},
        }};
        for (std::size_t index = 0; index < moves.size(); ++index) {
            state.play(moves[index].first, moves[index].second);
            if (state.hasRing(kWhite) != (index == moves.size() - 1)) {
                std::cerr << "white ring self-test failed at ply " << index + 1 << '\n';
                return false;
            }
        }
    }
    {
        GameState state;
        const std::array<std::pair<Move, int>, 7> moves{{
            {{34, 33}, kBlack},
            {{35, 33}, kWhite},
            {{36, 33}, kBlack},
            {{32, 33}, kWhite},
            {{35, 32}, kBlack},
            {{31, 33}, kWhite},
            {{35, 34}, kBlack},
        }};
        for (std::size_t index = 0; index < moves.size(); ++index) {
            state.play(moves[index].first, moves[index].second);
            if (state.hasRing(kBlack) != (index == moves.size() - 1)) {
                std::cerr << "black ring self-test failed at ply " << index + 1 << '\n';
                return false;
            }
        }
    }
    {
        // Cross (plus) rule: a move that would make five same-colour stones
        // into a plus is illegal; the same cell stays legal for the opponent.
        GameState state;
        state.play({34, 34}, kWhite);  // plus centre
        state.play({34, 33}, kWhite);  // left arm
        state.play({33, 34}, kWhite);  // top arm
        state.play({35, 34}, kWhite);  // bottom arm
        if (state.isLegal({34, 35}, kWhite)) {
            std::cerr << "cross rule allowed WHITE to complete a plus\n";
            return false;
        }
        if (!state.isLegal({34, 35}, kBlack)) {
            std::cerr << "cross rule rejected a legal BLACK move\n";
            return false;
        }
        const std::vector<Move> legalWhite = state.legalMoves(kWhite);
        for (const Move move : legalWhite) {
            if (move.x == 34 && move.y == 35) {
                std::cerr << "cross rule listed the plus-completing move\n";
                return false;
            }
        }
        // Placing the centre stone last is equally forbidden.
        GameState arms;
        arms.play({34, 33}, kWhite);
        arms.play({33, 34}, kWhite);
        arms.play({35, 34}, kWhite);
        arms.play({34, 35}, kWhite);
        if (arms.isLegal({34, 34}, kWhite)) {
            std::cerr << "cross rule allowed the plus centre to be placed last\n";
            return false;
        }
        // The cross restriction applies to BLACK as well.
        GameState blackPlus;
        blackPlus.play({34, 34}, kBlack);
        blackPlus.play({34, 33}, kBlack);
        blackPlus.play({33, 34}, kBlack);
        blackPlus.play({35, 34}, kBlack);
        if (blackPlus.isLegal({34, 35}, kBlack)) {
            std::cerr << "cross rule allowed BLACK to complete a plus\n";
            return false;
        }
    }
    {
        // v2 extension: WHITE completing a ring continues the game for 10
        // plies instead of ending it.
        GameState state;
        const std::array<std::pair<Move, int>, 6> moves{{
            {{34, 33}, kBlack},
            {{35, 33}, kWhite},
            {{33, 32}, kBlack},
            {{34, 32}, kWhite},
            {{32, 33}, kBlack},
            {{34, 34}, kWhite},
        }};
        for (const auto& item : moves) {
            state.play(item.first, item.second);
        }
        if (state.ringScore(kWhite) != 1) {
            std::cerr << "extension: white ring score should be 1\n";
            return false;
        }
        if (state.resultAfterPlay(kWhite) != 0) {
            std::cerr << "extension: white ring did not keep the game going\n";
            return false;
        }
        if (!state.extensionActive() || state.extensionPliesLeft() != kExtensionPlies
                || state.whiteRingScore() != 1) {
            std::cerr << "extension: state not entered correctly\n";
            return false;
        }
        // Black completes a bigger ring (two encircled points) -> counter-kill.
        state.play({30, 30}, kBlack);
        state.play({31, 29}, kBlack);
        state.play({32, 29}, kBlack);
        state.play({33, 30}, kBlack);
        state.play({32, 31}, kBlack);
        if (state.hasRing(kBlack)) {
            std::cerr << "extension: black ring closed too early\n";
            return false;
        }
        state.play({31, 31}, kBlack);
        if (state.ringScore(kBlack) != 2) {
            std::cerr << "extension: black ring score should be 2\n";
            return false;
        }
        if (state.resultAfterPlay(kBlack) != kBlack) {
            std::cerr << "extension: black bigger ring did not counter-kill\n";
            return false;
        }
    }
    {
        // Equal ring scores -> draw.
        GameState state;
        const std::array<std::pair<Move, int>, 6> moves{{
            {{34, 33}, kBlack}, {{35, 33}, kWhite}, {{33, 32}, kBlack},
            {{34, 32}, kWhite}, {{32, 33}, kBlack}, {{34, 34}, kWhite},
        }};
        for (const auto& item : moves) {
            state.play(item.first, item.second);
        }
        state.resultAfterPlay(kWhite);
        state.play({35, 36}, kBlack);
        state.play({37, 36}, kBlack);
        state.play({36, 35}, kBlack);
        state.play({36, 37}, kBlack);
        if (state.ringScore(kBlack) != 1) {
            std::cerr << "extension: black ring score should be 1\n";
            return false;
        }
        if (state.resultAfterPlay(kBlack) != kDraw) {
            std::cerr << "extension: equal ring scores should draw\n";
            return false;
        }
    }
    {
        // Extension exhausted without a BLACK ring -> 判黑负 (WHITE wins).
        GameState state;
        const std::array<std::pair<Move, int>, 6> moves{{
            {{34, 33}, kBlack}, {{35, 33}, kWhite}, {{33, 32}, kBlack},
            {{34, 32}, kWhite}, {{32, 33}, kBlack}, {{34, 34}, kWhite},
        }};
        for (const auto& item : moves) {
            state.play(item.first, item.second);
        }
        state.resultAfterPlay(kWhite);
        int result = 0;
        for (int ply = 0; ply < kExtensionPlies; ++ply) {
            result = state.resultAfterPlay(kBlack);
        }
        if (result != kWhite) {
            std::cerr << "extension: exhausted extension should lose for BLACK\n";
            return false;
        }
    }
    {
        // BLACK completing a ring during normal play still wins immediately.
        GameState state;
        const std::array<std::pair<Move, int>, 7> moves{{
            {{34, 33}, kBlack}, {{35, 33}, kWhite}, {{36, 33}, kBlack},
            {{32, 33}, kWhite}, {{35, 32}, kBlack}, {{31, 33}, kWhite},
            {{35, 34}, kBlack},
        }};
        for (const auto& item : moves) {
            state.play(item.first, item.second);
        }
        if (state.resultAfterPlay(kBlack) != kBlack) {
            std::cerr << "black normal ring should win immediately\n";
            return false;
        }
    }
    {
        // fork-attack: BLACK to move has exactly one fork move (36,35) that
        // creates two immediate wins; the fixture is fully legal under v2.
        GameState state;
        const std::array<Move, 14> history{{
            {33, 34}, {32, 34}, {32, 35}, {34, 33}, {34, 32}, {35, 33},
            {35, 34}, {32, 36}, {36, 33}, {35, 35}, {34, 34}, {37, 33},
            {34, 35}, {33, 36},
        }};
        int player = kBlack;
        for (const Move move : history) {
            if (!state.isLegal(move, player)) {
                std::cerr << "fork-attack history contains an illegal move\n";
                return false;
            }
            state.play(move, player);
            if (state.resultAfterPlay(player) != 0) {
                std::cerr << "fork-attack history contains a winner\n";
                return false;
            }
            player = otherPlayer(player);
        }
        TacticalMoves tactical = pruneMoves(state, kBlack, false, true);
        if (!tactical.forkAttack || tactical.moves.size() != 1
                || tactical.moves.front().x != 36 || tactical.moves.front().y != 35) {
            std::cerr << "fork-attack tactical self-test failed\n";
            return false;
        }
    }
    {
        // pruneMoves must report BLACK's immediate ring win (immediateWin).
        GameState state;
        const std::array<std::pair<Move, int>, 6> moves{{
            {{34, 33}, kBlack}, {{35, 33}, kWhite}, {{36, 33}, kBlack},
            {{32, 33}, kWhite}, {{35, 32}, kBlack}, {{31, 33}, kWhite},
        }};
        for (const auto& item : moves) {
            state.play(item.first, item.second);
        }
        TacticalMoves tactical = pruneMoves(state, kBlack, false, true);
        if (!tactical.immediateWin || tactical.moves.size() != 1
                || tactical.moves.front().x != 35 || tactical.moves.front().y != 34) {
            std::cerr << "black immediate-win tactical self-test failed\n";
            return false;
        }
    }
    {
        // Regression (reported during training): WHITE to move, BLACK has a
        // ring win at (31,28) that is ALSO a forbidden cross for WHITE, so
        // WHITE cannot block it. The tactical layer must see the threat via
        // BLACK's own legal moves and report a forced BLACK win, and must
        // never hand WHITE the illegal (31,28).
        GameState state;
        const std::array<std::pair<Move, int>, 45> moves{{
            {{32, 33}, kBlack}, {{33, 34}, kWhite}, {{33, 32}, kBlack},
            {{32, 32}, kWhite}, {{34, 32}, kBlack}, {{33, 31}, kWhite},
            {{32, 31}, kBlack}, {{31, 32}, kWhite}, {{30, 32}, kBlack},
            {{33, 30}, kWhite}, {{33, 35}, kBlack}, {{34, 33}, kWhite},
            {{34, 34}, kBlack}, {{32, 34}, kWhite}, {{32, 35}, kBlack},
            {{31, 31}, kWhite}, {{34, 30}, kBlack}, {{35, 30}, kWhite},
            {{31, 33}, kBlack}, {{31, 34}, kWhite}, {{30, 31}, kBlack},
            {{31, 30}, kWhite}, {{30, 30}, kBlack}, {{31, 29}, kWhite},
            {{33, 36}, kBlack}, {{31, 35}, kWhite}, {{30, 34}, kBlack},
            {{34, 29}, kWhite}, {{30, 33}, kBlack}, {{35, 33}, kWhite},
            {{35, 34}, kBlack}, {{30, 29}, kWhite}, {{29, 29}, kBlack},
            {{29, 31}, kWhite}, {{35, 31}, kBlack}, {{34, 28}, kWhite},
            {{29, 30}, kBlack}, {{33, 28}, kWhite}, {{35, 32}, kBlack},
            {{30, 35}, kWhite}, {{30, 28}, kBlack}, {{29, 32}, kWhite},
            {{32, 28}, kBlack}, {{32, 29}, kWhite}, {{33, 29}, kBlack},
        }};
        int player = kBlack;
        for (const auto& item : moves) {
            if (!state.isLegal(item.first, item.second)) {
                std::cerr << "unblockable-threat history contains an illegal move\n";
                return false;
            }
            state.play(item.first, item.second);
            if (state.resultAfterPlay(item.second) != 0) {
                std::cerr << "unblockable-threat history contains a winner\n";
                return false;
            }
            player = otherPlayer(player);
        }
        if (state.isLegal({31, 28}, kWhite)) {
            std::cerr << "unblockable-threat: (31,28) must be illegal for WHITE\n";
            return false;
        }
        if (!state.isLegal({31, 28}, kBlack)) {
            std::cerr << "unblockable-threat: (31,28) must be legal for BLACK\n";
            return false;
        }
        const std::vector<Move> blackWins = winningMoves(
                state, kBlack, state.legalMoves(kBlack));
        bool saw31_28 = false;
        for (const Move move : blackWins) {
            if (move.x == 31 && move.y == 28) {
                saw31_28 = true;
                break;
            }
        }
        if (!saw31_28) {
            std::cerr << "unblockable-threat: BLACK's win at (31,28) not seen\n";
            return false;
        }
        TacticalMoves tactical = pruneMoves(state, kWhite, false, true);
        if (tactical.forcedWinner != kBlack || !tactical.doubleThreat) {
            std::cerr << "unblockable-threat: WHITE not flagged as forced loss\n";
            return false;
        }
        for (const Move move : state.legalMoves(kWhite)) {
            if (move.x == 31 && move.y == 28) {
                std::cerr << "unblockable-threat: illegal (31,28) in WHITE legal moves\n";
                return false;
            }
        }
    }
    {
        std::mt19937_64 random(0x60782ULL);
        for (int game = 0; game < 128; ++game) {
            GameState state;
            int player = kBlack;
            for (int ply = 0; ply < 40; ++ply) {
                const std::vector<Move> legal = state.legalMoves(player);
                std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
                state.play(legal[pick(random)], player);
                for (const int color : {kWhite, kBlack}) {
                    if (state.hasRing(color) != state.hasRing(color, false)) {
                        std::cerr << "local ring detector mismatch at game " << game
                                  << " ply " << ply + 1 << '\n';
                        return false;
                    }
                }
                if (state.hasRing(player)) {
                    break;
                }
                player = otherPlayer(player);
            }
        }
    }
    std::cout << "self-test: ok\n";
    return true;
}

void printUsage(const char* executable) {
    std::cerr << "usage: " << executable << " [options]\n"
              << "  --simulations N          total shared-tree simulations\n"
              << "  --threads N              worker threads\n"
              << "  --rollout-plies N        maximum rollout length\n"
              << "  --rollout-tactics N      tactical rollout plies\n"
              << "  --exploration X          UCT exploration constant\n"
              << "  --virtual-loss X         virtual-loss penalty\n"
              << "  --seed N                 random seed\n"
              << "  --moves 'x,y;x,y;...'    moves after the center white stone\n"
              << "  --no-root-symmetry       retain all four equivalent first moves\n"
              << "  --self-test              verify known White and Black rings\n";
}

Config parseArguments(int argc, char** argv) {
    Config config;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        auto value = [&]() -> std::string {
            if (++index >= argc) {
                throw std::runtime_error("missing value for " + argument);
            }
            return argv[index];
        };
        if (argument == "--simulations") {
            config.simulations = std::stoull(value());
        } else if (argument == "--threads") {
            config.threads = std::stoi(value());
        } else if (argument == "--rollout-plies") {
            config.rolloutPlies = std::stoi(value());
        } else if (argument == "--rollout-tactics") {
            config.rolloutTacticalPlies = std::stoi(value());
        } else if (argument == "--exploration") {
            config.exploration = std::stod(value());
        } else if (argument == "--virtual-loss") {
            config.virtualLossWeight = std::stod(value());
        } else if (argument == "--seed") {
            config.seed = std::stoull(value());
        } else if (argument == "--moves") {
            config.initialMoves = parseMoves(value());
        } else if (argument == "--no-root-symmetry") {
            config.rootSymmetry = false;
        } else if (argument == "--self-test") {
            continue;
        } else if (argument == "--help") {
            printUsage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + argument);
        }
    }
    if (config.simulations == 0 || config.threads <= 0 || config.rolloutPlies <= 0
            || config.rolloutTacticalPlies < 0) {
        throw std::runtime_error("simulation, thread, and rollout values must be positive");
    }
    return config;
}

}  // namespace

#ifndef QUANQI_PYTHON
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            return runSelfTest() ? 0 : 1;
        }
        Config config = parseArguments(argc, argv);
        const auto started = std::chrono::steady_clock::now();
        Mcts mcts(std::move(config));
        mcts.run();
        const double seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
        mcts.printResults(seconds);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        printUsage(argv[0]);
        return 2;
    }
}
#else

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    py::class_<GpuTree>(module, "GpuTree")
            .def(py::init<const std::vector<std::pair<int, int>>&,
                          double, double, std::uint64_t, bool>(),
                 py::arg("initial_moves"), py::arg("exploration"),
                 py::arg("virtual_loss"), py::arg("seed"),
                 py::arg("root_symmetry"))
            .def("select_batch", &GpuTree::selectBatch)
            .def("backup_batch", &GpuTree::backupBatch)
            .def("completed", &GpuTree::completed)
            .def("results", &GpuTree::results);
    py::class_<NeuralTree>(module, "NeuralTree")
            .def(py::init<const std::vector<std::pair<int, int>>&,
                          double, double, bool>(),
                 py::arg("initial_moves"), py::arg("c_puct"),
                 py::arg("virtual_loss"), py::arg("root_symmetry"))
            .def("select_batch", &NeuralTree::selectBatch)
            .def("evaluate_batch", &NeuralTree::evaluateBatch)
            .def("completed", &NeuralTree::completed)
            .def("results", &NeuralTree::results);
}

#endif
