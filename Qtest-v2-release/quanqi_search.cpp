#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

constexpr int kRadius = 24;
constexpr int kWidth = kRadius * 2 + 1;
constexpr int kCells = kWidth * kWidth;
constexpr int kWhite = 1;
constexpr int kBlack = 2;

struct Move {
    int x;
    int y;
};

struct Key {
    std::uint64_t first;
    std::uint64_t second;

    bool operator==(const Key& other) const {
        return first == other.first && second == other.second;
    }
};

struct KeyHash {
    std::size_t operator()(const Key& key) const {
        std::uint64_t value = key.first ^ (key.second + 0x9e3779b97f4a7c15ULL
                + (key.first << 6) + (key.first >> 2));
        return static_cast<std::size_t>(value);
    }
};

std::uint64_t splitMix64(std::uint64_t& state) {
    std::uint64_t value = (state += 0x9e3779b97f4a7c15ULL);
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

class Position {
public:
    Position() {
        std::uint64_t seedA = 0x2d358dccaa6c78a5ULL;
        std::uint64_t seedB = 0x8bb84b93962eacc9ULL;
        for (int color = kWhite; color <= kBlack; ++color) {
            for (int index = 0; index < kCells; ++index) {
                zobristA_[color][index] = splitMix64(seedA);
                zobristB_[color][index] = splitMix64(seedB);
            }
        }
        place({0, 0}, kWhite);
    }

    bool occupied(int x, int y) const {
        return board_[indexOf(x, y)] != 0;
    }

    void place(Move move, int color) {
        const int index = indexOf(move.x, move.y);
        board_[index] = static_cast<std::uint8_t>(color);
        stones_.push_back(move);
        for (int symmetry = 0; symmetry < 8; ++symmetry) {
            const Move transformed = transform(move, symmetry);
            const int transformedIndex = indexOf(transformed.x, transformed.y);
            hashA_[symmetry] ^= zobristA_[color][transformedIndex];
            hashB_[symmetry] ^= zobristB_[color][transformedIndex];
        }
    }

    void undo(Move move, int color) {
        for (int symmetry = 0; symmetry < 8; ++symmetry) {
            const Move transformed = transform(move, symmetry);
            const int transformedIndex = indexOf(transformed.x, transformed.y);
            hashA_[symmetry] ^= zobristA_[color][transformedIndex];
            hashB_[symmetry] ^= zobristB_[color][transformedIndex];
        }
        board_[indexOf(move.x, move.y)] = 0;
        stones_.pop_back();
    }

    bool createsCross(Move move, int color) const {
        auto cell = [&](int dx, int dy) -> int {
            const int x = move.x + dx;
            const int y = move.y + dy;
            return inRange(x, y) ? board_[indexOf(x, y)] : 0;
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
            if (!inRange(cx, cy) || board_[indexOf(cx, cy)] != color) {
                continue;
            }
            int arms = 0;
            for (const Move arm : directions) {
                const int ax = cx + arm.x;
                const int ay = cy + arm.y;
                if (ax == move.x && ay == move.y) {
                    continue;
                }
                if (inRange(ax, ay) && board_[indexOf(ax, ay)] == color) {
                    ++arms;
                }
            }
            if (arms == 3) {
                return true;
            }
        }
        return false;
    }

    std::vector<Move> legalMoves(int color) const {
        std::vector<Move> moves;
        std::array<std::uint8_t, kCells> added{};
        constexpr std::array<Move, 4> directions{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
        for (const Move stone : stones_) {
            for (const Move direction : directions) {
                const Move candidate{stone.x + direction.x, stone.y + direction.y};
                if (!inRange(candidate.x, candidate.y)) {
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

    bool hasRing(int targetColor) const {
        int minX = 0;
        int maxX = 0;
        int minY = 0;
        int maxY = 0;
        for (const Move stone : stones_) {
            minX = std::min(minX, stone.x);
            maxX = std::max(maxX, stone.x);
            minY = std::min(minY, stone.y);
            maxY = std::max(maxY, stone.y);
        }
        --minX;
        ++maxX;
        --minY;
        ++maxY;

        std::array<std::uint8_t, kCells> external{};
        std::queue<Move> queue;
        auto addExternal = [&](int x, int y) {
            const int index = indexOf(x, y);
            if (board_[index] != targetColor && !external[index]) {
                external[index] = 1;
                queue.push({x, y});
            }
        };

        for (int x = minX; x <= maxX; ++x) {
            addExternal(x, minY);
            addExternal(x, maxY);
        }
        for (int y = minY; y <= maxY; ++y) {
            addExternal(minX, y);
            addExternal(maxX, y);
        }

        constexpr std::array<Move, 4> directions{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
        while (!queue.empty()) {
            const Move point = queue.front();
            queue.pop();
            for (const Move direction : directions) {
                const int x = point.x + direction.x;
                const int y = point.y + direction.y;
                if (x < minX || x > maxX || y < minY || y > maxY) {
                    continue;
                }
                const int index = indexOf(x, y);
                if (board_[index] != targetColor && !external[index]) {
                    external[index] = 1;
                    queue.push({x, y});
                }
            }
        }

        for (int x = minX + 1; x < maxX; ++x) {
            for (int y = minY + 1; y < maxY; ++y) {
                const int index = indexOf(x, y);
                if (board_[index] != targetColor) {
                    if (!external[index]) {
                        return true;
                    }
                    continue;
                }

                bool boundaryStone = false;
                for (const Move direction : directions) {
                    if (external[indexOf(x + direction.x, y + direction.y)]) {
                        boundaryStone = true;
                        break;
                    }
                }
                if (!boundaryStone) {
                    return true;
                }
            }
        }
        return false;
    }

    Key canonicalKey() const {
        Key best{std::numeric_limits<std::uint64_t>::max(),
                 std::numeric_limits<std::uint64_t>::max()};
        for (int symmetry = 0; symmetry < 8; ++symmetry) {
            const Key candidate{hashA_[symmetry], hashB_[symmetry]};
            if (candidate.first < best.first
                    || (candidate.first == best.first && candidate.second < best.second)) {
                best = candidate;
            }
        }
        return best;
    }

    int adjacentCount(Move move, int color) const {
        int count = 0;
        constexpr std::array<Move, 4> directions{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
        for (const Move direction : directions) {
            if (board_[indexOf(move.x + direction.x, move.y + direction.y)] == color) {
                ++count;
            }
        }
        return count;
    }

private:
    static bool inRange(int x, int y) {
        return x > -kRadius && x < kRadius && y > -kRadius && y < kRadius;
    }

    static int indexOf(int x, int y) {
        return (x + kRadius) * kWidth + (y + kRadius);
    }

    static Move transform(Move move, int symmetry) {
        switch (symmetry) {
            case 0: return {move.x, move.y};
            case 1: return {move.x, -move.y};
            case 2: return {-move.x, move.y};
            case 3: return {-move.x, -move.y};
            case 4: return {move.y, move.x};
            case 5: return {move.y, -move.x};
            case 6: return {-move.y, move.x};
            default: return {-move.y, -move.x};
        }
    }

    std::array<std::uint8_t, kCells> board_{};
    std::vector<Move> stones_;
    std::array<std::array<std::uint64_t, kCells>, 3> zobristA_{};
    std::array<std::array<std::uint64_t, kCells>, 3> zobristB_{};
    std::array<std::uint64_t, 8> hashA_{};
    std::array<std::uint64_t, 8> hashB_{};
};

enum class Outcome : std::uint8_t {
    Loss,
    Win,
    Unknown,
};

struct SearchStats {
    std::uint64_t nodes = 0;
    std::uint64_t memoHits = 0;
    std::uint64_t immediateWins = 0;
    std::uint64_t forcedBlocks = 0;
    std::uint64_t doubleThreatLosses = 0;
};

class Solver {
public:
    explicit Solver(int depth) : depth_(depth) {}

    Outcome run() {
        Position position;
        return solve(position, kBlack, depth_, true);
    }

    const SearchStats& stats() const {
        return stats_;
    }

    Move rootMove() const {
        return rootMove_;
    }

    std::size_t memoSize() const {
        return memo_.size();
    }

private:
    std::vector<Move> immediateWinningMoves(Position& position, int color,
                                             const std::vector<Move>& legal) {
        std::vector<Move> wins;
        for (const Move move : legal) {
            if (position.createsCross(move, color)) {
                continue;
            }
            position.place(move, color);
            // v2: only BLACK completing a ring is an immediate win.
            const bool winsNow = position.hasRing(color) && color == kBlack;
            position.undo(move, color);
            if (winsNow) {
                wins.push_back(move);
            }
        }
        return wins;
    }

    Outcome solve(Position& position, int player, int remaining, bool root = false) {
        ++stats_.nodes;
        if (remaining == 0) {
            return Outcome::Unknown;
        }

        const Key key = position.canonicalKey();
        const auto found = memo_.find(key);
        if (found != memo_.end()) {
            ++stats_.memoHits;
            return found->second;
        }

        std::vector<Move> legal = position.legalMoves(player);
        const std::vector<Move> wins = immediateWinningMoves(position, player, legal);
        if (!wins.empty()) {
            ++stats_.immediateWins;
            if (root) {
                rootMove_ = wins.front();
            }
            memo_.emplace(key, Outcome::Win);
            return Outcome::Win;
        }

        if (remaining == 1) {
            memo_.emplace(key, Outcome::Unknown);
            return Outcome::Unknown;
        }

        const int opponent = player == kWhite ? kBlack : kWhite;
        // Opponent wins among the player's own legal moves (blockable).
        std::vector<Move> opponentWins = immediateWinningMoves(position, opponent, legal);
        // Scan the few opponent-legal cells the player cannot occupy (forbidden
        // cross) for unblockable threats that would otherwise be invisible.
        const std::vector<Move> opponentLegal = position.legalMoves(opponent);
        for (const Move threat : opponentLegal) {
            const bool playerPlayable = std::find_if(legal.begin(), legal.end(),
                    [&](const Move& candidate) {
                        return candidate.x == threat.x && candidate.y == threat.y;
                    }) != legal.end();
            if (playerPlayable) {
                continue;
            }
            position.place(threat, opponent);
            const bool wins = position.hasRing(opponent) && opponent == kBlack;
            position.undo(threat, opponent);
            if (wins) {
                opponentWins.push_back(threat);
            }
        }
        if (opponentWins.size() >= 2) {
            ++stats_.doubleThreatLosses;
            memo_.emplace(key, Outcome::Loss);
            return Outcome::Loss;
        }
        if (opponentWins.size() == 1) {
            if (std::find_if(legal.begin(), legal.end(), [&](const Move& candidate) {
                        return candidate.x == opponentWins.front().x
                                && candidate.y == opponentWins.front().y;
                    }) == legal.end()) {
                ++stats_.doubleThreatLosses;
                memo_.emplace(key, Outcome::Loss);
                return Outcome::Loss;
            }
            ++stats_.forcedBlocks;
            legal.assign(1, opponentWins.front());
        } else {
            std::sort(legal.begin(), legal.end(), [&](Move left, Move right) {
                const int leftScore = position.adjacentCount(left, player) * 3
                        + position.adjacentCount(left, opponent);
                const int rightScore = position.adjacentCount(right, player) * 3
                        + position.adjacentCount(right, opponent);
                return leftScore > rightScore;
            });
        }

        bool sawUnknown = false;
        for (const Move move : legal) {
            position.place(move, player);
            const Outcome child = solve(position, opponent, remaining - 1);
            position.undo(move, player);
            if (child == Outcome::Loss) {
                if (root) {
                    rootMove_ = move;
                }
                memo_.emplace(key, Outcome::Win);
                return Outcome::Win;
            }
            if (child == Outcome::Unknown) {
                sawUnknown = true;
            }
        }

        const Outcome result = sawUnknown ? Outcome::Unknown : Outcome::Loss;
        memo_.emplace(key, result);
        return result;
    }

    int depth_;
    SearchStats stats_;
    std::unordered_map<Key, Outcome, KeyHash> memo_;
    Move rootMove_{0, 0};
};

class BlackWinProver {
public:
    explicit BlackWinProver(int depth) : depth_(depth) {}

    bool run() {
        Position position;
        return canBlackForce(position, kBlack, depth_, true);
    }

    const SearchStats& stats() const {
        return stats_;
    }

    Move rootMove() const {
        return rootMove_;
    }

    std::size_t memoSize() const {
        return memo_.size();
    }

private:
    std::vector<Move> immediateWinningMoves(Position& position, int color,
                                             const std::vector<Move>& legal) {
        std::vector<Move> wins;
        for (const Move move : legal) {
            if (position.createsCross(move, color)) {
                continue;
            }
            position.place(move, color);
            // v2: only BLACK completing a ring is an immediate win.
            const bool winsNow = position.hasRing(color) && color == kBlack;
            position.undo(move, color);
            if (winsNow) {
                wins.push_back(move);
            }
        }
        return wins;
    }

    bool canBlackForce(Position& position, int player, int remaining, bool root = false) {
        ++stats_.nodes;
        if (remaining == 0) {
            return false;
        }

        const Key key = position.canonicalKey();
        const auto found = memo_.find(key);
        if (found != memo_.end()) {
            ++stats_.memoHits;
            return found->second;
        }

        std::vector<Move> legal = position.legalMoves(player);
        const std::vector<Move> playerWins = immediateWinningMoves(position, player, legal);
        if (!playerWins.empty()) {
            ++stats_.immediateWins;
            const bool result = player == kBlack;
            if (root && result) {
                rootMove_ = playerWins.front();
            }
            memo_.emplace(key, result);
            return result;
        }

        if (remaining == 1) {
            memo_.emplace(key, false);
            return false;
        }

        const int opponent = player == kWhite ? kBlack : kWhite;
        // Opponent wins among the player's own legal moves (blockable).
        std::vector<Move> opponentWins = immediateWinningMoves(position, opponent, legal);
        // Scan the few opponent-legal cells the player cannot occupy (forbidden
        // cross) for unblockable threats that would otherwise be invisible.
        const std::vector<Move> opponentLegal = position.legalMoves(opponent);
        for (const Move threat : opponentLegal) {
            const bool playerPlayable = std::find_if(legal.begin(), legal.end(),
                    [&](const Move& candidate) {
                        return candidate.x == threat.x && candidate.y == threat.y;
                    }) != legal.end();
            if (playerPlayable) {
                continue;
            }
            position.place(threat, opponent);
            const bool wins = position.hasRing(opponent) && opponent == kBlack;
            position.undo(threat, opponent);
            if (wins) {
                opponentWins.push_back(threat);
            }
        }
        if (opponentWins.size() >= 2) {
            ++stats_.doubleThreatLosses;
            const bool result = opponent == kBlack;
            memo_.emplace(key, result);
            return result;
        }
        if (opponentWins.size() == 1) {
            if (std::find_if(legal.begin(), legal.end(), [&](const Move& candidate) {
                        return candidate.x == opponentWins.front().x
                                && candidate.y == opponentWins.front().y;
                    }) == legal.end()) {
                ++stats_.doubleThreatLosses;
                const bool result = opponent == kBlack;
                memo_.emplace(key, result);
                return result;
            }
            ++stats_.forcedBlocks;
            legal.assign(1, opponentWins.front());
        } else {
            std::sort(legal.begin(), legal.end(), [&](Move left, Move right) {
                const int leftScore = position.adjacentCount(left, player) * 3
                        + position.adjacentCount(left, opponent);
                const int rightScore = position.adjacentCount(right, player) * 3
                        + position.adjacentCount(right, opponent);
                return leftScore > rightScore;
            });
        }

        if (player == kBlack) {
            for (const Move move : legal) {
                position.place(move, player);
                const bool forced = canBlackForce(position, kWhite, remaining - 1);
                position.undo(move, player);
                if (forced) {
                    if (root) {
                        rootMove_ = move;
                    }
                    memo_.emplace(key, true);
                    return true;
                }
            }
            memo_.emplace(key, false);
            return false;
        }

        for (const Move move : legal) {
            position.place(move, player);
            const bool forced = canBlackForce(position, kBlack, remaining - 1);
            position.undo(move, player);
            if (!forced) {
                memo_.emplace(key, false);
                return false;
            }
        }
        memo_.emplace(key, true);
        return true;
    }

    int depth_;
    SearchStats stats_;
    std::unordered_map<Key, bool, KeyHash> memo_;
    Move rootMove_{0, 0};
};

struct CountStats {
    std::uint64_t nonTerminal = 0;
    std::uint64_t terminal = 0;
    std::uint64_t edges = 0;
};

void enumerate(Position& position, int player, int ply, int maxDepth,
               std::vector<CountStats>& stats,
               std::vector<std::unordered_set<Key, KeyHash>>& seen) {
    const Key key = position.canonicalKey();
    if (!seen[ply].insert(key).second) {
        return;
    }
    ++stats[ply].nonTerminal;
    if (ply == maxDepth) {
        return;
    }

    const std::vector<Move> legal = position.legalMoves(player);
    stats[ply].edges += legal.size();
    for (const Move move : legal) {
        position.place(move, player);
        if (position.hasRing(player)) {
            const Key terminalKey = position.canonicalKey();
            if (seen[ply + 1].insert(terminalKey).second) {
                ++stats[ply + 1].terminal;
            }
        } else {
            enumerate(position, player == kWhite ? kBlack : kWhite,
                      ply + 1, maxDepth, stats, seen);
        }
        position.undo(move, player);
    }
}

bool runSelfTest() {
    {
        Position position;
        const std::array<std::pair<Move, int>, 6> moves{{
            {{1, 0}, kBlack},
            {{2, 0}, kWhite},
            {{0, -1}, kBlack},
            {{1, -1}, kWhite},
            {{-1, 0}, kBlack},
            {{1, 1}, kWhite},
        }};
        for (std::size_t i = 0; i < moves.size(); ++i) {
            position.place(moves[i].first, moves[i].second);
            const bool whiteWin = position.hasRing(kWhite);
            if ((i < moves.size() - 1 && whiteWin) || (i == moves.size() - 1 && !whiteWin)) {
                std::cerr << "white ring self-test failed at ply " << i + 1 << '\n';
                return false;
            }
        }
    }
    {
        Position position;
        const std::array<std::pair<Move, int>, 7> moves{{
            {{1, 0}, kBlack},
            {{2, 0}, kWhite},
            {{3, 0}, kBlack},
            {{-1, 0}, kWhite},
            {{2, -1}, kBlack},
            {{-2, 0}, kWhite},
            {{2, 1}, kBlack},
        }};
        for (std::size_t i = 0; i < moves.size(); ++i) {
            position.place(moves[i].first, moves[i].second);
            const bool blackWin = position.hasRing(kBlack);
            if ((i < moves.size() - 1 && blackWin) || (i == moves.size() - 1 && !blackWin)) {
                std::cerr << "black ring self-test failed at ply " << i + 1 << '\n';
                return false;
            }
        }
    }
    std::cout << "self-test: ok\n";
    return true;
}

std::string outcomeName(Outcome outcome) {
    switch (outcome) {
        case Outcome::Win: return "WIN";
        case Outcome::Loss: return "LOSS";
        default: return "UNKNOWN";
    }
}

void printUsage(const char* executable) {
    std::cerr << "usage: " << executable
              << " --self-test | --count DEPTH | --solve DEPTH | --prove-black DEPTH\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        return runSelfTest() ? 0 : 1;
    }
    if (argc != 3) {
        printUsage(argv[0]);
        return 2;
    }

    const std::string mode = argv[1];
    const int depth = std::atoi(argv[2]);
    if (depth < 0 || depth > 20) {
        std::cerr << "depth must be between 0 and 20\n";
        return 2;
    }

    const auto started = std::chrono::steady_clock::now();
    if (mode == "--count") {
        Position position;
        std::vector<CountStats> stats(depth + 1);
        std::vector<std::unordered_set<Key, KeyHash>> seen(depth + 1);
        enumerate(position, kBlack, 0, depth, stats, seen);
        std::cout << "ply,non_terminal,terminal,expanded_edges\n";
        for (int ply = 0; ply <= depth; ++ply) {
            std::cout << ply << ',' << stats[ply].nonTerminal << ',' << stats[ply].terminal
                      << ',' << stats[ply].edges << '\n';
        }
    } else if (mode == "--solve") {
        Solver solver(depth);
        const Outcome outcome = solver.run();
        const SearchStats& stats = solver.stats();
        std::cout << "depth=" << depth << " result=" << outcomeName(outcome);
        if (outcome == Outcome::Win) {
            const Move move = solver.rootMove();
            std::cout << " root_move=(" << move.x << ',' << move.y << ')';
        }
        std::cout << '\n'
                  << "nodes=" << stats.nodes << " memo_entries=" << solver.memoSize()
                  << " memo_hits=" << stats.memoHits << '\n'
                  << "immediate_wins=" << stats.immediateWins
                  << " forced_blocks=" << stats.forcedBlocks
                  << " double_threat_losses=" << stats.doubleThreatLosses << '\n';
    } else if (mode == "--prove-black") {
        BlackWinProver prover(depth);
        const bool forced = prover.run();
        const SearchStats& stats = prover.stats();
        std::cout << "depth=" << depth << " black_forces_win="
                  << (forced ? "YES" : "NO");
        if (forced) {
            const Move move = prover.rootMove();
            std::cout << " root_move=(" << move.x << ',' << move.y << ')';
        }
        std::cout << '\n'
                  << "nodes=" << stats.nodes << " memo_entries=" << prover.memoSize()
                  << " memo_hits=" << stats.memoHits << '\n'
                  << "immediate_wins=" << stats.immediateWins
                  << " forced_blocks=" << stats.forcedBlocks
                  << " double_threat_positions=" << stats.doubleThreatLosses << '\n';
    } else {
        printUsage(argv[0]);
        return 2;
    }

    const double seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
    std::cout << std::fixed << std::setprecision(3) << "seconds=" << seconds << '\n';
    return 0;
}
