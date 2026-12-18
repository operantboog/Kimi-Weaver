// A saved copy of the startup host-to-device copy calibration.
//
// The backend times a few copies on every rank when it starts and uses the
// fitted rates to choose the rank that receives each cold expert. The fit moves
// a little from one start to the next, so two processes with the same settings
// can send the same expert to different ranks, promote it into different slots
// and diverge from there. Saving the table once and loading it afterwards makes
// that choice a function of the request alone.
//
// Values are written as hexadecimal floats, so a loaded table is bit-identical
// to the one that was measured.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace k31_h2d_calibration {

constexpr int kMaxRanks = 8;
constexpr int kVersion = 1;

struct Timing {
    double overhead_ns = 0;
    double bytes_per_ns = 0;
    double jitter_ns = 0;
};

struct Bridge {
    std::vector<int> ranks;
    Timing per_rank[kMaxRanks];
    Timing wall;
};

struct Table {
    int n_ranks = 0;
    std::string pci[kMaxRanks]; // PCI address of each rank, checked on load
    Timing solo[kMaxRanks];
    Timing all[kMaxRanks];
    Timing all_wall;
    std::vector<Bridge> bridges;
};

inline void put(std::string& text, const char* key, int a, int b, const Timing& t) {
    char line[160];
    std::snprintf(line, sizeof(line), "%s %d %d %a %a %a\n", key, a, b, t.overhead_ns, t.bytes_per_ns, t.jitter_ns);
    text += line;
}

inline std::string serialize(const Table& table) {
    std::string text = "k31-h2d-calibration " + std::to_string(kVersion) + "\n";
    text += "ranks " + std::to_string(table.n_ranks) + "\n";
    for (int g = 0; g < table.n_ranks; ++g) {
        text += "pci " + std::to_string(g) + " " + (table.pci[g].empty() ? "-" : table.pci[g]) + "\n";
    }
    for (int g = 0; g < table.n_ranks; ++g) put(text, "solo", g, 0, table.solo[g]);
    if (table.n_ranks > 1) { // one rank is never timed against the others
        for (int g = 0; g < table.n_ranks; ++g) put(text, "all", g, 0, table.all[g]);
        put(text, "all_wall", 0, 0, table.all_wall);
    }
    for (size_t b = 0; b < table.bridges.size(); ++b) {
        const Bridge& bridge = table.bridges[b];
        text += "bridge " + std::to_string(b) + " " + std::to_string(bridge.ranks.size());
        for (int g : bridge.ranks) text += " " + std::to_string(g);
        text += "\n";
        for (int g : bridge.ranks) put(text, "bridge_rank", int(b), g, bridge.per_rank[g]);
        put(text, "bridge_wall", int(b), 0, bridge.wall);
    }
    text += "end\n";
    return text;
}

// FNV-1a over the serialized table. Two processes that log the same value used
// the same table.
inline uint64_t digest(const std::string& text) {
    uint64_t hash = 1469598103934665603ULL;
    for (unsigned char c : text) {
        hash ^= c;
        hash *= 1099511628211ULL;
    }
    return hash;
}

inline bool valid(const Timing& t) {
    return t.overhead_ns == t.overhead_ns && t.jitter_ns == t.jitter_ns && t.bytes_per_ns > 0 &&
           t.bytes_per_ns < 1e9 && t.overhead_ns > -1e12 && t.overhead_ns < 1e12 && t.jitter_ns >= 0;
}

// Parses a table. On failure returns false and leaves a reason in `error`.
inline bool parse(const std::string& text, Table& table, std::string& error) {
    table = Table{};
    size_t pos = 0;
    int line_no = 0;
    bool header = false, ended = false, wall = false;
    bool solo_seen[kMaxRanks] = {}, all_seen[kMaxRanks] = {}, pci_seen[kMaxRanks] = {};
    auto fail = [&](const char* why) {
        error = "line " + std::to_string(line_no) + ": " + why;
        return false;
    };
    while (pos < text.size()) {
        const size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) return fail("missing newline");
        const std::string line = text.substr(pos, eol - pos);
        pos = eol + 1;
        ++line_no;
        if (ended) return fail("text after end");
        int a = 0, b = 0, used = 0;
        Timing t;
        char name[40];
        if (!header) {
            if (std::sscanf(line.c_str(), "k31-h2d-calibration %d%n", &a, &used) != 1 || size_t(used) != line.size() ||
                a != kVersion) {
                return fail("unknown header or version");
            }
            header = true;
        } else if (line == "end") {
            ended = true;
        } else if (std::sscanf(line.c_str(), "ranks %d%n", &a, &used) == 1 && size_t(used) == line.size()) {
            if (table.n_ranks || a < 1 || a > kMaxRanks) return fail("bad rank count");
            table.n_ranks = a;
        } else if (std::sscanf(line.c_str(), "pci %d %39s%n", &a, name, &used) == 2 && size_t(used) == line.size()) {
            if (a < 0 || a >= table.n_ranks || pci_seen[a]) return fail("bad pci rank");
            table.pci[a] = name;
            pci_seen[a] = true;
        } else if (std::sscanf(line.c_str(), "%39s %d %d %la %la %la%n", name, &a, &b, &t.overhead_ns, &t.bytes_per_ns,
                               &t.jitter_ns, &used) == 6 && size_t(used) == line.size()) {
            const std::string key = name;
            if (!valid(t)) return fail("timing out of range");
            if (key == "solo" || key == "all") {
                bool* seen = key == "solo" ? solo_seen : all_seen;
                if (a < 0 || a >= table.n_ranks || b != 0 || seen[a]) return fail("bad rank");
                (key == "solo" ? table.solo : table.all)[a] = t;
                seen[a] = true;
            } else if (key == "all_wall") {
                if (wall || a != 0 || b != 0) return fail("repeated all_wall");
                table.all_wall = t;
                wall = true;
            } else if (key == "bridge_rank" || key == "bridge_wall") {
                if (a < 0 || size_t(a) + 1 != table.bridges.size()) return fail("timing outside its bridge");
                Bridge& bridge = table.bridges.back();
                if (key == "bridge_wall") {
                    bridge.wall = t;
                } else {
                    bool member = false;
                    for (int g : bridge.ranks) member |= g == b;
                    if (!member) return fail("rank is not on this bridge");
                    bridge.per_rank[b] = t;
                }
            } else {
                return fail("unknown key");
            }
        } else if (line.compare(0, 7, "bridge ") == 0) {
            const char* cursor = line.c_str() + 7;
            int count = 0;
            if (std::sscanf(cursor, "%d %d%n", &a, &count, &used) != 2 || size_t(a) != table.bridges.size() ||
                count < 2 || count > table.n_ranks) {
                return fail("bad bridge");
            }
            cursor += used;
            Bridge bridge;
            for (int i = 0; i < count; ++i) {
                int g = -1;
                if (std::sscanf(cursor, " %d%n", &g, &used) != 1 || g < 0 || g >= table.n_ranks) return fail("bad bridge rank");
                for (int other : bridge.ranks) if (other == g) return fail("repeated bridge rank");
                bridge.ranks.push_back(g);
                cursor += used;
            }
            if (*cursor) return fail("text after bridge ranks");
            table.bridges.push_back(std::move(bridge));
        } else {
            return fail("unreadable line");
        }
    }
    if (!ended) return fail("no end line");
    if (!table.n_ranks) return fail("no ranks");
    for (int g = 0; g < table.n_ranks; ++g) {
        if (!pci_seen[g] || !solo_seen[g]) return fail("a rank has no pci or solo line");
        if (table.n_ranks > 1 && !all_seen[g]) return fail("a rank has no all line");
    }
    if (table.n_ranks > 1 && !wall) return fail("no all_wall line");
    for (const Bridge& bridge : table.bridges) {
        if (!valid(bridge.wall)) return fail("bridge without wall timing");
        for (int g : bridge.ranks) if (!valid(bridge.per_rank[g])) return fail("bridge rank without timing");
    }
    return true;
}

inline bool read_file(const char* path, std::string& text) {
    std::FILE* file = std::fopen(path, "rb");
    if (!file) return false;
    text.clear();
    char buffer[4096];
    size_t n;
    while ((n = std::fread(buffer, 1, sizeof(buffer), file)) > 0) text.append(buffer, n);
    const bool ok = !std::ferror(file);
    std::fclose(file);
    return ok;
}

// Writes through a temporary name so a reader never sees half a table.
inline bool write_file(const char* path, const std::string& text) {
    const std::string temp = std::string(path) + ".tmp";
    std::FILE* file = std::fopen(temp.c_str(), "wb");
    if (!file) return false;
    const bool wrote = std::fwrite(text.data(), 1, text.size(), file) == text.size();
    const bool closed = std::fclose(file) == 0;
    if (!wrote || !closed) {
        std::remove(temp.c_str());
        return false;
    }
    return std::rename(temp.c_str(), path) == 0;
}

} // namespace k31_h2d_calibration
