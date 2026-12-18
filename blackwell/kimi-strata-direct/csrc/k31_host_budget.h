#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

namespace k31_host_budget {
using bytes = uint64_t;
struct Budget {
    bytes total = 0;
    bytes available = 0;
    bytes reclaimable_estimate = 0;
    bytes inactive_file = 0;
};
inline bool parse_bytes(const std::string & s, bytes & out) {
    if (s.empty()) return false;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    return r.ec == std::errc() && r.ptr == s.data() + s.size();
}
inline bool read_word(const std::string & path, std::string & s) {
    std::ifstream f(path);
    return bool(f >> s);
}
inline std::string unescape_mount(const std::string & s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 3 < s.size() && s[i+1] >= '0' && s[i+1] <= '7' && s[i+2] >= '0' && s[i+2] <= '7' && s[i+3] >= '0' && s[i+3] <= '7') {
            out += char((s[i+1]-'0')*64 + (s[i+2]-'0')*8 + s[i+3]-'0');
            i += 3;
        } else out += s[i];
    }
    return out;
}
inline bool path_safe(const std::string & s) {
    if (s.empty() || s[0] != '/') return false;
    std::istringstream in(s); std::string part;
    while (std::getline(in, part, '/')) if (part == ".." || part == ".") return false;
    return true;
}
inline bool controller(const std::string & s, const std::string & needle) {
    std::istringstream in(s); std::string token;
    while (std::getline(in, token, ',')) if (token == needle) return true;
    return false;
}
inline std::vector<std::string> ancestors(const std::string & membership, const std::string & root, const std::string & mount) {
    if (!path_safe(membership) || !path_safe(root) || !path_safe(mount)) return {};
    std::string rel;
    if (membership == "/" || membership == root) rel = "";
    else if (root == "/") rel = membership;
    else if (membership.size() > root.size() && membership.compare(0, root.size(), root) == 0 && membership[root.size()] == '/') rel = membership.substr(root.size());
    else return {};
    std::string cur = (mount == "/" && !rel.empty()) ? rel : mount + rel;
    while (cur.size() > 1 && cur.back() == '/') cur.pop_back();
    std::vector<std::string> out;
    for (;;) {
        out.push_back(cur);
        if (cur == mount) break;
        const auto slash = cur.find_last_of('/');
        if (slash == std::string::npos) return {};
        if (slash == 0 && mount == "/") cur = "/";
        else {
            if (slash < mount.size()) return {};
            cur.resize(slash);
        }
    }
    return out;
}
inline void apply_limit(Budget & b, const std::string & dir, bool v2) {
    std::string raw;
    const auto limit_path = dir + (v2 ? "/memory.max" : "/memory.limit_in_bytes");
    if (!read_word(limit_path, raw)) {
        std::error_code error;
        if (std::filesystem::exists(limit_path, error) || error) b.available = b.reclaimable_estimate = 0;
        return;
    }
    if (v2 && raw == "max") return;
    bytes limit;
    if (!parse_bytes(raw, limit)) { b.available = b.reclaimable_estimate = 0; return; }
    // v1 uses huge numeric sentinels for unlimited. They do not constrain host RAM.
    b.total = std::min(b.total, limit);
    bytes current;
    if (!read_word(dir + (v2 ? "/memory.current" : "/memory.usage_in_bytes"), raw) || !parse_bytes(raw, current)) {
        b.available = b.reclaimable_estimate = 0; return;
    }
    const bytes hard = limit > current ? limit-current : 0;
    b.available = std::min(b.available, hard);
    bytes reclaim = 0;
    std::ifstream stat(dir + "/memory.stat");
    std::string key; bytes val;
    while (stat >> key >> val) if (key == (v2 ? "inactive_file" : "total_inactive_file")) reclaim = val;
    const bytes effective = current - std::min(current, reclaim);
    b.reclaimable_estimate = std::min(b.reclaimable_estimate, limit > effective ? limit-effective : 0);
}
inline Budget read(const std::string & fixture_root = "") {
    Budget b;
    std::ifstream mem(fixture_root + "/proc/meminfo");
    std::string line;
    while (std::getline(mem, line)) {
        std::istringstream row(line); std::string key, raw, unit; bytes n;
        if (!(row >> key >> raw >> unit) || unit != "kB" || !parse_bytes(raw,n) || n > (std::numeric_limits<bytes>::max() >> 10)) continue;
        if (key == "MemTotal:") b.total = n << 10;
        else if (key == "MemAvailable:") b.available = n << 10;
        else if (key == "Inactive(file):") b.inactive_file = n << 10;
    }
    b.available = std::min(b.total,b.available);
    b.reclaimable_estimate = b.available;
    struct Membership { bool v2; std::string path; };
    std::vector<Membership> memberships;
    std::ifstream cg(fixture_root + "/proc/self/cgroup");
    bool malformed_membership = !cg;
    while (std::getline(cg,line)) {
        const auto first=line.find(':'), last=line.find(':',first == std::string::npos ? 0 : first+1);
        if (first==std::string::npos || last==std::string::npos) { malformed_membership = true; continue; }
        const auto hid=line.substr(0,first), ctr=line.substr(first+1,last-first-1), path=line.substr(last+1);
        if (hid=="0" && ctr.empty()) memberships.push_back({true,path});
        else if (controller(ctr,"memory")) memberships.push_back({false,path});
    }
    if (memberships.empty() || malformed_membership) b.available = b.reclaimable_estimate = 0;
    std::ifstream mounts(fixture_root + "/proc/self/mountinfo");
    std::vector<bool> resolved(memberships.size(),false);
    while (std::getline(mounts,line)) {
        const auto sep=line.find(" - ");
        if (sep==std::string::npos) continue;
        std::istringstream before(line.substr(0,sep)), after(line.substr(sep+3));
        std::string id,parent,device,root,mount,opts,kind,source,super;
        if (!(before>>id>>parent>>device>>root>>mount>>opts) || !(after>>kind>>source>>super)) continue;
        if (kind!="cgroup2" && !(kind=="cgroup" && controller(super,"memory"))) continue;
        root=unescape_mount(root); mount=unescape_mount(mount);
        for (size_t i=0;i<memberships.size();++i) {
            const auto & m=memberships[i];
            if (m.v2 != (kind=="cgroup2")) continue;
            auto dirs=ancestors(m.path,root,mount);
            if (dirs.empty()) continue;
            resolved[i]=true;
            for (const auto & dir:dirs) apply_limit(b,fixture_root+dir,m.v2);
        }
    }
    for (bool ok:resolved) if (!ok) b.available=b.reclaimable_estimate=0;
    b.available=std::min(b.available,b.total);
    b.reclaimable_estimate=std::min(b.reclaimable_estimate,b.total);
    return b;
}
// Use the smallest eligible Normal-zone reserve. A registration can consume
// metadata on one node even if its payload spans multiple nodes.
inline bytes normal_non_cma_headroom(std::istream & zones, const std::vector<int> & nodes, bytes page_size) {
    if (nodes.empty() || page_size == 0) return 0;
    bytes minimum = std::numeric_limits<bytes>::max();
    size_t found = 0;
    bool selected = false;
    bytes free = 0, cma = 0, high = 0;
    unsigned fields = 0;
    auto finish = [&] {
        if (!selected) return;
        ++found;
        bytes pages = 0;
        if (fields == 7 && free > cma && free - cma > high) pages = free - cma - high;
        minimum = std::min(minimum, pages <= std::numeric_limits<bytes>::max() / page_size ? pages * page_size : bytes(0));
    };
    for (std::string line; std::getline(zones, line); ) {
        const auto start = line.find_first_not_of(" 	");
        if (start == std::string::npos) continue;
        if (line.compare(start, 5, "Node ") == 0) {
            finish();
            std::istringstream header(line);
            std::string node_word, zone_word, name;
            int node = -1;
            char comma = 0;
            selected = bool(header >> node_word >> node >> comma >> zone_word >> name) &&
                comma == ',' && zone_word == "zone" && name == "Normal" &&
                std::find(nodes.begin(), nodes.end(), node) != nodes.end();
            fields = 0;
        }
        if (!selected || fields == 7) continue;
        std::string key, value;
        std::istringstream in(line);
        if (!(in >> key >> value)) continue;
        if (key == "pages" && value == "free" && in >> value && parse_bytes(value, free)) fields |= 1;
        if (key == "nr_free_cma" && parse_bytes(value, cma)) fields |= 2;
        if (key == "high" && parse_bytes(value, high)) fields |= 4;
    }
    finish();
    return !zones.bad() && found == nodes.size() ? minimum : 0;
}
inline bytes normal_non_cma_headroom() {
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) return 0;
    std::ifstream status("/proc/self/status");
    std::vector<int> nodes;
    for (std::string line; std::getline(status, line); ) {
        if (line.rfind("Mems_allowed_list:", 0) != 0) continue;
        std::istringstream entries(line.substr(18));
        for (std::string part; std::getline(entries, part, ','); ) {
            const auto first = part.find_first_not_of(" 	");
            if (first == std::string::npos) return 0;
            part.erase(0, first);
            const auto dash = part.find('-');
            bytes lo = 0, hi = 0;
            if (!parse_bytes(part.substr(0, dash), lo)) return 0;
            hi = lo;
            if (dash != std::string::npos && !parse_bytes(part.substr(dash + 1), hi)) return 0;
            if (lo > hi || hi > 65535) return 0;
            for (bytes node = lo; node <= hi; ++node) nodes.push_back(int(node));
        }
        break;
    }
    std::ifstream zones("/proc/zoneinfo");
    return normal_non_cma_headroom(zones, nodes, bytes(page_size));
}
inline bytes registration_payload_limit(bytes available, bytes floor) {
    if (available <= floor) return 0;
    const bytes spare = available - floor;
    // The payload plus 25% metadata allowance must fit in the reserve.
    return spare - (spare / 5 + (spare % 5 != 0));
}
inline bool can_register(bytes available, bytes floor, bytes payload) {
    if (available <= floor) return false;
    const bytes spare = available-floor;
    // Include page residency and 25% transient metadata without overflowing.
    return payload <= spare && payload/4 + (payload%4 != 0) <= spare-payload;
}
} // namespace k31_host_budget
