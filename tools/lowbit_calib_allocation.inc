// Included by lowbit_calib_pack.cpp. Use the packer's source adapter, format
// geometry and coder vocabulary for both the allocator and its output plan.
struct AllocationMatrix {
    std::string name;
    std::vector<Format> formats;
};

using AllocationKey = std::pair<std::string, std::string>;  // Physical layer, tensor class.
using AllocationGroups = std::map<AllocationKey, std::vector<AllocationMatrix>>;

std::vector<std::string_view> fields(std::string_view line, char delimiter) {
    std::vector<std::string_view> result;
    for (;;) {
        const auto end = line.find(delimiter);
        result.push_back(line.substr(0, end));
        if (end == std::string_view::npos) return result;
        line.remove_prefix(end + 1U);
    }
}

AllocationGroups allocation_groups(const std::string& path) {
    std::ifstream in(path);
    std::string line;
    if (!std::getline(in, line)) throw std::invalid_argument("cannot read " + path);
    if (line.ends_with('\r')) line.pop_back();
    if (line != "tensor\tlayer\tclass\tformats")
        throw std::invalid_argument("invalid allocation map header");
    AllocationGroups groups;
    std::set<std::string, std::less<>> names;
    while (std::getline(in, line)) {
        if (line.ends_with('\r')) line.pop_back();
        const auto row = fields(line, '\t');
        if (row.size() != 4U || std::ranges::any_of(row, [](auto value) { return value.empty(); }))
            throw std::invalid_argument("invalid allocation map row");
        AllocationMatrix matrix{std::string(row[0]), {}};
        if (!names.insert(matrix.name).second)
            throw std::invalid_argument("duplicate allocation matrix " + matrix.name);
        if (row[3] != "keep") {
            for (const auto label : fields(row[3], ','))
                matrix.formats.push_back(parse_format(label));
            std::ranges::sort(matrix.formats);
            if (std::ranges::adjacent_find(matrix.formats) != matrix.formats.end())
                throw std::invalid_argument("duplicate allowed format for " + matrix.name);
        }
        groups[{std::string(row[1]), std::string(row[2])}].push_back(std::move(matrix));
    }
    if (!in.eof() || groups.empty()) throw std::invalid_argument("empty or unreadable allocation map");
    return groups;
}

struct AllocationScore {
    double error;
    Technique coder;
};

using AllocationScores = std::map<std::string, std::map<Format, AllocationScore>, std::less<>>;

AllocationScores allocation_scores(const Args& args, const AllocationGroups& groups) {
    AllocationScores scores;
    for (const auto& [key, matrices] : groups)
        for (const auto& matrix : matrices)
            scores.try_emplace(matrix.name);
    constexpr std::string_view base = "tensor\tinput\tcal_rows\teval_rows\tformat\ttechnique\trel_error\tselected";
    for (const auto& path : args.allocation_reports) {
        std::ifstream in(path);
        std::string line;
        if (!std::getline(in, line)) throw std::invalid_argument("cannot read " + path);
        if (line.ends_with('\r')) line.pop_back();
        const bool table = line == std::string(base) + "\ttable\tweight_sqnr_db";
        if (!table && line != base) throw std::invalid_argument("invalid calibration report header: " + path);
        while (std::getline(in, line)) {
            if (line.ends_with('\r')) line.pop_back();
            const auto row = fields(line, '\t');
            if (row.size() != (table ? 10U : 8U))
                throw std::invalid_argument("invalid calibration report row: " + path);
            auto found = scores.find(row[0]);
            if (found == scores.end() || integer(row[2]) == 0 || integer(row[3]) == 0) continue;
            const auto format = parse_format(row[4]);
            if (is_sp(format) && (!table || !row[8].starts_with(args.table_auto ? "auto:" : "fixed:")))
                continue;
            const auto coder = parse_technique(row[5]);
            double error{};
            const auto end = row[6].data() + row[6].size();
            const auto parsed = std::from_chars(row[6].data(), end, error);
            if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(error) || error < 0.0)
                throw std::invalid_argument("invalid calibration relative error for " + found->first);
            auto [score, inserted] = found->second.try_emplace(format, AllocationScore{error, coder});
            if (!inserted && std::tie(error, coder) < std::tie(score->second.error, score->second.coder))
                score->second = {error, coder};
        }
        if (!in.eof()) throw std::runtime_error("cannot finish calibration report " + path);
    }
    return scores;
}

std::uint64_t add_allocation_bytes(std::uint64_t first, std::uint64_t second) {
    if (second > std::numeric_limits<std::uint64_t>::max() - first)
        throw std::invalid_argument("allocation byte count overflow");
    return first + second;
}

std::uint64_t native_matrix_bytes(const wei::PackMatrixSource& source) {
    const auto row_plane = [&](const wei::Slice& slice) {
        if (source.matrix_rows == 0) return slice.range.bytes;
        if (slice.range.bytes % source.matrix_rows != 0)
            throw std::invalid_argument("native row plane cannot be split by its matrix geometry");
        return slice.range.bytes / source.matrix_rows * source.rows;
    };
    auto bytes = add_allocation_bytes(row_plane(source.codes), row_plane(source.scales));
    for (const auto extra : {source.amax.range.bytes, source.denominator.range.bytes, source.output_scales.range.bytes})
        bytes = add_allocation_bytes(bytes, extra);
    return bytes;
}

struct AllocationOption {
    std::optional<Format> format;
    std::vector<wei::PackPlanEntry> entries;
};

int allocate_from_reports(const Args& args, const ResolveSource& resolve) {
    const auto groups = allocation_groups(args.allocation_map);
    const auto scores = allocation_scores(args, groups);
    std::vector<std::vector<AllocationOption>> options;
    std::vector<std::vector<wei::PackAllocationCost>> costs;
    for (const auto& [key, matrices] : groups) {
        auto& group_options = options.emplace_back();
        auto& group_costs = costs.emplace_back();
        auto& native = group_options.emplace_back();
        auto& native_cost = group_costs.emplace_back(wei::PackAllocationCost{0, 0.0});
        std::vector<wei::PackMatrixSource> sources;
        for (const auto& matrix : matrices) {
            auto& source = sources.emplace_back(resolve(matrix.name));
            const auto bytes = native_matrix_bytes(source);
            native.entries.push_back({matrix.name, {}, bytes, {}});
            native_cost.bytes = add_allocation_bytes(native_cost.bytes, bytes);
        }
        for (const auto format : matrices.front().formats) {
            const auto scored = [&](const AllocationMatrix& matrix) {
                return std::ranges::binary_search(matrix.formats, format) && scores.at(matrix.name).contains(format);
            };
            if (!std::ranges::all_of(matrices, scored)) continue;
            AllocationOption candidate{format, {}};
            wei::PackAllocationCost cost{0, 0.0};
            for (std::size_t i = 0; i < matrices.size(); ++i) {
                const auto& name = matrices[i].name;
                const auto score = scores.at(name).at(format);
                const auto bytes = matrix_bytes(format, sources[i]);
                candidate.entries.push_back({name, storage_id(format, true), bytes, technique_name(score.coder)});
                cost.bytes = add_allocation_bytes(cost.bytes, bytes);
                cost.error = std::max(cost.error, score.error);
            }
            group_options.push_back(std::move(candidate));
            group_costs.push_back(cost);
        }
    }
    const auto result = wei::allocate_pack_bits(costs, *args.allocation_budget);
    std::size_t g = 0;
    std::map<std::string, std::pair<std::string_view, wei::PackPlanEntry>, std::less<>> plan;
    std::cerr << "layer\tclass\tformat\tbytes\tmax_rel_error\tselected\n";
    for (const auto& [key, matrices] : groups) {
        for (std::size_t i = 0; i < options[g].size(); ++i) {
            auto& option = options[g][i];
            const auto& cost = costs[g][i];
            const std::string_view format = option.format ? format_name(*option.format) : "keep";
            const bool chosen = i == result.choices[g];
            std::cerr << key.first << '\t' << key.second << '\t' << format << '\t' << cost.bytes << '\t'
                      << cost.error << '\t' << chosen << '\n';
            if (chosen) {
                for (const auto& entry : option.entries)
                    plan.emplace(entry.tensor, std::pair{format, entry});
            }
        }
        ++g;
    }
    const bool fits = result.bytes <= *args.allocation_budget;
    std::cerr << (fits ? "FIT" : "OVER BUDGET") << " bytes=" << result.bytes
              << " native_bytes=" << result.native_bytes << " budget_bytes=" << *args.allocation_budget << '\n';
    if (!fits) return 2;
    std::cout << "tensor\tformat\tbytes\tcoder\n";
    for (const auto& [name, row] : plan)
        std::cout << name << '\t' << row.first << '\t' << row.second.bytes << '\t' << row.second.coder << '\n';
    return 0;
}
