#include "strix/levers.hpp"
#include "strix/spec/mtp/hip_mtp_draft_head.hpp"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string_view>
namespace strix {
namespace {
void require(bool v,const char* m) { if(!v) throw std::invalid_argument(m); }
}
namespace {
std::vector<std::uint32_t> read_one_token_file(const std::string& path,std::uint32_t vocabulary) {
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    require(in.good(),"MTP draft vocabulary file cannot be opened");
    const auto bytes=static_cast<std::uint64_t>(in.tellg());
    require(bytes && bytes%4U==0U && bytes/4U<=vocabulary,"MTP draft vocabulary file must hold 1..vocab uint32 ids");
    std::vector<std::uint32_t> ids(bytes/4U);in.seekg(0);
    std::vector<unsigned char> raw(bytes);in.read(reinterpret_cast<char*>(raw.data()),static_cast<std::streamsize>(bytes));
    require(in.good(),"MTP draft vocabulary file read failed");
    for(std::size_t i=0;i<ids.size();++i) {
        ids[i]=0;for(unsigned b=0;b<4U;++b) ids[i]|=static_cast<std::uint32_t>(raw[4*i+b])<<(8U*b);
        require(ids[i]<vocabulary,"MTP draft vocabulary id exceeds the model vocabulary");
    }
    return ids;
}
// The auto: selection switches, read once and shared by the resolver and its capacity bound.
bool auto_vocabulary_policy2() {
    static const bool policy2=[]{const char* v=::strix::levers::raw("STRIX_MTP_DRAFT_VOCAB");return v && std::string_view(v)=="2";}();
    return policy2;
}
const std::string& auto_forced_core() {
    static const std::string forced=[]{const char* v=::strix::levers::raw("STRIX_MTP_DRAFT_CORE");return std::string(v && *v?v:"");}();
    return forced;
}
} // namespace
// A comma-separated list (a core subset plus language packs) is their union in file order, first occurrence kept.
std::string HipMtpDraftHead::resolve_vocabulary_spec(const std::string& spec,std::span<const std::uint32_t> prompt,
    std::uint32_t vocabulary,std::string& chosen) {
    chosen=spec;
    if(spec.rfind("auto:",0)!=0) return spec;
    const auto dir=spec.substr(5);
    require(!dir.empty(),"MTP draft vocabulary auto: needs a directory");
    // STRIX_MTP_DRAFT_VOCAB=2 (vocabulary policy 2): a language pack comes from pack2-<lang>.bin (ranked against
    // core32k, so no row repeats the core; zh holds 32k rows), and a prompt without a pack gets core64k (the rows a
    // pack would have used go to English/code). The language is still chosen with the pack-<lang>16k.bin files.
    // STRIX_MTP_DRAFT_CORE=48k|64k|... forces the core (core<N>.bin, a prefix of the same ranking) in both cases.
    const bool policy2=auto_vocabulary_policy2();
    const std::string& forced=auto_forced_core();
    require(forced.find('/')==std::string::npos,"STRIX_MTP_DRAFT_CORE names a core size, not a path");
    const auto core_file=[&](const std::string& size) {
        const auto path=dir+"/core"+size+".bin";
        require(std::ifstream(path,std::ios::binary).good(),"MTP draft vocabulary core file is missing from the auto: directory");
        return path;
    };
    static constexpr const char* languages[]={"de","es","fr","it","pt","ru","ja","zh"};
    std::string best;std::uint64_t best_count=0;
    for(const auto* language:languages) {
        const auto path=dir+"/pack-"+language+"16k.bin";
        if(!std::ifstream(path,std::ios::binary)) continue;
        std::vector<std::uint8_t> member(vocabulary,0U);
        for(const auto id:read_one_token_file(path,vocabulary)) member[id]=1U;
        std::uint64_t count=0;
        for(const auto token:prompt) if(token<vocabulary&&member[token]) ++count;
        if(count>best_count) {best_count=count;best=language;}
    }
    if(best.empty()||best_count<2U||best_count*20U<prompt.size()) {
        const auto size=!forced.empty()?forced:policy2?std::string("64k"):std::string("32k");
        chosen="core"+size;return core_file(size);
    }
    const auto size=forced.empty()?std::string("32k"):forced;
    const auto core=core_file(size);
    const auto pack2=dir+"/pack2-"+best+".bin";
    if(policy2 && std::ifstream(pack2,std::ios::binary)) {
        chosen="core"+size+"+"+best+" pack2 ("+std::to_string(best_count)+" prompt tokens)";
        return core+","+pack2;
    }
    chosen="core"+size+"+"+best+"16k ("+std::to_string(best_count)+" prompt tokens)";
    return core+","+dir+"/pack-"+best+"16k.bin";
}
namespace {
std::uint32_t parse_vocabulary_bound(std::string_view text) {
    require(!text.empty() && text.size()<=10U,"MTP draft vocabulary range bound must be a decimal id");
    std::uint64_t value=0;
    for(const char c:text) {
        require(c>='0' && c<='9',"MTP draft vocabulary range bound must be a decimal id");
        value=value*10U+static_cast<std::uint64_t>(c-'0');
    }
    require(value<=0xFFFFFFFFULL,"MTP draft vocabulary range bound exceeds 32 bits");
    return static_cast<std::uint32_t>(value);
}
// "prefix:N" = [0,N); "controls:A-B" = [A,B) ("controls:A" = [A,vocabulary)).
std::vector<std::uint32_t> vocabulary_range_ids(std::string_view entry,std::uint32_t vocabulary) {
    std::uint32_t first=0,end=0;
    if(entry.starts_with("prefix:")) end=parse_vocabulary_bound(entry.substr(7));
    else {
        const auto bounds=entry.substr(9);const auto dash=bounds.find('-');
        first=parse_vocabulary_bound(bounds.substr(0,dash));
        end=dash==std::string_view::npos?vocabulary:parse_vocabulary_bound(bounds.substr(dash+1U));
    }
    require(first<end && end<=vocabulary,"MTP draft vocabulary range is empty or exceeds the model vocabulary");
    std::vector<std::uint32_t> ids(end-first);
    for(std::uint32_t i=0;i<ids.size();++i) ids[i]=first+i;
    return ids;
}
} // namespace
bool HipMtpDraftHead::is_vocabulary_range(std::string_view entry) noexcept {
    return entry.starts_with("prefix:") || entry.starts_with("controls:");
}
std::vector<std::uint32_t> HipMtpDraftHead::read_token_file(const std::string& paths,std::uint32_t vocabulary) {
    std::vector<std::uint32_t> ids;std::vector<std::uint8_t> seen(vocabulary,0U);
    for(std::size_t begin=0;begin<=paths.size();) {
        const auto end=std::min(paths.find(',',begin),paths.size());
        if(end>begin) {
            const std::string_view entry(paths.data()+begin,end-begin);
            for(const auto id:is_vocabulary_range(entry)?vocabulary_range_ids(entry,vocabulary):
                    read_one_token_file(std::string(entry),vocabulary))
                if(!seen[id]) {seen[id]=1U;ids.push_back(id);}
        }
        begin=end+1U;
    }
    require(!ids.empty(),"MTP draft vocabulary list names no ids");
    return ids;
}
namespace {
// Ids one list entry can contribute: a range's width or a file's uint32 count. Unreadable or malformed: the vocabulary.
std::uint64_t vocabulary_entry_bound(std::string_view entry,std::uint32_t vocabulary) noexcept {
    try {
        if(HipMtpDraftHead::is_vocabulary_range(entry)) return vocabulary_range_ids(entry,vocabulary).size();
        std::ifstream in(std::string(entry),std::ios::binary|std::ios::ate);
        if(!in.good()) return vocabulary;
        const auto bytes=static_cast<std::uint64_t>(in.tellg());
        return bytes && bytes%4U==0U ? std::min<std::uint64_t>(bytes/4U,vocabulary) : vocabulary;
    } catch(...) {return vocabulary;}
}
std::uint64_t vocabulary_list_bound(std::string_view list,std::uint32_t vocabulary) noexcept {
    std::uint64_t total=0;
    for(std::size_t begin=0;begin<=list.size();) {
        const auto end=std::min(list.find(',',begin),list.size());
        if(end>begin) total+=vocabulary_entry_bound(list.substr(begin,end-begin),vocabulary);
        begin=end+1U;
    }
    return std::min<std::uint64_t>(total,vocabulary);
}
} // namespace
std::uint64_t HipMtpDraftHead::vocabulary_capacity_bound(const std::string& spec,std::uint32_t vocabulary) noexcept {
    if(spec.empty()) return 0;
    if(spec.rfind("auto:",0)!=0) return vocabulary_list_bound(spec,vocabulary);
    // Every outcome of resolve_vocabulary_spec: the core alone, or core32k (or the forced core) plus one language pack.
    try {
        const auto dir=spec.substr(5);
        const bool policy2=auto_vocabulary_policy2();
        const auto& forced=auto_forced_core();
        if(dir.empty() || forced.find('/')!=std::string::npos) return vocabulary;
        const auto core=[&](const std::string& size) {return vocabulary_entry_bound(dir+"/core"+size+".bin",vocabulary);};
        std::uint64_t pack=0;bool any=false;
        static constexpr const char* languages[]={"de","es","fr","it","pt","ru","ja","zh"};
        for(const auto* language:languages) {
            const auto path=dir+"/pack-"+language+"16k.bin";
            if(!std::ifstream(path,std::ios::binary)) continue;
            any=true;
            const auto pack2=dir+"/pack2-"+language+".bin";
            pack=std::max(pack,policy2 && std::ifstream(pack2,std::ios::binary) ?
                vocabulary_entry_bound(pack2,vocabulary) : vocabulary_entry_bound(path,vocabulary));
        }
        const auto alone=core(!forced.empty()?forced:policy2?std::string("64k"):std::string("32k"));
        const auto with_pack=any ? core(forced.empty()?std::string("32k"):forced)+pack : 0U;
        return std::min<std::uint64_t>(std::max(alone,with_pack),vocabulary);
    } catch(...) {return vocabulary;}
}
} // namespace strix
