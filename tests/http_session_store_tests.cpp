#include "../apps/hip_session_store.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/serve/chat_template.hpp"
#include "strix/serve/message_starts.hpp"
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#ifndef _WIN32
#include <sys/wait.h>
#endif

namespace {
void check(bool value,const char* why){if(!value)throw std::runtime_error(why);}
template<class F>void refused(F f){bool threw=false;try{f();}catch(const std::exception&){threw=true;}check(threw,"expected refusal");}
strix::PrefixCacheBuffer heap(std::uint64_t n){return {std::shared_ptr<std::byte>(new std::byte[static_cast<std::size_t>(n?n:1)],std::default_delete<std::byte[]>()),n};}
strix::ModelContentIdentity hash(std::string_view s){return strix::sha256_bytes(std::as_bytes(std::span(s.data(),s.size())));}

// A named chat session with thinking on, turn after turn, as the bridge runs it: lookup, the anchor at the prompt's
// generation header, the reply-end frontier. The template is the production renderer; the tokenizer is a stand-in
// with the two properties that matter (control strings are single ids and "\n\n" is one id, so the reply header's
// "<think>\n" and a re-rendered empty block's "<think>\n\n" part ways one token before the prompt's end).
namespace thinking {
using strix::decode_cli::HttpSessionStore;
using strix::decode_cli::SessionLookup;
constexpr std::uint32_t im_end = 1001;
std::vector<std::uint32_t> encode(std::string_view text) {
    static constexpr std::pair<std::string_view, std::uint32_t> words[] = {
        {"<|im_start|>", 1000}, {"<|im_end|>", im_end}, {"<think>", 1002}, {"</think>", 1003}, {"\n\n", 300}};
    std::vector<std::uint32_t> out;
    while (!text.empty()) {
        bool word = false;
        for (const auto& [name, id] : words)
            if (text.starts_with(name)) { out.push_back(id); text.remove_prefix(name.size()); word = true; break; }
        if (word) continue;
        out.push_back(static_cast<unsigned char>(text.front()));
        text.remove_prefix(1);
    }
    return out;
}
struct Turn {
    std::vector<std::uint32_t> prompt;
    std::uint32_t anchor = 0;
};
Turn render(const std::string& messages, std::optional<bool> enable_thinking = {}) {
    strix::serve::ChatTemplateInput input;
    input.messages = strix::serve::parse_json(messages);
    input.enable_thinking = enable_thinking;
    const auto text = strix::serve::render_chat_template(input);
    Turn out{encode(text), 0};
    input.add_generation_prompt = false;
    const strix::serve::MessageStartIdentity identity{"session-anchor", {}};
    const auto cut = strix::serve::message_start(text, out.prompt, strix::serve::render_chat_template(input), identity, identity, encode);
    check(cut.has_value(), "the history without its generation header is not a token prefix of the prompt");
    out.anchor = *cut;
    return out;
}
strix::PrefixCacheBuffer envelope(const strix::SessionCompatibility& compat, std::span<const std::uint32_t> tokens,
                                  std::optional<std::uint32_t> pending) {
    strix::SessionCheckpoint c{compat, {}, {}};
    c.frontier.tokens.assign(tokens.begin(), tokens.end());
    c.frontier.consumed = c.frontier.accepted = tokens.size();
    c.frontier.predictor = tokens.size() - 1U;
    c.frontier.pending = pending;
    c.sections.push_back({"mtp.kv", heap(64)});
    return strix::encode_session_checkpoint(c, heap);
}
struct Ran {
    SessionLookup lookup;
    std::uint64_t restored = 0;  // prompt tokens the turn did not run again
};
// One turn: what the lookup gave, then the anchor (when the store keeps anchors) and the reply-end frontier.
Ran run(HttpSessionStore& store, const strix::SessionCompatibility& compat, const std::string& id, const Turn& turn,
        std::string_view reply, bool cancelled = false) {
    Ran out;
    out.lookup = store.lookup(id, turn.prompt, true, store.anchors());
    if (out.lookup.checkpoint) out.restored = out.lookup.checkpoint->frontier.tokens.size();
    if (store.anchors() && turn.anchor > out.restored)
        check(store.park_anchor(id, envelope(compat, std::span(turn.prompt).first(turn.anchor), {})), "anchor not stored");
    auto generated = encode(reply);
    generated.push_back(im_end);
    auto full = turn.prompt;
    full.insert(full.end(), generated.begin(), generated.end() - 1);
    if (cancelled) store.invalidate_turn(id);
    else store.park(id, envelope(compat, full, generated.back()));
    return out;
}
std::int64_t stat(HttpSessionStore& store, const char* key, const char* inner = nullptr) {
    const auto stats = strix::serve::parse_json(store.command("stats", "", ""));
    const auto* value = stats.find(key);
    check(value != nullptr, "session stats field missing");
    if (inner) value = value->find(inner);
    check(value != nullptr, "session stats inner field missing");
    return value->as_int();
}
void test(const strix::SessionCompatibility& compat) {
    const std::string system = R"({"role":"system","content":"You add numbers."},)";
    const std::string q1 = R"({"role":"user","content":"What is 2+2?"})";
    const std::string q2 = R"({"role":"user","content":"And 3+3?"})";
    const std::string q3 = R"({"role":"user","content":"And 4+4?"})";
    const std::string a1 = R"({"role":"assistant","content":"4"},)";
    const std::string a2 = R"({"role":"assistant","content":"6"},)";
    const auto t1 = render("[" + system + q1 + "]");
    const auto t2 = render("[" + system + q1 + "," + a1 + q2 + "]");                 // a client that sends `content` only
    const auto t3 = render("[" + system + q1 + "," + a1 + q2 + "," + a2 + q3 + "]");
    const std::string_view r1 = "The user asks a sum.\n</think>\n\n4", r2 = "Six, as before.\n</think>\n\n6";
    check(t1.anchor < t1.prompt.size() && t1.anchor < t2.anchor && t2.anchor < t3.anchor, "anchors do not deepen with the conversation");
    check(std::equal(t1.prompt.begin(), t1.prompt.begin() + t1.anchor, t2.prompt.begin()) &&
          std::equal(t2.prompt.begin(), t2.prompt.begin() + t2.anchor, t3.prompt.begin()), "the next prompt does not repeat the anchor");
    {
        // The defect, counted: without anchors every turn after the first is a miss of a stored frontier.
        HttpSessionStore plain({}, 1U << 20, 4, heap, compat);
        check(!plain.anchors() && !plain.park_anchor("chat", envelope(compat, std::span(t1.prompt).first(t1.anchor), {})), "a store without an anchor budget kept one");
        auto ran = run(plain, compat, "chat", t1, r1);
        check(!ran.lookup.checkpoint && !ran.lookup.diverged, "first turn is a plain miss");
        ran = run(plain, compat, "chat", t2, r2);
        check(!ran.lookup.checkpoint && ran.lookup.diverged, "a re-rendered thinking reply must be a diverged miss");
        // "<think>\n" (the header) against "<think>\n\n</think>" (the empty block): the last prompt token differs.
        check(ran.lookup.common + 1U == t1.prompt.size() && ran.lookup.frontier > t1.prompt.size(), "divergence point");
        check(stat(plain, "hits") == 0 && stat(plain, "misses") == 2 && stat(plain, "diverged") == 1, "plain store counters");
        check(!strix::serve::parse_json(plain.command("stats", "", "")).find("anchors"), "a store without anchors reports none");
        check(!plain.matching("chat", t3.prompt), "matching() is the reply-end frontier only");
    }
    HttpSessionStore store({}, 1U << 20, 4, heap, compat, UINT64_MAX, 1U << 19);
    check(store.anchors(), "anchor budget");
    auto ran = run(store, compat, "chat", t1, r1);
    check(!ran.lookup.checkpoint && ran.restored == 0, "first turn runs its whole prompt");
    ran = run(store, compat, "chat", t2, r2);
    check(ran.lookup.checkpoint && ran.lookup.anchor && ran.lookup.diverged, "turn 2 must resume at the anchor of turn 1");
    // What is left to run is the generation header alone (13 ids in this stand-in: the role name is bytes).
    check(ran.restored == t1.anchor && ran.restored + encode("<|im_start|>assistant\n<think>\n").size() == t1.prompt.size(),
          "turn 2 reruns only the reply header and what follows");
    check(!ran.lookup.checkpoint->frontier.pending, "an anchor has no pending token");
    ran = run(store, compat, "chat", t3, "8");
    check(ran.lookup.anchor && ran.restored == t2.anchor && ran.restored > t1.prompt.size(), "turn 3 must resume at the anchor of turn 2");
    check(stat(store, "hits") == 0 && stat(store, "misses") == 1 && stat(store, "diverged") == 2, "anchored store counters");
    check(stat(store, "anchors", "hits") == 2 && stat(store, "anchors", "parks") == 3 && stat(store, "anchors", "parked") == 1, "anchor counters");
    check(stat(store, "anchors", "ram_bytes") > 0 && stat(store, "anchors", "ram_budget") == (1 << 19), "anchor budget is reported");
    check(store.snapshot().named.hits == 0 && store.snapshot().named.misses == 1, "an anchor hit is neither a hit nor a miss");
    {
        // A client that sends the reasoning back exactly as generated extends the reply-end frontier: the deeper one wins.
        const auto echo = render("[" + system + q1 + R"(,{"role":"assistant","reasoning_content":"The user asks a sum.","content":"4"},)" + q2 + "]");
        HttpSessionStore both({}, 1U << 20, 4, heap, compat, UINT64_MAX, 1U << 19);
        (void)run(both, compat, "echo", t1, r1);
        const auto second = run(both, compat, "echo", echo, r2);
        check(second.lookup.checkpoint && !second.lookup.anchor && !second.lookup.diverged && second.restored > t1.prompt.size(), "an exact echo must take the reply-end frontier");
        check(*second.lookup.checkpoint->frontier.pending == im_end && stat(both, "hits") == 1 && stat(both, "anchors", "hits") == 0, "reply-end hit counters");
        // Whitespace the model generated and the template strips: the frontier is left, the anchor holds.
        (void)run(both, compat, "space", t1, "The user asks a sum. \n</think>\n\n4");
        const auto stripped = run(both, compat, "space", echo, r2);
        check(stripped.lookup.anchor && stripped.lookup.diverged && stripped.restored == t1.anchor, "stripped reasoning must fall back to the anchor");
        // Thinking off: the reply renders back as generated, the frontier is extended as before.
        const auto off1 = render("[" + system + q1 + "]", false), off2 = render("[" + system + q1 + "," + a1 + q2 + "]", false);
        (void)run(both, compat, "off", off1, "4");
        const auto off = run(both, compat, "off", off2, "6");
        // the frontier is the prompt and the reply's one token; its stop token is the pending one
        check(off.lookup.checkpoint && !off.lookup.anchor && !off.lookup.diverged && off.restored == off1.prompt.size() + 1U &&
              *off.lookup.checkpoint->frontier.pending == im_end, "a thinking-off session extends its frontier");
    }
    {
        // A cancelled turn forgets its frontier and keeps the anchor; delete removes both; another conversation misses.
        HttpSessionStore keep({}, 1U << 20, 4, heap, compat, UINT64_MAX, 1U << 19);
        (void)run(keep, compat, "chat", t1, r1, true);
        auto again = keep.lookup("chat", t1.prompt);
        check(again.anchor && !again.diverged && again.checkpoint->frontier.tokens.size() == t1.anchor, "a cancelled turn's retry must resume at its anchor");
        const auto other = render("[" + system + R"({"role":"user","content":"Another question"})" + "]");
        check(!keep.lookup("chat", other.prompt).checkpoint, "an anchor of other tokens was accepted");
        check(!keep.lookup("chat", std::span(t1.prompt).first(t1.anchor)).checkpoint, "an anchor must leave a token to run");
        check(!keep.lookup("chat", t1.prompt, true, false).checkpoint, "anchors off for a lookup");
        (void)keep.command("delete", "chat", "");
        check(!keep.lookup("chat", t1.prompt).checkpoint && stat(keep, "anchors", "parked") == 0, "delete left the anchor");
        // The anchor pool is a part of the budget, never beside it, and an anchor larger than it is not stored.
        HttpSessionStore tiny({}, 1U << 20, 4, heap, compat, UINT64_MAX, 64);
        check(!tiny.park_anchor("chat", envelope(compat, std::span(t1.prompt).first(t1.anchor), {})), "an anchor over its budget was stored");
        check(stat(tiny, "ram_budget") + stat(tiny, "anchors", "ram_budget") == (1 << 20), "anchor budget is carved from the session budget");
    }
}
}  // namespace thinking
}
int main(){
    const auto dir=std::filesystem::temp_directory_path()/("strix-http-session-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try{
        using namespace strix;using namespace strix::decode_cli;
        check(session_capture_peak_bound(10,2,20,400,400)==200,"four-copy capture bound");
        for(const auto available:{0ULL,199ULL}) {
            try { (void)session_capture_peak_bound(10,2,20,400,available); check(false,"fresh UMA refusal missing"); }
            catch(const SessionApiError& e) {check(e.status==507 && e.code=="session_budget","typed local UMA refusal");}
        }
        refused([&]{(void)session_capture_peak_bound(10,2,UINT64_MAX,UINT64_MAX,UINT64_MAX);});
        SessionCompatibility compat{hash("model"),hash("exe"),"fixed serial controller v1",true};
        SessionCheckpoint checkpoint{compat,{}, {}};
        checkpoint.frontier.consumed=3;checkpoint.frontier.accepted=3;checkpoint.frontier.predictor=2;
        checkpoint.frontier.tokens={1,2,3};checkpoint.frontier.pending=4;checkpoint.frontier.emitted=1;
        auto payload=heap(8192);std::memset(payload.data.get(),7,8192);
        checkpoint.sections.push_back({"mtp.kv",payload});checkpoint.sections.push_back({"mtp.held",heap(32)});
        auto blob=encode_session_checkpoint(checkpoint,heap);
        const std::vector<std::uint32_t> prompt{1,2,3,4,5};
        check(session_prompt_extends(checkpoint.frontier,prompt),"extension rejected");
        check(!session_prompt_extends(checkpoint.frontier,std::vector<std::uint32_t>{1,2,3,9,5}),"pending mismatch accepted");
        check(!session_prompt_extends(checkpoint.frontier,std::vector<std::uint32_t>{1,9,3,4,5}),"token mismatch accepted");
        check(!session_prompt_extends(checkpoint.frontier,std::vector<std::uint32_t>{1,2,3}),"missing pending accepted");
        {
            const auto tier=dir/"prefix-startup";
            std::filesystem::create_directories(tier);
            { std::ofstream seed(tier/"occupancy"); seed << "payload"; }
            PrefixStateCache prefix({1234,tier,5678},heap);
            StateCacheStatsMirror startup; startup.publish(prefix_snapshot(prefix));
            const auto stats=*serve::parse_json(startup.read()).find("engine")->find("state_cache");
            check(stats.find("host")->find("budget_bytes")->as_int()==1234,"prefix startup host budget");
            check(stats.find("disk")->find("budget_bytes")->as_int()==5678,"prefix startup disk budget");
            check(stats.find("disk")->find("payload_bytes")->as_int()==7,"prefix startup disk occupancy");
        }
        {
            PrefixStateCache prefix({1234,{},0},heap);
            prefix.record_snapshot_preparation(); prefix.record_snapshot_preparation();
            prefix.record_staging(512,128,true);
            set_prefix_batch_certification_enabled(true);
            StateCacheStatsMirror stats; stats.publish(prefix_snapshot(prefix));
            auto p=*serve::parse_json(stats.read()).find("engine")->find("state_cache")->find("prefix");
            check(p.find("snapshot_preparations")->as_int()==2 && p.find("staging_bytes")->as_int()==128,"HTTP stats expose preparations and live staging");
            prefix.record_staging(512,128,false); stats.publish(prefix_snapshot(prefix));
            p=*serve::parse_json(stats.read()).find("engine")->find("state_cache")->find("prefix");
            check(p.find("snapshot_preparations")->as_int()==2 && p.find("staging_bytes")->as_int()==0,"settled HTTP stats retain monotonic count and zero staging");
            set_prefix_batch_certification_enabled(false);
            check(!state_cache_json(prefix_snapshot(prefix)).find("prefix")->find("snapshot_preparations"),"default-off stats omit preparation counter");
        }
        HttpSessionStore store(dir,1U<<20,2,heap,compat);
        StateCacheStatsMirror mirror;
        auto initial=serve::parse_json(store.command("stats","",""));
        mirror.publish(store.snapshot(),initial);
        auto published=serve::parse_json(mirror.read());
        for(const auto* key:{"tombstone_bytes","tombstones","disk_fallback_disabled","max_parked","evicted"})
            check(published.find("engine")->find(key)->dump()==initial.find("engine")->find(key)->dump(),"startup legacy engine field lost");
        for(const auto* key:{"ram_bytes","ram_budget","parked","disk_bytes","hits","misses","refusals"})
            check(published.find(key)->dump()==initial.find(key)->dump(),"startup legacy top field lost");
        auto sample=*published.find("engine")->find("state_cache");
        check(sample.find("disk")->find("budget_bytes")->dump()==serve::Json(store.snapshot().disk.budget_bytes).dump(),"startup disk budget lost");
        check(sample.find("published")->as_bool() && sample.find("sequence")->as_int()==1,"initial publication metadata");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        auto aged=*serve::parse_json(mirror.read()).find("engine")->find("state_cache");
        check(aged.find("sequence")->as_int()==1 && aged.find("age_ms")->as_double()>sample.find("age_ms")->as_double(),"read-time freshness without publication");
        mirror.publish(store.snapshot(),initial);
        check(serve::parse_json(mirror.read()).find("engine")->find("state_cache")->find("sequence")->as_int()==2,"publication sequence advances");
        store.park("A",blob);store.park("B",blob);
        check(store.matching("A",prompt).has_value(),"A-B-A parking failed");
        check(!store.matching("A",std::vector<std::uint32_t>{1,2,3,9,5}),"mismatch was not a miss");
        store.park("C",blob);
        check(!store.matching("B",prompt),"count LRU did not evict B");
        (void)store.command("checkpoint","A","disk");
        {
            HttpSessionStore restarted(dir,1U<<20,2,heap,compat);
            auto restored=restarted.matching("A",prompt,false);
            check(restarted.snapshot().named.parked==0,"no-store disk hit promoted named state");
            auto before=read_session_checkpoint(dir/"A",compat,heap,1U<<20);
            check(restored && restored->sections[0].payload.data.get()!=payload.data.get(),"named restore must use a copy");
            restored->sections[0].payload.data.get()[0]=std::byte{99};
            auto after=read_session_checkpoint(dir/"A",compat,heap,1U<<20);
            check(before.bytes==after.bytes && !std::memcmp(before.data.get(),after.data.get(),before.bytes),"no-store continuation changed published envelope");
            restored=restarted.matching("A",prompt);

            check(restored && restored->frontier.predictor==2 && restored->frontier.pending==4U,"restart frontier changed");
            check(restored->sections[0].payload.bytes==8192 && !std::memcmp(restored->sections[0].payload.data.get(),payload.data.get(),8192),"restart bytes changed");
            check(serve::parse_json(restarted.command("list","","")).find("sessions")->size()==1,"disk list missing session");
            check(!restarted.command("stats","","").empty(),"missing stats");
        }
        {
            const auto tier=dir/"bounded";
            HttpSessionStore bounded(tier,1U<<20,2,heap,compat,blob.bytes);
            bounded.park("first",blob); bounded.park("second",blob);
            check(!std::filesystem::exists(tier/"first"/"session.bin") &&
                std::filesystem::exists(tier/"second"/"session.bin"),"disk byte cap did not evict oldest checkpoint");
            HttpSessionStore restart(tier,1U<<20,2,heap,compat,blob.bytes);
            check(restart.matching("second",prompt).has_value(),"default disk tier restart miss");
        }
        // Atomic replacement must budget the old destination plus the temporary file.
        {
            HttpSessionStore peak(dir/"peak",1U<<20,2,heap,compat,blob.bytes);
            peak.park("A",blob);
            try { (void)peak.command("checkpoint","A","disk"); check(false,"replacement escaped peak quota"); }
            catch (const SessionApiError& e) { check(e.status==507 && e.code=="session_budget","wrong budget error"); }
            auto stats=serve::parse_json(peak.command("stats","",""));
            check(stats.find("disk_bytes")->as_int()==static_cast<std::int64_t>(blob.bytes) &&
                stats.find("refusals")->as_int()==1,"disk stats or refusals missing");
            HttpSessionStore replacement(dir/"replacement",1U<<20,2,heap,compat,blob.bytes*2);
            replacement.park("A",blob);
            (void)replacement.command("checkpoint","A","disk");
            check(serve::parse_json(replacement.command("stats","","")).find("disk_bytes")->as_int()==static_cast<std::int64_t>(blob.bytes),
                "replacement peak admitted but final usage incorrect");
            auto rows=serve::parse_json(peak.command("list","",""));
            const auto& row=rows.find("sessions")->as_array().at(0);
            for (const auto* key : {"id","position","consumed","pending","bytes","state","durability"})
                check(row.find(key)!=nullptr,"common list field missing");
        }
#ifndef _WIN32
        // Independent stores/processes start publication together into a one-envelope quota.
        {
            const auto shared=dir/"processes";
            int barrier[2]; check(::pipe(barrier)==0,"pipe failed");
            std::vector<pid_t> children;
            for (unsigned i=0;i<4;++i) {
                const auto pid=::fork(); check(pid>=0,"fork failed");
                if (!pid) {
                    ::close(barrier[1]); char signal=0;
                    if (::read(barrier[0],&signal,1)!=1) ::_exit(2);
                    try {
                        HttpSessionStore writer(shared,1U<<20,2,heap,compat,blob.bytes);
                        writer.park("worker_"+std::to_string(i),blob);
                        ::_exit(0);
                    } catch (...) { ::_exit(3); }
                }
                children.push_back(pid);
            }
            ::close(barrier[0]); check(::write(barrier[1],"xxxx",4)==4,"barrier failed"); ::close(barrier[1]);
            for (const auto pid : children) { int status=0; check(::waitpid(pid,&status,0)==pid && WIFEXITED(status) && WEXITSTATUS(status)==0,"writer failed"); }
            HttpSessionStore observer(shared,1U<<20,2,heap,compat,blob.bytes);
            check(serve::parse_json(observer.command("stats","","")).find("disk_bytes")->as_int()==static_cast<std::int64_t>(blob.bytes),"interprocess quota exceeded");
        }
#endif
        {
            HttpSessionStore api(dir/"errors",1U<<20,2,heap,compat);
            try { (void)api.command("resume","unknown",""); check(false,"missing session accepted"); }
            catch (const SessionApiError& e) {
                auto json=serve::session_error(e.code,e.what(),e.status);
                check(e.status==404 && json.find("error")->find("code")->as_string()=="session_not_found","404 shape");
            }
            publish_session_checkpoint(dir/"errors"/"bad",blob);
            { std::ofstream corrupt(dir/"errors"/"bad"/"session.bin",std::ios::binary|std::ios::trunc); corrupt<<"corrupt"; }
            try { (void)api.command("resume","bad",""); check(false,"corrupt session accepted"); }
            catch (const SessionApiError& e) { check(e.status==422 && e.code=="session_corrupt","corrupt status"); }
        }
        auto wrong=compat;wrong.numerical_config+="wrong";
        HttpSessionStore incompatible(dir,1U<<20,2,heap,wrong);
        check(!incompatible.matching("A",prompt),"incompatible opportunistic restore was not miss");
        try { (void)incompatible.command("resume","A",""); check(false,"incompatible accepted"); }
        catch (const SessionApiError& e) { check(e.status==409 && e.code=="session_incompatible","incompatible status"); }
        refused([&]{(void)store.command("checkpoint","A","invalid");});
        refused([&]{(void)store.command("delete","../A","");});
        refused([&]{store.admit((1U<<20)+1U);});
        // Outstanding resume handles remain charged even after deletion, including temporary reservation.
        PrefixStateCache cache({blob.bytes*2U+4096U,{},0},heap);
        check(cache.park_session("held",heap(blob.bytes),2),"park failed");
        auto held=cache.resume_session("held");check(cache.delete_session("held"),"delete failed");
        check(!cache.admit_session_working_bytes(cache.policy().host_byte_budget),"retained handle escaped budget");
        held={};
        // checkpoint still owns section bytes, but the encoded envelope is no longer retained externally.
        check(cache.admit_session_working_bytes(cache.policy().host_byte_budget),"released envelope still charged");
        store.park("A",encode_session_checkpoint(checkpoint,heap));
        check(std::filesystem::exists(dir/"A"/"session.bin"),"explicit durable checkpoint was removed by RAM turn");
        store.park("D",encode_session_checkpoint(checkpoint,heap));
        store.park("E",encode_session_checkpoint(checkpoint,heap));
        check(!store.matching("A",prompt),"evicted newer RAM frontier fell back to stale disk");
        store.park("A",encode_session_checkpoint(checkpoint,heap));store.invalidate_turn("A");
        check(!store.matching("A",prompt),"cancelled turn restored stale disk");
        (void)store.command("delete","A","");check(!store.matching("A",prompt),"deleted session resumed");
        // Unique RAM-only names allocate no tombstones, even with disk enabled.
        HttpSessionStore churn(dir,1U<<20,2,heap,compat);
        for (unsigned i=0;i<1000;++i) churn.park("ram_"+std::to_string(i),blob);
        auto churn_stats=serve::parse_json(churn.command("stats","",""));
        check(churn_stats.find("engine")->find("tombstones")->as_int()==0,"RAM-only names retained tombstones");
        check(churn_stats.find("engine")->find("tombstone_bytes")->as_int()==258,"metadata reservation changed");
        check(churn_stats.find("ram_bytes")->as_int()<=1U<<20,"metadata escaped RAM budget");
        // More dirty durable names than the reserved slots fail closed globally.
        for (const auto* name : {"disk_1","disk_2","disk_3"}) {
            churn.park(name,blob);(void)churn.command("checkpoint",name,"disk");
            churn.invalidate_turn(name);
        }
        auto saturated=serve::parse_json(churn.command("stats","",""));
        check(saturated.find("engine")->find("disk_fallback_disabled")->as_bool(),"tombstone overflow did not fail closed");
        check(saturated.find("engine")->find("tombstones")->as_int()<=2,"tombstone limit exceeded");
        for (const auto* name : {"disk_1","disk_2","disk_3"})
            check(!churn.matching(name,prompt),"overflow resurrected stale disk frontier");
        churn.park("current",blob);check(churn.matching("current",prompt).has_value(),"overflow disabled RAM lookup");
        HttpSessionStore disk_restart(dir,1U<<20,2,heap,compat);
        check(disk_restart.matching("disk_1",prompt).has_value(),"restart did not restore explicit durable checkpoint");
        HttpSessionStore ram_only({},1U<<20,2,heap,compat);
        ram_only.park("ram",blob);ram_only.invalidate_turn("ram");
        check(serve::parse_json(ram_only.command("stats","","")).find("engine")->find("tombstone_bytes")->as_int()==0,"RAM-only store reserved tombstones");
        thinking::test(compat);
        std::filesystem::remove_all(dir);std::cout<<"http_session_store_tests PASS\n";return 0;
    }catch(const std::exception& e){std::cerr<<"http_session_store_tests FAIL: "<<e.what()<<'\n';std::error_code ec;std::filesystem::remove_all(dir,ec);return 1;}
}
