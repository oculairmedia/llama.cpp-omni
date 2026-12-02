#include "../tools/server/speech-turn-gate.h"
#include <cassert>
#include <string>

int main() {
    speech_turn_gate g;
    std::string wire;
    auto a = g.begin();
    assert(a == g.begin()); // another input frame, not another speech turn
    assert(g.deliver(a, false, [&]{ wire += "pcm;"; }));
    assert(g.cancel(a, [&]{ wire += "cancel;"; }));
    auto b = g.begin();
    assert(b != a);
    assert(!g.deliver(a, true, [&]{ wire += "stale;"; }));
    assert(g.deliver(b, true, [&]{ wire += "last_pcm;done;"; }));
    assert(!g.deliver(b, true, [&]{ wire += "duplicate;"; }));
    assert(wire == "pcm;cancel;last_pcm;done;");
}
