#pragma once

// A multi-window MiniCPM talker drain has a learned chunk boundary EOS
// distinct in meaning (but not token ID) from the utterance EOS.
constexpr bool mask_drain_eos(bool duplex_final, int committed) {
    return duplex_final && committed >= 25 && committed % 25 < 5;
}
