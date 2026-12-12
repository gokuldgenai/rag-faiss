from chunker import overlap_tail, _take_from_end

table = "Price list:\nApple 1\nBanana 2\nCherry 3"
para = "Dogs love walks. They bark at the mailman."

for n in [3, 5, 8, 12]:
    print(f"overlap={n}")
    print("  table →", repr(overlap_tail(table, n)))
    print("  para  →", repr(overlap_tail(para, n)))