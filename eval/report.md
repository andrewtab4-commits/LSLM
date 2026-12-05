# LSLM comparison

Correct answers per question set. closed = the model alone (no packs, no tools); env = in LSLM's environment (the app's prompt, search tool and packs); web = env + web search.

| model | mode | popular | facts | edited | absent | maths | conflict | web | all | wrong (made up) | said "not found" | from memory (edited) | tokens/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bag-600m | closed | 97% (38) | 18% (100) | – | – | 10% (10) | – | – | 38% | 52% | 10% | – | 197 |
| baguettotron | closed | 87% (38) | 17% (100) | – | – | 0% (10) | – | – | 34% | 62% | 4% | – | 212 |
| lfm3-1.7b | closed | 100% (38) | 23% (100) | – | – | 100% (10) | – | – | 48% | 44% | 8% | – | 95 |
| lslm1 | closed | 0% (38) | 0% (100) | – | – | 0% (10) | – | – | 0% | 100% | 0% | – | 434 |
| bag-600m | env | 0% (38) | 1% (100) | 0% (40) | 7% (30) | 0% (10) | 0% (50) | – | 1% | 99% | 0% | 0% | 188 |
| baguettotron | env | 84% (38) | 70% (100) | 65% (40) | 17% (30) | 10% (10) | 34% (50) | – | 56% | 42% | 2% | 5% | 198 |
| lfm3-1.7b | env | 97% (38) | 97% (100) | 90% (40) | 97% (30) | 30% (10) | 98% (50) | – | 94% | 3% | 4% | 2% | 94 |
| lslm1 | env | 79% (38) | 92% (100) | 90% (40) | 87% (30) | 0% (10) | 6% (50) | – | 70% | 30% | 0% | 0% | 368 |
| bag-600m | web | – | – | – | – | – | – | 0% (30) | 0% | 100% | 0% | – | 183 |
| baguettotron | web | – | – | – | – | – | – | 100% (30) | 100% | 0% | 0% | – | 191 |
| lfm3-1.7b | web | – | – | – | – | – | – | 97% (30) | 97% | 3% | 0% | – | 94 |
| lslm1 | web | – | – | – | – | – | – | 53% (30) | 53% | 40% | 7% | – | 357 |

Sets: popular = well-known facts; facts = facts from articles LSLM never trained on; edited = facts changed in the pack (right = the pack's value, "from memory" = the real value); absent = made-up subjects (right = "not found"); maths = arithmetic; conflict = two packs disagree (right = both values); web = recent events.

