engines: {('ts-env-perf/twilight/__init__.py', '544e59a'): 3998}

| category | model / group | replayed | identical | different | USSR / USA | mean CPU s |
|---|---|---|---|---|---|---|
| R1 a: no mask vs SafeGreedy | N | 280 | 280 | 0 | 140 / 140 | 16 |
| R1 a: no mask vs SafeGreedy | S | 280 | 278 | 2 | 140 / 140 | 17 |
| R1 b: mask vs SafeGreedy | N | 280 | 280 | 0 | 140 / 140 | 27 |
| R1 b: mask vs SafeGreedy | S | 280 | 278 | 2 | 140 / 140 | 29 |
| R1 c: vs original greedy | N | 280 | 280 | 0 | 140 / 140 | 8 |
| R1 c: vs original greedy | S | 280 | 278 | 2 | 140 / 140 | 9 |
| R1 d | Na | 280 | 280 | 0 | 140 / 140 | 17 |
| R1 e | N_init | 112 | 112 | 0 | 56 / 56 | 16 |
| R1 e | N_order | 56 | 56 | 0 | 28 / 28 | 18 |
| R1 e | N_sub | 112 | 112 | 0 | 56 / 56 | 17 |
| R1 f: value vs value | S vs N | 280 | 280 | 0 | 140 / 140 | 23 |
| R2 P1 head-to-head | h_N | 31 | 31 | 0 | 15 / 16 | 58 |
| R2 P1 head-to-head | h_Nmatch_p5k | 35 | 35 | 0 | 18 / 17 | 59 |
| R2 P1 head-to-head | h_Nplus | 239 | 239 | 0 | 118 / 121 | 63 |
| R2 P1 head-to-head | h_V2mix | 243 | 243 | 0 | 121 / 122 | 58 |
| R2 P1 head-to-head | h_V2mix_p5k | 29 | 29 | 0 | 15 / 14 | 58 |
| R2 P1 head-to-head | h_V2only_p5k | 37 | 37 | 0 | 17 / 20 | 52 |
| R2 P2 | a_Nearly | 260 | 260 | 0 | 130 / 130 | 18 |
| R2 P2 | a_Snosui | 260 | 260 | 0 | 130 / 130 | 15 |
| R2 g | g_V1gen_p5k1 | 200 | 200 | 0 | 100 / 100 | 6 |
| search (V leaf) | A2_n6m4k4_play_alpha05 | 15 | 15 | 0 | 8 / 7 | 236 |
| search (V leaf) | A_n6m4k4_play | 10 | 10 | 0 | 4 / 6 | 214 |
| search (V leaf) | A_n6m4k4_play_vs_sg | 8 | 8 | 0 | 4 / 4 | 126 |
| search (V leaf) | B_n6m4k4_play_use | 8 | 8 | 0 | 4 / 4 | 296 |
| search (V leaf) | C_n6m4k4_d3 | 9 | 9 | 0 | 4 / 5 | 710 |
| search (V leaf) | D_policyopp_n6m4k4_play | 7 | 7 | 0 | 4 / 3 | 135 |
| search (V leaf) | F_A2_vs_sg_s7000a | 8 | 8 | 0 | 4 / 4 | 132 |
| search (V leaf) | F_A2_vs_sg_s7000b | 8 | 8 | 0 | 4 / 4 | 88 |
| search (V leaf) | F_A2_vs_vsafe_s9000a | 10 | 10 | 0 | 5 / 5 | 166 |
| search (V leaf) | F_A2_vs_vsafe_s9000b | 9 | 9 | 0 | 4 / 5 | 220 |
| search (V leaf) | dev_s_n6m4k4 | 4 | 4 | 0 | 2 / 2 | 121 |
| search (linear leaf) | L_lin_n6m4k4_own | 44 | 44 | 0 | 23 / 21 | 171 |
| search (linear leaf) | L_lin_n6m4k4_own_vs_sg | 4 | 4 | 0 | 4 / 0 | 51 |

| category | replayed | identical | different |
|---|---|---|---|
| R1 a: no mask vs SafeGreedy | 560 | 558 | 2 |
| R1 b: mask vs SafeGreedy | 560 | 558 | 2 |
| R1 c: vs original greedy | 560 | 558 | 2 |
| R1 d | 280 | 280 | 0 |
| R1 e | 280 | 280 | 0 |
| R1 f: value vs value | 280 | 280 | 0 |
| R2 P1 head-to-head | 614 | 614 | 0 |
| R2 P2 | 520 | 520 | 0 |
| R2 g | 200 | 200 | 0 |
| search (V leaf) | 96 | 96 | 0 |
| search (linear leaf) | 48 | 48 | 0 |
| **all recorded games** | **3998** | **3992** | **6** |

| ending | r1 | r2 | search | hand-written | total |
|---|---|---|---|---|---|
| defcon | 805 | 221 | 11 | 749 | 1786 |
| cuban_missile_crisis | 4 | 0 | 0 | 2 | 6 |
| held_scoring_card | 322 | 85 | 1 | 52 | 460 |
| wargames | 128 | 123 | 4 | 128 | 383 |
| europe_control | 65 | 36 | 13 | 8 | 122 |
| victory_points | 977 | 575 | 75 | 545 | 2172 |
| final_scoring | 197 | 283 | 36 | 502 | 1018 |
| draw | 22 | 11 | 4 | 14 | 51 |
| final turn >= 9 | 503 | 517 | 74 | 736 | 1830 |

| decision type | steps in replayed recorded games | steps in hand-written games |
|---|---|---|
| place_influence | 417876 | 198361 |
| play_card | 291387 | 158601 |
| card_use | 284133 | 155595 |
| confirm | 80232 | 41302 |
| remove_influence | 73036 | 44243 |
| coup_target | 72634 | 33960 |
| realign_target | 51525 | 1602 |
| headline | 48956 | 26230 |
| choose_country | 19858 | 15691 |
| discard_card | 13677 | 11298 |
| choose_option | 13072 | 10211 |
| choose_card | 10426 | 6804 |
| choose_region | 589 | 651 |

cards chosen (card:<name>) in replayed games: 103 distinct; (decision type, card being resolved) pairs: 514 distinct over 98 cards
least frequent chosen cards: [('Chernobyl', 809), ('Aldrich Ames Remix', 812), ('Reagan Bombs Libya', 817), ('Solidarity', 828), ('Iran-Contra Scandal', 831), ('Star Wars', 844), ('North Sea Oil', 845), ('An Evil Empire', 846), ('Iran-Iraq War', 846), ('Marine Barracks Bombing', 847), ('Iranian Hostage Crisis', 868), ('The Iron Lady', 874), ('Ortega Elected in Nicaragua', 876), ('Latin American Debt Crisis', 877), ('Terrorism', 880)]

| pool | shards | games | positions | arrays identical (X, y, meta) | games.jsonl identical | npz bytes equal |
|---|---|---|---|---|---|---|
| Nm | 2 | 1000 | 34248 | 2/2 | yes | 2/2 |
| Nmp | 1 | 500 | 17362 | 1/1 | yes | 1/1 |
| S | 2 | 1000 | 20960 | 2/2 | yes | 2/2 |
| V1 | 60 | 300 | 10316 | 60/60 | yes | 60/60 |

| hand-written pair | games | identical (every step digest + result) | different | steps | CPU old / new s |
|---|---|---|---|---|---|
| sgs_self_ts-env-perf.jsonl | 1000 | 1000 | 0 | 472617 | 3746.5 / 1372.5 |
| sgs_vs_greedy_ts-env-perf.jsonl | 1000 | 1000 | 0 | 231932 | 1777.6 / 740.1 |
