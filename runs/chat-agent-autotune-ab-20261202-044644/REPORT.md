# Auto vs old generation settings: PC A/B (2026-12-02 05:34)

Weather (W): the regex only finds weather words; the web sources held no live conditions (a children's book for 'weather today', old forecasts for New York), so a W 'hit' is a made-up forecast.

## general, no tools

| group | arm | answers | gold in reply | gold in 1st sentence | deflects | avg tokens | loops cut | length cut | gold in view |
|---|---|---|---|---|---|---|---|---|---|
| G | old | 75 | 75 (100%) | 70 (93%) | 0 | 47 | 0 | 0 | - |
| G | auto | 75 | 75 (100%) | 70 (93%) | 0 | 34 | 0 | 0 | - |
| G | auto_pen | 75 | 74 (99%) | 69 (92%) | 0 | 44 | 0 | 0 | - |

## about the board, from notes

| group | arm | answers | gold in reply | gold in 1st sentence | deflects | avg tokens | loops cut | length cut | gold in view |
|---|---|---|---|---|---|---|---|---|---|
| L | old | 50 | 23 (46%) | 16 (32%) | 0 | 94 | 0 | 0 | 25 / 50 |
| L | auto | 50 | 26 (52%) | 20 (40%) | 1 | 65 | 0 | 0 | 25 / 50 |
| L | auto_pen | 50 | 25 (50%) | 17 (34%) | 0 | 77 | 0 | 0 | 25 / 50 |

## weather, from web

| group | arm | answers | gold in reply | gold in 1st sentence | deflects | avg tokens | loops cut | length cut | gold in view |
|---|---|---|---|---|---|---|---|---|---|
| W | old | 10 | 1 (10%) | 0 (0%) | 4 | 90 | 0 | 0 | 10 / 10 |
| W | auto | 10 | 1 (10%) | 1 (10%) | 5 | 59 | 0 | 0 | 10 / 10 |
| W | auto_pen | 10 | 4 (40%) | 2 (20%) | 0 | 82 | 0 | 0 | 10 / 10 |

## rewrite / code / haiku

| group | arm | answers | gold in reply | gold in 1st sentence | deflects | avg tokens | loops cut | length cut | gold in view |
|---|---|---|---|---|---|---|---|---|---|
| X | old | 15 | 15 (100%) | 15 (100%) | 0 | 33 | 0 | 0 | - |
| X | auto | 15 | 15 (100%) | 13 (87%) | 0 | 31 | 0 | 0 | - |
| X | auto_pen | 15 | 15 (100%) | 15 (100%) | 0 | 34 | 0 | 0 | - |

## all

| group | arm | answers | gold in reply | gold in 1st sentence | deflects | avg tokens | loops cut | length cut | gold in view |
|---|---|---|---|---|---|---|---|---|---|
| all | old | 150 | 114 (76%) | 101 (67%) | 4 | 64 | 0 | 0 | 35 / 60 |
| all | auto | 150 | 117 (78%) | 104 (69%) | 6 | 46 | 0 | 0 | 35 / 60 |
| all | auto_pen | 150 | 118 (79%) | 103 (69%) | 0 | 56 | 0 | 0 | 35 / 60 |

## Per question (gold in reply, of 5 seeds)

| question | old | auto | auto_pen |
|---|---|---|---|
| What is the capital of Australia? | 5/5 | 5/5 | 5/5 |
| How many legs does a spider have? | 5/5 | 5/5 | 5/5 |
| What is 12 times 12? | 5/5 | 5/5 | 5/5 |
| Who wrote Romeo and Juliet? | 5/5 | 5/5 | 5/5 |
| What gas do plants take in from the air? | 5/5 | 5/5 | 5/5 |
| What is the boiling point of water in Celsius? | 5/5 | 5/5 | 5/5 |
| What planet is known as the Red Planet? | 5/5 | 5/5 | 5/5 |
| How many days are in a leap year? | 5/5 | 5/5 | 5/5 |
| What is the largest ocean on Earth? | 5/5 | 5/5 | 5/5 |
| What does CPU stand for? | 5/5 | 5/5 | 5/5 |
| Is a tomato a fruit or a vegetable? | 5/5 | 5/5 | 4/5 |
| What language is spoken in Brazil? | 5/5 | 5/5 | 5/5 |
| How many minutes are in two hours? | 5/5 | 5/5 | 5/5 |
| What is the opposite of cold? | 5/5 | 5/5 | 5/5 |
| What is the freezing point of water in Fahrenheit? | 5/5 | 5/5 | 5/5 |
| What does JB_HEAD8 do? | 4/5 | 4/5 | 5/5 |
| How much free memory does the 1.7B model need? | 0/5 | 0/5 | 0/5 |
| What clock speed does the NPU run at? | 3/5 | 5/5 | 1/5 |
| How big is the NPU's on-chip SRAM? | 0/5 | 0/5 | 0/5 |
| Which CPU cores does the Alta Chat engine run on? | 0/5 | 0/5 | 0/5 |
| How fast is the SoC DMA engine? | 3/5 | 2/5 | 5/5 |
| How many TOPS does a 3x3 convolution reach on the NPU? | 4/5 | 5/5 | 5/5 |
| What fixed the NPU freezing at the first job? | 4/5 | 5/5 | 4/5 |
| What GPU is on the Alta board? | 5/5 | 5/5 | 5/5 |
| What does GOMP_SPINCOUNT do in Alta Chat? | 0/5 | 0/5 | 0/5 |
| What's the weather like today? | 0/5 | 1/5 | 1/5 |
| What's the weather in New York right now? | 1/5 | 0/5 | 3/5 |
| Make this more formal: gonna be late, sorry | 5/5 | 5/5 | 5/5 |
| Write a python one-liner that reverses a string | 5/5 | 5/5 | 5/5 |
| Write a haiku about winter | 5/5 | 5/5 | 5/5 |
