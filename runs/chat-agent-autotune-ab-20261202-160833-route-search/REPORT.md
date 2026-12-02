# Auto vs old generation settings: PC A/B (2026-12-02 16:15)

Weather (W): the regex only finds weather words; the web sources held no live conditions (a children's book for 'weather today', old forecasts for New York), so a W 'hit' is a made-up forecast.

## general, no tools

| group | arm | answers | gold in reply | gold in 1st sentence | deflects | avg tokens | loops cut | length cut | gold in view |
|---|---|---|---|---|---|---|---|---|---|

## about the board, from notes

| group | arm | answers | gold in reply | gold in 1st sentence | deflects | avg tokens | loops cut | length cut | gold in view |
|---|---|---|---|---|---|---|---|---|---|
| L | auto | 50 | 35 (70%) | 32 (64%) | 0 | 71 | 0 | 0 | 35 / 50 |

## weather, from web

| group | arm | answers | gold in reply | gold in 1st sentence | deflects | avg tokens | loops cut | length cut | gold in view |
|---|---|---|---|---|---|---|---|---|---|
| W | auto | 10 | 7 (70%) | 2 (20%) | 0 | 125 | 0 | 0 | 10 / 10 |

## rewrite / code / haiku

| group | arm | answers | gold in reply | gold in 1st sentence | deflects | avg tokens | loops cut | length cut | gold in view |
|---|---|---|---|---|---|---|---|---|---|

## all

| group | arm | answers | gold in reply | gold in 1st sentence | deflects | avg tokens | loops cut | length cut | gold in view |
|---|---|---|---|---|---|---|---|---|---|
| all | auto | 60 | 42 (70%) | 34 (57%) | 0 | 80 | 0 | 0 | 45 / 60 |

## Per question (gold in reply, of 5 seeds)

| question | auto |
|---|---|
| What does JB_HEAD8 do? | 5/5 |
| How much free memory does the 1.7B model need? | 5/5 |
| What clock speed does the NPU run at? | 5/5 |
| How big is the NPU's on-chip SRAM? | 0/5 |
| Which CPU cores does the Alta Chat engine run on? | 0/5 |
| How fast is the SoC DMA engine? | 5/5 |
| How many TOPS does a 3x3 convolution reach on the NPU? | 5/5 |
| What fixed the NPU freezing at the first job? | 5/5 |
| What GPU is on the Alta board? | 5/5 |
| What does GOMP_SPINCOUNT do in Alta Chat? | 0/5 |
| What's the weather like today? | 2/5 |
| What's the weather in New York right now? | 5/5 |
